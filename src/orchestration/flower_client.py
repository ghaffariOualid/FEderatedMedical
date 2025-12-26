 

import sys
import argparse
import logging
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM
from peft import get_peft_model, LoraConfig, TaskType
import flwr as fl

sys.path.insert(0, '/app')

from src.config.config import config
from src.utils import model_utils, data_loader, kafka_utils, crypto

logging.basicConfig(
    level=getattr(logging, config.log_level),
    format=config.log_format
)
logger = logging.getLogger(__name__)


class FlowerKafkaClient(fl.client.NumPyClient):

    def __init__(self, client_id: int):
        self.client_id = client_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.kafka = kafka_utils.KafkaManager(config.kafka.broker)
        self.model = None
        self.optimizer = None
        self.train_dataloader = None
        self.trainable_shapes: List[Tuple[str, torch.Size]] = []
        self.domain = f"Client_{client_id}"
        logger.info(f"Flower Client {client_id} ({self.domain}) on {self.device}")

        self._initialize()

    def _initialize(self):
        logger.info("Initialisation du client...")
        self.train_dataloader = data_loader.load_local_data(
            self.client_id,
            config.fl.num_clients,
            config
        )
        logger.info(f"Chargement du modèle: {config.model.name}")
        base_model = AutoModelForSeq2SeqLM.from_pretrained(config.model.name)
        peft_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            inference_mode=False,
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
        )
        self.model = get_peft_model(base_model, peft_cfg)
        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.dataset.learning_rate)
        _, self.trainable_shapes = model_utils.flatten_params(self.model)
        logger.info(f"✓ Client prêt (trainable params: {len(self.trainable_shapes)})")
        self.kafka.connect_producer()
        self.fhe_context = None
        if config.fhe.enabled:
            try:
                consumer = self.kafka.connect_consumer(
                    config.kafka.topic_coordination,
                    f"client-fhe-{self.client_id}",
                    auto_offset_reset='earliest',
                    timeout_ms=60000,
                )
                for message in consumer:
                    data = message.value
                    import json as _json
                    payload = _json.loads(data)
                    if payload.get("action") == "fhe_context":
                        self.fhe_context = crypto.deserialize_fhe_context(payload["context"]) 
                        break
                consumer.close()
                if self.fhe_context:
                    logger.info("✓ Contexte FHE chargé")
                else:
                    logger.warning("Contexte FHE introuvable, bascule en plaintext")
            except Exception as e:
                logger.warning(f"Chargement contexte FHE échoué: {e}")

    def get_parameters(self, config_: Dict) -> List[np.ndarray]:
        self.model.to("cpu")
        flat_params, _ = model_utils.flatten_params(self.model, self.trainable_shapes)
        self.model.to(self.device)
        return [np.array(flat_params, dtype=np.float32)]

    def _set_parameters_from_ndarrays(self, parameters: List[np.ndarray]):
        if not parameters:
            return
        flat = parameters[0].astype(np.float32).tolist()
        state = model_utils.unflatten_params(flat, self.trainable_shapes)
        self.model.load_state_dict(state, strict=False)

    def fit(self, parameters: List[np.ndarray], fit_config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        self._set_parameters_from_ndarrays(parameters)

        try:
            self._flower_round = int(fit_config.get("server_round", 0)) if isinstance(fit_config, dict) else 0
        except Exception:
            self._flower_round = 0

        self._train_one_round()

        self.model = model_utils.prune_model(self.model, amount=config.pruning.amount)

        self._send_update_via_kafka()

        flat_params, _ = model_utils.flatten_params(self.model, self.trainable_shapes)
        num_examples = config.dataset.samples_per_client

        metrics = {"client_id": self.client_id, "avg_loss": getattr(self, "_last_avg_loss", 0.0)}
        return [np.array(flat_params, dtype=np.float32)], num_examples, metrics

    def evaluate(self, parameters: List[np.ndarray], eval_config: Dict) -> Tuple[float, int, Dict]:
        self._set_parameters_from_ndarrays(parameters)
        loss = float(getattr(self, "_last_avg_loss", 0.0))
        num_examples = config.dataset.samples_per_client
        try:
            self.kafka.producer.send(
                config.kafka.topic_metrics,
                {
                    "client_id": self.client_id,
                    "domain": self.domain,
                    "type": "eval",
                    "loss": loss,
                    "timestamp": time.time(),
                },
            )
            self.kafka.producer.flush()
        except Exception as e:
            logger.warning(f"Échec publication métriques éval: {e}")

        return loss, num_examples, {"client_id": self.client_id}

    def _train_one_round(self):
        self.model.train()
        total_loss = 0.0
        steps = 0

        for epoch in range(config.dataset.epochs_per_round):
            for batch in self.train_dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                self.optimizer.zero_grad()
                outputs = self.model(**batch)
                loss = outputs.loss
                loss.backward()
                self.optimizer.step()

                total_loss += float(loss.item())
                steps += 1

                if steps % 10 == 0:
                    try:
                        self.kafka.producer.send(
                            config.kafka.topic_metrics,
                            {
                                "client_id": self.client_id,
                                "domain": self.domain,
                                "step": steps,
                                "loss": float(loss.item()),
                                "timestamp": time.time(),
                            },
                        )
                    except Exception as e:
                        logger.debug(f"Échec publication métrique step: {e}")

        avg_loss = total_loss / steps if steps > 0 else 0.0
        self._last_avg_loss = avg_loss
        logger.info(f"Round local terminé. Avg Loss: {avg_loss:.4f}")

        try:
            self.kafka.producer.send(
                config.kafka.topic_metrics,
                {
                    "client_id": self.client_id,
                    "domain": self.domain,
                    "type": "round_end",
                    "avg_loss": avg_loss,
                    "timestamp": time.time(),
                },
            )
            self.kafka.producer.flush()
        except Exception as e:
            logger.debug(f"Échec publication métrique fin de round: {e}")

    def _send_update_via_kafka(self):
        self.model.to("cpu")
        flat_params, shapes = model_utils.flatten_params(self.model, self.trainable_shapes)
        use_fhe = bool(config.fhe.enabled and self.fhe_context is not None)
        if use_fhe:
            enc_vec = crypto.encrypt_vector(flat_params, self.fhe_context)
            enc_data = crypto.serialize_encrypted_vector(enc_vec, shapes)
            update_payload = {
                "client_id": self.client_id,
                "round": int(getattr(self, "_flower_round", 0)) or 1,
                "encrypted": True,
                "data": enc_data,
                "timestamp": time.time(),
            }
        else:
            update_payload = {
                "client_id": self.client_id,
                "round": int(getattr(self, "_flower_round", 0)) or 1,
                "encrypted": False,
                "update": flat_params,
                "shapes": [(name, list(shape)) for name, shape in shapes],
                "timestamp": time.time(),
            }

        try:
            self.kafka.producer.send(
                config.kafka.topic_client_updates,
                key=f"client_{self.client_id}_round_{update_payload['round']}",
                value=update_payload,
            )
            self.kafka.producer.flush()
            logger.info("✓ Mise à jour envoyée via Kafka")
        except Exception as e:
            logger.error(f"Échec envoi mise à jour Kafka: {e}")
        finally:
            self.model.to(self.device)


def main():
    parser = argparse.ArgumentParser(description="Flower Kafka Client")
    parser.add_argument("--client-id", type=int, required=True, help="Client ID")
    parser.add_argument("--server-address", type=str, required=True, help="Adresse du serveur Flower (host:port)")
    args = parser.parse_args()

    try:
        client = FlowerKafkaClient(args.client_id)

        logger.info(f"Connexion au serveur Flower: {args.server_address}")
        fl.client.start_numpy_client(server_address=args.server_address, client=client)

        client.kafka.close()
        logger.info("✅ Client Flower arrêté proprement")
    except Exception as e:
        logger.error(f"Erreur client Flower: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
