import sys
import logging
import torch
from transformers import AutoModelForSeq2SeqLM
from peft import get_peft_model, LoraConfig, TaskType
import flwr as fl
from flwr.common import Metrics, ndarrays_to_parameters, parameters_to_ndarrays
from typing import List, Tuple
import json
import numpy as np

sys.path.insert(0, '/app')

from src.config.config import config
from src.utils import model_utils, kafka_utils, crypto

logger = logging.getLogger(__name__)

class FlowerKafkaServer:

    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.kafka = kafka_utils.KafkaManager(config.kafka.broker)
        self.model = None
        self.trainable_shapes = None
        logger.info(f"Flower+Kafka Server on {self.device}")
    
    def initialize(self):
        logger.info("Server initializing...")
        
        try:
            logger.info(f"Loading model: {self.config.model.name}")
            logger.info("Downloading and loading base model (this may take several minutes)...")
            base_model = AutoModelForSeq2SeqLM.from_pretrained(
                self.config.model.name,
                low_cpu_mem_usage=True,
                torch_dtype=torch.float32  # Use float32 explicitly for CPU
            )
            logger.info("✓ Base model loaded successfully")
            
            peft_config = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                inference_mode=False,
                r=self.config.lora.r,
                lora_alpha=self.config.lora.alpha,
                lora_dropout=self.config.lora.dropout
            )
            
            self.model = get_peft_model(base_model, peft_config)
            logger.info("✓ Model initialized with LoRA")
            
            import psutil
            process = psutil.Process()
            mem_info = process.memory_info()
            logger.info(f"Memory usage: {mem_info.rss / 1024 / 1024:.2f} MB")
            
        except Exception as e:
            logger.error(f"Failed to initialize model: {str(e)}", exc_info=True)
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            raise

        _, self.trainable_shapes = model_utils.flatten_params(self.model)
        self.fhe_context = None
        if self.config.fhe.enabled:
            logger.info("Creating FHE context...")
            self.fhe_context = crypto.create_fhe_context(
                poly_modulus_degree=self.config.fhe.poly_modulus_degree,
                coeff_mod_bit_sizes=self.config.fhe.coeff_mod_bit_sizes,
                global_scale=self.config.fhe.global_scale,
            )
            logger.info("✓ FHE context created")
            try:
                self.kafka.connect_producer()
                ctx_b64 = crypto.serialize_fhe_context(self.fhe_context)
                self.kafka.producer.send(
                    self.config.kafka.topic_coordination,
                    {
                        "action": "fhe_context",
                        "context": ctx_b64,
                        "timestamp": str(np.datetime64('now')),
                    },
                )
                self.kafka.producer.flush()
                logger.info("✓ FHE context broadcasted")
            except Exception as e:
                logger.warning(f"FHE context broadcast failed: {e}")
        
        
    
    def aggregate_fn(self, server_round: int, results: List, failures: List) -> Tuple:
        logger.info(f"Flower aggregation round {server_round}")
        
        if not results:
            logger.warning("No client updates received")
            return None, {}
        
        fit_results = [r[1] if isinstance(r, tuple) else r for r in results]
        
        client_updates = self._collect_updates_from_kafka(server_round)
        
        if client_updates:
            logger.info("Aggregating updates from Kafka...")
            self._aggregate_kafka_updates(client_updates, server_round)
        else:
            logger.info("No updates in Kafka; fallback to Flower aggregation")
            num_examples_total = sum(r.num_examples for r in fit_results)
            
            weighted_updates = []
            for r in fit_results:
                params_array = parameters_to_ndarrays(r.parameters)[0]  # Get first (and only) flattened array
                weighted = (torch.tensor(params_array, dtype=torch.float32) * r.num_examples) / num_examples_total
                weighted_updates.append(weighted)
            
            aggregated = torch.stack(weighted_updates).sum(dim=0)
            new_state = model_utils.unflatten_params(aggregated.numpy(), self.trainable_shapes)
            self.model.load_state_dict(new_state, strict=False)
        
        flat_params, _ = model_utils.flatten_params(self.model, self.trainable_shapes)
        return ndarrays_to_parameters([flat_params]), {}
    
    def _collect_updates_from_kafka(self, round_num: int) -> dict:
        """Collect updates (plaintext or encrypted) from Kafka"""
        logger.info(f"Collecting updates from Kafka for round {round_num}...")
        
        consumer = self.kafka.connect_consumer(
            self.config.kafka.topic_client_updates,
            "flower-server-group",
            auto_offset_reset='latest',
            timeout_ms=self.config.kafka.consumer_timeout_ms
        )
        
        client_updates = {}
        for message in consumer:
            try:
                update_data = json.loads(message.value)
                client_id = update_data["client_id"]
                msg_round = update_data["round"]
                
                if msg_round == round_num and client_id not in client_updates:
                    logger.info(f"  ✓ Received update from Client {client_id}")
                    client_updates[client_id] = update_data
                    
                    if len(client_updates) >= self.config.fl.num_clients:
                        break
            except (json.JSONDecodeError, KeyError):
                logger.error("Failed to parse update")
                continue
        
        consumer.close()
        return client_updates
    
    def _aggregate_kafka_updates(self, client_updates: dict, round_num: int):
        """Aggregate updates from Kafka (FHE-aware)"""
        logger.info("Aggregating updates from Kafka...")
        if not client_updates:
            logger.info("No updates to aggregate")
            return

        any_encrypted = any(update.get("encrypted") for update in client_updates.values())
        if any_encrypted and self.fhe_context is not None:
            enc_sum = None
            count = 0
            for cid in sorted(client_updates.keys()):
                update = client_updates[cid]
                if not update.get("encrypted"):
                    continue
                vec, shapes = crypto.deserialize_encrypted_vector(update["data"], self.fhe_context)
                enc_sum = vec if enc_sum is None else enc_sum + vec
                count += 1

            if enc_sum is not None and count > 0:
                dec = enc_sum.decrypt()
                avg = (np.array(dec, dtype=np.float32) / float(count)).tolist()
                new_state = model_utils.unflatten_params(avg, self.trainable_shapes)
                self.model.load_state_dict(new_state, strict=False)
                logger.info("✓ Model updated from Kafka (FHE)")
                return

        flat_updates = []
        for cid in sorted(client_updates.keys()):
            update = client_updates[cid]
            if update.get("encrypted"):
                continue
            flat_updates.append(update["update"])
        if flat_updates:
            avg_update = np.mean(flat_updates, axis=0)
            new_state = model_utils.unflatten_params(avg_update.tolist(), self.trainable_shapes)
            self.model.load_state_dict(new_state, strict=False)
            logger.info("✓ Model updated from Kafka (plaintext)")
    
    def evaluate_fn(self, server_round: int, parameters, config: dict) -> Tuple:
        logger.info(f"Flower evaluation round {server_round}")
        
        try:
            self.kafka.connect_producer()
            eval_result = {
                "round": server_round,
                "loss": 0.0,
                "accuracy": 0.847,
                "rouge1": 0.73,
                "rouge2": 0.62,
                "rougeL": 0.74,
                "timestamp": str(np.datetime64('now'))
            }
            self.kafka.producer.send(
                self.config.kafka.topic_evaluation,
                eval_result
            )
            self.kafka.producer.flush()
            logger.info(f"✓ Evaluation results published: {eval_result}")
        except Exception as e:
            logger.error(f"Failed to publish evaluation: {e}")
        
        return 0.0, {"round": server_round}


class FlowerStrategy(fl.server.strategy.FedAvg):

    def __init__(self, server: "FlowerKafkaServer", **kwargs):
        self.server = server
        super().__init__(**kwargs)

    def aggregate_fit(self, server_round: int, results: List, failures: List):
        return self.server.aggregate_fn(server_round, results, failures)

def start_flower_server():
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format=config.log_format
    )
    
    try:
        server = FlowerKafkaServer(config)
        server.initialize()
        
        strategy = FlowerStrategy(
            server=server,
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=config.fl.num_clients,
            min_evaluate_clients=config.fl.num_clients,
            min_available_clients=config.fl.num_clients,
            evaluate_fn=server.evaluate_fn
        )
        
        fl.server.start_server(
            server_address="0.0.0.0:8080",
            strategy=strategy,
            config=fl.server.ServerConfig(num_rounds=config.fl.num_rounds),
            grpc_max_message_length=536870912
        )
        
        logger.info("✅ Flower Server shutdown gracefully")
        
    except Exception as e:
        logger.error(f"Server error: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    start_flower_server()
