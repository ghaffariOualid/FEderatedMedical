 

import os
from dataclasses import dataclass
from typing import Dict

@dataclass
class ModelConfig:
    name: str = "t5-small"
    max_input_length: int = 512
    max_target_length: int = 128
    
@dataclass
class LoRAConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.1
    
@dataclass
class FLConfig:
    num_rounds: int = 5
    num_clients: int = 2
    rounds_timeout: int = 300
    wait_for_clients_timeout: int = 300
    
@dataclass
class DatasetConfig:
    shared_dataset: str = "squad"
    shared_dataset_config: str = None
    samples_per_client: int = 50
    batch_size: int = 8
    learning_rate: float = 2e-5
    epochs_per_round: int = 1
    
@dataclass
class PruningConfig:
    amount: float = 0.3  # 30% sparsity

@dataclass
class FHEConfig:
    enabled: bool = True
    poly_modulus_degree: int = 8192  # 8192 for production, 4096 for faster testing
    coeff_mod_bit_sizes: list = None
    global_scale: int = 2**40
    
    def __post_init__(self):
        if self.coeff_mod_bit_sizes is None:

            self.coeff_mod_bit_sizes = [60, 40, 40, 60]
    
@dataclass
class KafkaConfig:
    broker: str = "kafka:9092"
    topic_model_broadcast: str = "fl_model_broadcast"
    topic_client_updates: str = "fl_client_updates"
    topic_metrics: str = "fl_metrics"
    topic_evaluation: str = "fl_evaluation"
    topic_coordination: str = "fl_coordination"
    use_auth: bool = False
    consumer_timeout_ms: int = 30000
    
@dataclass
class EvaluationConfig:
    compute_rouge: bool = True
    rouge_types: list = None
    
    def __post_init__(self):
        if self.rouge_types is None:
            self.rouge_types = ["rouge1", "rouge2", "rougeL"]

class Config:
    
    def __init__(self):
        self.model = ModelConfig()
        self.lora = LoRAConfig()
        self.fl = FLConfig()
        self.dataset = DatasetConfig()
        self.pruning = PruningConfig()
        self.fhe = FHEConfig()
        self.kafka = KafkaConfig()
        self.evaluation = EvaluationConfig()
        
        env_broker = os.getenv("KAFKA_BOOTSTRAP_SERVERS") or os.getenv("KAFKA_BROKER")
        if env_broker:
            self.kafka.broker = env_broker
        
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    def to_dict(self) -> dict:
        return {
            "model": self.model.__dict__,
            "lora": self.lora.__dict__,
            "fl": self.fl.__dict__,
            "dataset": self.dataset.__dict__,
            "pruning": self.pruning.__dict__,
            "fhe": self.fhe.__dict__,
            "kafka": self.kafka.__dict__,
            "evaluation": self.evaluation.__dict__,
        }
    
    def __str__(self) -> str:
        lines = ["Federated Learning Configuration:", "=" * 50]
        config_dict = self.to_dict()
        for section, values in config_dict.items():
            lines.append(f"\n[{section.upper()}]")
            for key, val in values.items():
                lines.append(f"  {key}: {val}")
        return "\n".join(lines)

config = Config()
