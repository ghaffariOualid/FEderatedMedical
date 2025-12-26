"""Federated Learning - Main Package"""
__version__ = "1.0.0"
__author__ = "FL Team"

from src.config import config
from src.utils import kafka_utils, model_utils, data_loader

__all__ = [
    "config",
    "kafka_utils",
    "model_utils",
    "data_loader",
]
