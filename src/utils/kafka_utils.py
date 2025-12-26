 

import json
import logging
import time
from kafka import KafkaProducer, KafkaConsumer
from kafka.errors import KafkaError
from typing import Dict, Any, Callable, Optional

logger = logging.getLogger(__name__)

class KafkaManager:
    
    def __init__(self, broker: str):
        self.broker = broker
        self.producer = None
        self.consumers = {}
    
    def connect_producer(self, max_retries: int = 5, initial_delay: float = 2.0) -> KafkaProducer:
        delay = initial_delay
        last_error = None
        
        for attempt in range(max_retries):
            try:
                def _value_serializer(v):
                    if isinstance(v, (bytes, bytearray)):
                        return v
                    if isinstance(v, dict):
                        return json.dumps(v).encode('utf-8')
                    return str(v).encode('utf-8')

                self.producer = KafkaProducer(
                    bootstrap_servers=self.broker,
                    value_serializer=_value_serializer,
                    compression_type='gzip',
                    max_request_size=524288000,  # 500MB
                    linger_ms=50,
                    request_timeout_ms=10000,
                    connections_max_idle_ms=10000,
                    retry_backoff_ms=100
                )
                logger.info("Kafka Producer connected")
                return self.producer
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    logger.warning(f"Kafka connection attempt {attempt + 1}/{max_retries} failed: {str(e)}. Retrying in {delay}s...")
                    time.sleep(delay)
                    delay = min(delay * 1.5, 10.0)  # Exponential backoff, capped at 10s
                else:
                    logger.error(f"Failed to connect Kafka Producer after {max_retries} attempts: {str(e)}")
        
        raise last_error or KafkaError("Failed to connect to Kafka Producer")
    
    def connect_consumer(self, topic: str, group_id: str, auto_offset_reset: str = 'earliest', timeout_ms: int = 30000, max_retries: int = 5) -> KafkaConsumer:
        delay = 2.0
        last_error = None
        
        for attempt in range(max_retries):
            try:
                consumer = KafkaConsumer(
                    topic,
                    bootstrap_servers=self.broker,
                    value_deserializer=lambda m: m.decode('utf-8'),
                    auto_offset_reset=auto_offset_reset,
                    group_id=group_id,
                    consumer_timeout_ms=timeout_ms,
                    max_partition_fetch_bytes=524288000,  # 500MB
                    session_timeout_ms=30000,  # 30s session timeout to reduce churn
                    heartbeat_interval_ms=5000,  # 5s heartbeat to stay well below session timeout
                    max_poll_interval_ms=300000,  # 5 min max poll interval
                    enable_auto_commit=True,
                    auto_commit_interval_ms=5000,
                    request_timeout_ms=40000,  # 40s (must be > session_timeout_ms)
                    connections_max_idle_ms=60000  # 60s (must be > request_timeout_ms)
                )
                self.consumers[topic] = consumer
                logger.info(f"Kafka Consumer connected to topic: {topic}")
                return consumer
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    logger.warning(f"Kafka consumer connection attempt {attempt + 1}/{max_retries} failed: {str(e)}. Retrying in {delay}s...")
                    time.sleep(delay)
                    delay = min(delay * 1.5, 10.0)
                else:
                    logger.error(f"Failed to connect Kafka Consumer after {max_retries} attempts: {str(e)}")
        
        raise last_error or KafkaError(f"Failed to connect to Kafka Consumer for topic {topic}")
    
    def publish_message(self, topic: str, message: Any, key: Optional[str] = None):
        try:
            if self.producer is None:
                self.connect_producer()
            
            future = self.producer.send(
                topic,
                key=key.encode('utf-8') if key else None,
                value=message
            )
            record_metadata = future.get(timeout=10)
            logger.debug(f"Message sent to {topic} (partition {record_metadata.partition})")
        except Exception as e:
            logger.error(f"Failed to publish message: {str(e)}")
            raise
    
    def consume_messages(self, topic: str, callback: Callable, timeout: int = 30):
        try:
            if topic not in self.consumers:
                self.connect_consumer(topic, f"consumer-{topic}")
            
            consumer = self.consumers[topic]
            for message in consumer:
                callback(message)
                
        except Exception as e:
            logger.error(f"Failed to consume messages: {str(e)}")
            raise
    
    def close(self):
        if self.producer:
            self.producer.close()
            logger.info("Kafka Producer closed")
        
        for topic, consumer in self.consumers.items():
            consumer.close()
            logger.info(f"Kafka Consumer closed for topic: {topic}")
