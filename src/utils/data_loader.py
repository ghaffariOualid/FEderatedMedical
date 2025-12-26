 

import logging
from typing import Callable
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq
import torch

logger = logging.getLogger(__name__)

def load_local_data(client_id: int, num_clients: int, config):
    tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    
    logger.info(f"Client {client_id} loading shared dataset: {config.dataset.shared_dataset}")
    
    try:
        if config.dataset.shared_dataset_config:
            dataset = load_dataset(config.dataset.shared_dataset, config.dataset.shared_dataset_config, split="train")
        else:
            dataset = load_dataset(config.dataset.shared_dataset, split="train")
        logger.info(f"Total dataset size: {len(dataset)} samples")
        samples_per_client = config.dataset.samples_per_client
        start_idx = client_id * samples_per_client
        end_idx = start_idx + samples_per_client
        dataset = dataset.select(range(start_idx, end_idx))
        logger.info(f"Client {client_id} partition: samples {start_idx}-{end_idx} ({len(dataset)} samples)")
        def preprocess_function(examples):
            inputs = []
            targets = []
            for q, c, answers in zip(examples["question"], examples["context"], examples["answers"]):
                inputs.append(f"question: {q} context: {c}")
                target = answers["text"][0] if answers["text"] else "No answer"
                targets.append(target)
            
            model_inputs = tokenizer(inputs, max_length=config.model.max_input_length, truncation=True)
            labels = tokenizer(text_target=targets, max_length=config.model.max_target_length, truncation=True)
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs
            
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        raise
    
    logger.info(f"Dataset size: {len(dataset)} samples")
    
    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names, batch_size=32)
    tokenized_datasets.set_format("torch")
    
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=config.model.name)
    dataloader = torch.utils.data.DataLoader(
        tokenized_datasets,
        shuffle=True,
        batch_size=config.dataset.batch_size,
        collate_fn=data_collator
    )
    logger.info(f"Dataloader created with {len(dataloader)} batches")
    return dataloader
