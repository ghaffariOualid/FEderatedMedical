 

import torch
import pickle
import base64
import logging
from typing import Tuple, Dict, List, Sequence

logger = logging.getLogger(__name__)

def flatten_params(model, shapes_template: Sequence[Tuple[str, torch.Size]] = None) -> Tuple[list, List[Tuple[str, torch.Size]]]:
    flat_list: List[float] = []
    shapes: List[Tuple[str, torch.Size]] = []

    if shapes_template is not None:
        for name, shape in shapes_template:
            param = dict(model.named_parameters()).get(name)
            if param is None:
                continue
            if not param.requires_grad:
                continue
            flat_list.extend(param.data.cpu().flatten().tolist())
            shapes.append((name, param.shape))
    else:
        for name, param in model.named_parameters():
            if param.requires_grad:
                flat_list.extend(param.data.cpu().flatten().tolist())
                shapes.append((name, param.shape))
    
    logger.info(f"Flattened {len(shapes)} parameters into {len(flat_list)} values")
    return flat_list, shapes

def unflatten_params(flat_list: list, shapes: Sequence[Tuple[str, torch.Size]]) -> dict:
    state_dict = {}
    current_idx = 0
    
    for name, shape in shapes:
        size = 1
        for dim in shape:
            size *= dim
        param_data = flat_list[current_idx : current_idx + size]
        state_dict[name] = torch.tensor(param_data).view(shape)
        current_idx += size
    
    logger.info(f"Unflattened {len(shapes)} parameters")
    return state_dict


def get_trainable_shapes(model) -> List[Tuple[str, torch.Size]]:
    return [(name, p.shape) for name, p in model.named_parameters() if p.requires_grad]

def prune_model(model, amount: float = 0.3):
    import torch.nn.utils.prune as prune
    
    pruned_count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
            pruned_count += 1
    
    logger.info(f"Pruned {pruned_count} linear layers with {amount*100:.0f}% sparsity")
    return model

def serialize_model_weights(model) -> str:
    try:
        buffer = pickle.dumps(model.state_dict())
        return base64.b64encode(buffer).decode('utf-8')
    except Exception as e:
        logger.error(f"Failed to serialize model: {str(e)}")
        raise

def deserialize_model_weights(b64_string: str, model, device):
    try:
        buffer = base64.b64decode(b64_string.encode('utf-8'))
        state_dict = pickle.loads(buffer)
        model.load_state_dict(state_dict, map_location=device)
        logger.info("Model weights deserialized successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to deserialize model: {str(e)}")
        raise
