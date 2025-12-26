 

import tenseal as ts
import base64
import torch
from typing import Tuple, Dict, Sequence, List
import logging

logger = logging.getLogger(__name__)

def create_fhe_context(poly_modulus_degree: int, coeff_mod_bit_sizes: list, global_scale: int):
    try:
        context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes
        )
        context.global_scale = global_scale
        context.generate_galois_keys()
        context.generate_relin_keys()
        logger.info("FHE context created successfully")
        return context
    except Exception as e:
        logger.error(f"Failed to create FHE context: {str(e)}")
        raise

def serialize_fhe_context(context) -> str:
    try:
        serialized = context.serialize(save_secret_key=True)
        return base64.b64encode(serialized).decode('utf-8')
    except Exception as e:
        logger.error(f"Failed to serialize FHE context: {str(e)}")
        raise

def deserialize_fhe_context(b64_string: str):
    try:
        serialized = base64.b64decode(b64_string.encode('utf-8'))
        return ts.context_from(serialized)
    except Exception as e:
        logger.error(f"Failed to deserialize FHE context: {str(e)}")
        raise

def encrypt_vector(flat_params: list, context) -> Tuple:
    try:
        encrypted_vector = ts.ckks_vector(context, flat_params)
        logger.info(f"Encrypted vector of size {len(flat_params)}")
        return encrypted_vector
    except Exception as e:
        logger.error(f"Encryption failed: {str(e)}")
        raise

def _normalize_shapes(shapes: Sequence[Tuple[str, torch.Size]] | Dict) -> List[Dict[str, list]]:
    shape_list: List[Dict[str, list]] = []

    if isinstance(shapes, dict):
        for k, v in shapes.items():
            shape_list.append({"name": k, "shape": list(v)})
    else:
        for name, shape in shapes:
            shape_list.append({"name": name, "shape": list(shape)})

    return shape_list


def serialize_encrypted_vector(encrypted_vector, shapes: Sequence[Tuple[str, torch.Size]] | Dict) -> str:
    import json
    try:
        data = {
            "buffer": base64.b64encode(encrypted_vector.serialize()).decode('utf-8'),
            "shapes": _normalize_shapes(shapes)
        }
        return json.dumps(data)
    except Exception as e:
        logger.error(f"Failed to serialize encrypted vector: {str(e)}")
        raise

def deserialize_encrypted_vector(json_string: str, context):
    import json
    try:
        data = json.loads(json_string)
        buffer = base64.b64decode(data["buffer"].encode('utf-8'))

        raw_shapes = data["shapes"]
        if isinstance(raw_shapes, dict):
            shapes = [(k, torch.Size(v)) for k, v in raw_shapes.items()]
        else:
            shapes = [(item["name"], torch.Size(item["shape"])) for item in raw_shapes]

        vector = ts.ckks_vector_from(context, buffer)
        return vector, shapes
    except Exception as e:
        logger.error(f"Failed to deserialize encrypted vector: {str(e)}")
        raise
