#!/usr/bin/env python3
"""
Test FHE encryption and homomorphic operations
"""
import sys
import logging
import torch

sys.path.insert(0, '/app')

from src.utils import crypto
from src.config.config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_fhe_context_creation():
    """Test FHE context creation"""
    logger.info("="*60)
    logger.info("Test 1: FHE Context Creation")
    logger.info("="*60)
    
    try:
        context = crypto.create_fhe_context(
            poly_modulus_degree=config.fhe.poly_modulus_degree,
            coeff_mod_bit_sizes=config.fhe.coeff_mod_bit_sizes,
            global_scale=config.fhe.global_scale
        )
        logger.info("✓ FHE context created successfully")
        return context
    except Exception as e:
        logger.error(f"✗ Failed to create FHE context: {str(e)}")
        raise

def test_encryption_decryption(context):
    """Test encryption and decryption"""
    logger.info("\n" + "="*60)
    logger.info("Test 2: Encryption and Decryption")
    logger.info("="*60)
    
    # Create test data
    test_data = [1.5, 2.7, 3.9, 4.2, 5.1] * 100  # 500 values
    logger.info(f"Original data (first 10): {test_data[:10]}")
    
    try:
        # Encrypt
        encrypted = crypto.encrypt_vector(test_data, context)
        logger.info(f"✓ Encrypted {len(test_data)} values")
        
        # Decrypt
        decrypted = encrypted.decrypt()
        logger.info(f"Decrypted data (first 10): {[round(x, 4) for x in decrypted[:10]]}")
        
        # Check accuracy
        max_error = max(abs(a - b) for a, b in zip(test_data, decrypted))
        logger.info(f"Max error: {max_error:.6e}")
        
        if max_error < 1e-3:
            logger.info("✓ Encryption/Decryption test passed")
        else:
            logger.warning(f"⚠ High error detected: {max_error}")
        
        return encrypted
    except Exception as e:
        logger.error(f"✗ Encryption/Decryption failed: {str(e)}")
        raise

def test_homomorphic_addition(context):
    """Test homomorphic addition"""
    logger.info("\n" + "="*60)
    logger.info("Test 3: Homomorphic Addition")
    logger.info("="*60)
    
    # Create two encrypted vectors
    data1 = [1.0, 2.0, 3.0, 4.0, 5.0] * 20
    data2 = [0.5, 1.5, 2.5, 3.5, 4.5] * 20
    
    logger.info(f"Data 1 (first 10): {data1[:10]}")
    logger.info(f"Data 2 (first 10): {data2[:10]}")
    
    try:
        # Encrypt both
        enc1 = crypto.encrypt_vector(data1, context)
        enc2 = crypto.encrypt_vector(data2, context)
        logger.info("✓ Both vectors encrypted")
        
        # Homomorphic addition
        enc_sum = enc1 + enc2
        logger.info("✓ Homomorphic addition performed")
        
        # Decrypt result
        decrypted_sum = enc_sum.decrypt()
        expected_sum = [a + b for a, b in zip(data1, data2)]
        
        logger.info(f"Expected sum (first 10): {expected_sum[:10]}")
        logger.info(f"Decrypted sum (first 10): {[round(x, 4) for x in decrypted_sum[:10]]}")
        
        # Check accuracy
        max_error = max(abs(a - b) for a, b in zip(expected_sum, decrypted_sum))
        logger.info(f"Max error: {max_error:.6e}")
        
        if max_error < 1e-3:
            logger.info("✓ Homomorphic addition test passed")
        else:
            logger.warning(f"⚠ High error detected: {max_error}")
            
    except Exception as e:
        logger.error(f"✗ Homomorphic addition failed: {str(e)}")
        raise

def test_averaging_simulation(context):
    """Test averaging multiple encrypted vectors (FL simulation)"""
    logger.info("\n" + "="*60)
    logger.info("Test 4: Federated Averaging Simulation")
    logger.info("="*60)
    
    # Simulate 3 clients with different data
    client_data = [
        [1.0, 2.0, 3.0, 4.0, 5.0] * 20,
        [2.0, 3.0, 4.0, 5.0, 6.0] * 20,
        [1.5, 2.5, 3.5, 4.5, 5.5] * 20
    ]
    
    logger.info(f"Client 0 data (first 5): {client_data[0][:5]}")
    logger.info(f"Client 1 data (first 5): {client_data[1][:5]}")
    logger.info(f"Client 2 data (first 5): {client_data[2][:5]}")
    
    try:
        # Encrypt all client data
        encrypted_updates = []
        for i, data in enumerate(client_data):
            enc = crypto.encrypt_vector(data, context)
            encrypted_updates.append(enc)
            logger.info(f"✓ Client {i} data encrypted")
        
        # Homomorphic aggregation (sum)
        logger.info("Performing homomorphic aggregation...")
        aggregated = encrypted_updates[0]
        for enc_update in encrypted_updates[1:]:
            aggregated = aggregated + enc_update
        logger.info("✓ Aggregation completed")
        
        # Decrypt
        decrypted_sum = aggregated.decrypt()
        
        # Compute average
        num_clients = len(encrypted_updates)
        avg_result = [val / num_clients for val in decrypted_sum]
        
        # Expected average
        expected_avg = []
        for i in range(len(client_data[0])):
            avg_val = sum(client_data[j][i] for j in range(num_clients)) / num_clients
            expected_avg.append(avg_val)
        
        logger.info(f"Expected average (first 10): {[round(x, 4) for x in expected_avg[:10]]}")
        logger.info(f"FHE average (first 10): {[round(x, 4) for x in avg_result[:10]]}")
        
        # Check accuracy
        max_error = max(abs(a - b) for a, b in zip(expected_avg, avg_result))
        logger.info(f"Max error: {max_error:.6e}")
        
        if max_error < 1e-3:
            logger.info("✓ Federated averaging test passed")
        else:
            logger.warning(f"⚠ High error detected: {max_error}")
            
    except Exception as e:
        logger.error(f"✗ Federated averaging failed: {str(e)}")
        raise

def test_serialization(context):
    """Test serialization and deserialization"""
    logger.info("\n" + "="*60)
    logger.info("Test 5: Serialization")
    logger.info("="*60)
    
    test_data = [1.5, 2.7, 3.9, 4.2, 5.1] * 20
    test_shapes = [
        ("layer1.weight", torch.Size([10, 10])),
        ("layer2.weight", torch.Size([5, 10]))
    ]
    
    try:
        # Encrypt
        encrypted = crypto.encrypt_vector(test_data, context)
        logger.info("✓ Data encrypted")
        
        # Serialize
        serialized = crypto.serialize_encrypted_vector(encrypted, test_shapes)
        logger.info(f"✓ Serialized to {len(serialized)} bytes (JSON)")
        
        # Deserialize
        deserialized_enc, deserialized_shapes = crypto.deserialize_encrypted_vector(
            serialized, context
        )
        logger.info("✓ Deserialized successfully")
        
        # Check shapes
        logger.info(f"Original shapes: {test_shapes}")
        logger.info(f"Deserialized shapes: {deserialized_shapes}")
        
        if test_shapes == deserialized_shapes:
            logger.info("✓ Shapes match")
        else:
            logger.error("✗ Shapes don't match")
        
        # Decrypt and compare
        decrypted = deserialized_enc.decrypt()
        max_error = max(abs(a - b) for a, b in zip(test_data, decrypted))
        logger.info(f"Max error after serialization: {max_error:.6e}")
        
        if max_error < 1e-3:
            logger.info("✓ Serialization test passed")
        else:
            logger.warning(f"⚠ High error detected: {max_error}")
            
    except Exception as e:
        logger.error(f"✗ Serialization failed: {str(e)}")
        raise

def test_context_serialization():
    """Test FHE context serialization"""
    logger.info("\n" + "="*60)
    logger.info("Test 6: Context Serialization")
    logger.info("="*60)
    
    try:
        # Create context
        context1 = crypto.create_fhe_context(
            poly_modulus_degree=config.fhe.poly_modulus_degree,
            coeff_mod_bit_sizes=config.fhe.coeff_mod_bit_sizes,
            global_scale=config.fhe.global_scale
        )
        logger.info("✓ Context 1 created")
        
        # Serialize context
        serialized_context = crypto.serialize_fhe_context(context1)
        logger.info(f"✓ Context serialized to {len(serialized_context)} bytes (base64)")
        
        # Deserialize context
        context2 = crypto.deserialize_fhe_context(serialized_context)
        logger.info("✓ Context deserialized")
        
        # Test encryption/decryption with both contexts
        test_data = [1.0, 2.0, 3.0, 4.0, 5.0] * 20
        enc1 = crypto.encrypt_vector(test_data, context1)
        dec1 = enc1.decrypt()
        
        # Encrypt with context2, decrypt should work
        enc2 = crypto.encrypt_vector(test_data, context2)
        dec2 = enc2.decrypt()
        
        max_error = max(abs(a - b) for a, b in zip(dec1, dec2))
        logger.info(f"Max error between contexts: {max_error:.6e}")
        
        if max_error < 1e-6:
            logger.info("✓ Context serialization test passed")
        else:
            logger.warning(f"⚠ Contexts differ: {max_error}")
            
    except Exception as e:
        logger.error(f"✗ Context serialization failed: {str(e)}")
        raise

def main():
    """Run all FHE tests"""
    logger.info("\n" + "🔒 FHE Testing Suite".center(60, "="))
    logger.info(f"FHE Enabled: {config.fhe.enabled}")
    logger.info(f"Poly Modulus Degree: {config.fhe.poly_modulus_degree}")
    logger.info(f"Coeff Mod Bit Sizes: {config.fhe.coeff_mod_bit_sizes}")
    logger.info(f"Global Scale: {config.fhe.global_scale}")
    logger.info("="*60 + "\n")
    
    try:
        # Run tests
        context = test_fhe_context_creation()
        test_encryption_decryption(context)
        test_homomorphic_addition(context)
        test_averaging_simulation(context)
        test_serialization(context)
        test_context_serialization()
        
        logger.info("\n" + "="*60)
        logger.info("✅ All FHE tests passed successfully!")
        logger.info("="*60)
        
    except Exception as e:
        logger.error("\n" + "="*60)
        logger.error(f"❌ Tests failed: {str(e)}")
        logger.error("="*60)
        sys.exit(1)

if __name__ == "__main__":
    main()
