#!/usr/bin/env python3
"""
Quick test script to verify TensorFlow GPU setup
"""
import tensorflow as tf

print("=" * 60)
print("TensorFlow GPU Test")
print("=" * 60)

# Check TensorFlow version
print(f"\nTensorFlow version: {tf.__version__}")

# Check GPU availability
gpus = tf.config.list_physical_devices('GPU')
print(f"\nGPU devices found: {len(gpus)}")
for gpu in gpus:
    print(f"  - {gpu}")

# Test GPU computation
if gpus:
    print("\n" + "=" * 60)
    print("Running GPU computation test...")
    print("=" * 60)
    
    with tf.device('/GPU:0'):
        # Create random matrices
        a = tf.random.normal([1000, 1000])
        b = tf.random.normal([1000, 1000])
        
        # Perform matrix multiplication
        c = tf.matmul(a, b)
        
        print(f"\nMatrix multiplication completed!")
        print(f"Result shape: {c.shape}")
        print(f"Result sample: {c[0, :5].numpy()}")
    
    print("\n✓ GPU is working correctly!")
else:
    print("\n✗ No GPU found. TensorFlow will use CPU.")

print("=" * 60)
