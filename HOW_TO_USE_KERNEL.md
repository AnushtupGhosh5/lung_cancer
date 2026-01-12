# How to Use the GPU Environment in Your Notebook

## Kernel Name: **tf-gpu** (or "TensorFlow GPU")

### In VS Code:
1. Open your notebook (`notebooks/Untitled-1.ipynb`)
2. Look at the **top-right corner** of the notebook
3. Click on the kernel selector (it might say "Python 3.x.x" or show a kernel name)
4. A dropdown will appear - look for **"tf-gpu"** or **"TensorFlow GPU"**
5. Select it!

### If you don't see it:
1. Click the kernel selector
2. Choose **"Select Another Kernel..."**
3. Choose **"Jupyter Kernel..."**
4. Look for **"tf-gpu"** in the list

### Alternative: Direct Path
If VS Code still doesn't show it, you can select the Python interpreter directly:
- Click kernel selector → "Select Another Kernel..." → "Python Environments..."
- Choose: `/home/anushtup-ghosh/miniconda3/envs/tf-gpu/bin/python`

## Test in Your Notebook

Once you've selected the kernel, run this in a cell:

```python
import torch
import sys

print(f"Python: {sys.executable}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Quick test
    x = torch.randn(100, 100).cuda()
    print(f"✓ Tensor on GPU: {x.device}")
```

You should see:
- Python path pointing to `/home/anushtup-ghosh/miniconda3/envs/tf-gpu/`
- CUDA Available: True
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU

## Environment Details
- **Name**: tf-gpu
- **Location**: `/home/anushtup-ghosh/miniconda3/envs/tf-gpu`
- **Python**: 3.11.14
- **PyTorch**: 2.9.1+cu128 (with GPU support)
- **Includes**: NumPy, Pandas, Matplotlib, Scikit-learn, Jupyter
