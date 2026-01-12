# venv2 - Local GPU Environment ✅

## Successfully Created!

Your local GPU environment is ready in the `venv2` folder.

### How to Use in VS Code Notebooks

1. **Open your notebook** (`notebooks/Untitled-1.ipynb`)
2. **Click the kernel selector** (top-right corner)
3. **Look for**: **"Python (venv2 - GPU)"**
4. **Select it!**

If you don't see it immediately:
- Click "Select Another Kernel..." → "Python Environments..."
- Choose: `./venv2/bin/python`

### What's Installed

✅ **PyTorch 2.9.1** with CUDA 12.8 (GPU support - WORKING!)
✅ **NumPy 2.3.3**
✅ **Pandas 2.3.3**
✅ **Matplotlib 3.10.7**
✅ **Scikit-learn 1.7.2**
✅ **Jupyter Lab & Notebook**

### Test Your GPU

Run this in your notebook:

```python
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# Quick GPU test
x = torch.randn(100, 100).cuda()
print(f"✓ Tensor on GPU: {x.device}")
```

### Your GPU
- **Name**: NVIDIA GeForce RTX 5050 Laptop GPU
- **VRAM**: ~8GB
- **CUDA**: 12.8
- **Status**: ✅ Working perfectly with PyTorch!

### Location
- **Path**: `./venv2/`
- **Python**: 3.13
- **Kernel Name**: "Python (venv2 - GPU)"

### Activate from Terminal (optional)
```bash
source venv2/bin/activate
```

---

**Note**: Use PyTorch for GPU work. TensorFlow doesn't support your RTX 5050 yet due to its newer compute capability.
