# Quick Setup Guide

## 🚀 Getting Started

### 1. Environment Setup
```bash
# Create virtual environment
python -m venv venv2
source venv2/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify GPU Setup
```python
import torch
print(f"CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
```

### 3. Run the Notebook
```bash
jupyter notebook notebooks/Untitled-1.ipynb
```

### 4. Execute Cells in Order
1. **Data Loading** - Loads 15,000 lung images
2. **Data Splitting** - 80/10/10 train/val/test split
3. **Dataset Creation** - Custom PyTorch Dataset
4. **Baseline CNN** - Train custom 4-layer CNN
5. **ResNet50** - Transfer learning with ImageNet weights
6. **Comparison** - Side-by-side performance analysis

## 📊 Expected Results

- **Baseline CNN**: ~98.8% accuracy (11M parameters)
- **ResNet50**: Expected >99% accuracy (1.3M trainable parameters)

## 🔧 Troubleshooting

### Common Issues

**CUDA Out of Memory**
```python
# Reduce batch size
BATCH_SIZE = 16  # or 8
```

**Slow Training**
```python
# Reduce num_workers if CPU limited
num_workers=2  # or 0
```

**File Path Issues**
- Ensure `lung_image_sets/` directory exists
- Check relative paths from notebook location

## 📈 Performance Tips

1. **Use GPU**: Ensure CUDA is available
2. **Batch Size**: Adjust based on GPU memory
3. **Workers**: Set `num_workers=4` for faster data loading
4. **Pin Memory**: Use `pin_memory=True` for GPU training

## 🎯 For Your Professor

The key comparison points:
- **Architecture Complexity**: Simple CNN vs Deep ResNet50
- **Parameter Efficiency**: 11M vs 1.3M trainable parameters
- **Training Time**: Baseline trains from scratch vs Transfer learning
- **Performance**: Both achieve excellent results on this dataset
- **Practical Application**: Transfer learning is more efficient