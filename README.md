# Lung Cancer Classification using Deep Learning

A comprehensive comparison of CNN architectures for lung cancer histopathological image classification using PyTorch.

## 📋 Project Overview

This project implements and compares two deep learning approaches for classifying lung cancer histopathological images:
- **Baseline CNN**: Custom 4-layer convolutional neural network
- **ResNet50**: Transfer learning with ImageNet pretrained weights

### Dataset

**Source**: [Lung and Colon Cancer Histopathological Images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) (Kaggle)

**Note**: The original dataset contains both lung and colon cancer images. This project focuses exclusively on **lung cancer classification**.

**Dataset Details**:
- **Total Images Used**: 15,000 lung histopathological images (subset of original dataset)
- **Classes**: 3 lung cancer types
  - Lung Adenocarcinoma (lung_aca): 5,000 images
  - Lung Benign Tissue (lung_n): 5,000 images 
  - Lung Squamous Cell Carcinoma (lung_scc): 5,000 images
- **Split**: 80% train (12,000), 10% validation (1,500), 10% test (1,500)
- **Image Format**: JPEG, 768×768 pixels (resized to 224×224 for training)

**⚠️ Dataset Not Included**: The `lung_image_sets/` directory is not included in this repository due to size constraints. Please download the dataset from Kaggle and extract the lung images to the `lung_image_sets/` folder.

## 🚀 Results Summary

| Model | Test Accuracy | Precision | Recall | F1-Score |
|-------|---------------|-----------|--------|----------|
| Baseline CNN | 98.8% | 98.8% | 98.8% | 98.8% |
| ResNet50 | TBD | TBD | TBD | TBD |

## 📁 Project Structure

```
lung_cancer/
├── notebooks/
│   └── Untitled-1.ipynb          # Main training notebook
├── lung_image_sets/              # Dataset (download separately)
│   ├── lung_aca/                 # Adenocarcinoma images (not in repo)
│   ├── lung_n/                   # Benign tissue images (not in repo)
│   └── lung_scc/                 # Squamous cell carcinoma images (not in repo)
├── venv2/                        # Python virtual environment (not in repo)
├── best_baseline_cnn.pth         # Saved baseline model (generated)
├── best_resnet50.pth            # Saved ResNet50 model (generated)
├── training_history.png          # Baseline training plots (generated)
├── resnet50_training_history.png # ResNet50 training plots (generated)
├── confusion_matrix.png          # Baseline confusion matrix (generated)
├── resnet50_confusion_matrix.png # ResNet50 confusion matrix (generated)
├── model_comparison.png          # Side-by-side comparison (generated)
├── model_comparison.csv          # Metrics comparison data (generated)
├── requirements.txt              # Python dependencies
├── .gitignore                   # Git ignore rules
├── SETUP.md                     # Quick setup guide
├── TECHNICAL_DETAILS.md         # Technical documentation
├── HOW_TO_USE_KERNEL.md         # Kernel setup guide
├── VENV2_SETUP.md               # Environment setup guide
└── README.md                    # This file
```

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM
- ~2GB free disk space for dataset

### Dataset Download

1. **Download from Kaggle**
   - Visit: https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images
   - Download the dataset (lung_colon_image_set.zip)
   - Extract only the lung cancer images

2. **Organize dataset structure**
```bash
lung_cancer/
└── lung_image_sets/
    ├── lung_aca/          # Adenocarcinoma images
    ├── lung_n/            # Benign tissue images
    └── lung_scc/          # Squamous cell carcinoma images
```

### Environment Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd lung_cancer
```

2. **Create virtual environment**
```bash
python -m venv venv2
source venv2/bin/activate  # Linux/Mac
# or
venv2\Scripts\activate     # Windows
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Verify GPU setup**
```python
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

## 📊 Model Architectures

### Baseline CNN
- **Architecture**: 4 convolutional blocks + 3 FC layers
- **Parameters**: ~11M trainable parameters
- **Features**: 
  - Batch normalization
  - Dropout (0.5)
  - MaxPooling
  - ReLU activation

### ResNet50 Transfer Learning
- **Architecture**: ResNet50 backbone + custom classifier
- **Parameters**: ~25M total, ~1.3M trainable
- **Features**:
  - ImageNet pretrained weights
  - Frozen convolutional layers
  - Custom 2-layer classifier

## 🔬 Training Configuration

### Data Augmentation
```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])
```

### Training Parameters
- **Batch Size**: 32
- **Epochs**: 20
- **Optimizer**: Adam (lr=0.001)
- **Loss Function**: CrossEntropyLoss
- **Scheduler**: ReduceLROnPlateau
- **Image Size**: 224×224

## 📈 Usage

### Running the Complete Pipeline

1. **Open Jupyter Notebook**
```bash
jupyter notebook notebooks/Untitled-1.ipynb
```

2. **Execute cells in order**:
   - Data loading and preprocessing
   - Train/validation/test split
   - Baseline CNN training
   - ResNet50 training
   - Model comparison and evaluation

### Key Functions

**Custom Dataset Class**
```python
class LungCancerDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        # Handles DataFrame-based image loading
```

**Training Functions**
```python
def train_epoch(model, train_loader, criterion, optimizer, device):
    # Single epoch training loop
    
def validate_epoch(model, val_loader, criterion, device):
    # Validation loop with metrics
```

## 📊 Evaluation Metrics

The project evaluates models using:
- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class and weighted average
- **Recall**: Per-class and weighted average  
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual classification breakdown

## 🎯 Key Features

### Data Handling
- Custom PyTorch Dataset class for DataFrame integration
- Stratified train/validation/test splits
- Comprehensive data augmentation pipeline
- ImageNet normalization for transfer learning

### Model Training
- GPU acceleration with CUDA
- Early stopping based on validation accuracy
- Learning rate scheduling
- Model checkpointing (saves best models)

### Visualization
- Training/validation loss and accuracy curves
- Confusion matrices for both models
- Side-by-side performance comparison charts
- Professional plots saved as high-resolution PNG files

### Export Capabilities
- Model weights saved as .pth files
- Metrics exported to CSV for analysis
- All visualizations saved as publication-ready images

## 🔍 Results Analysis

### Baseline CNN Performance
- Achieved **98.8% test accuracy**
- Strong performance across all three classes
- Minimal overfitting with proper regularization

### Transfer Learning Benefits
- ResNet50 leverages ImageNet pretrained features
- Significantly fewer trainable parameters
- Expected to achieve comparable or better performance

## 🚀 Future Improvements

1. **Model Enhancements**
   - Experiment with other architectures (EfficientNet, Vision Transformer)
   - Fine-tune more layers in transfer learning
   - Ensemble methods combining multiple models

2. **Data Augmentation**
   - Advanced augmentation techniques (MixUp, CutMix)
   - Domain-specific augmentations for medical images

3. **Evaluation**
   - Cross-validation for more robust metrics
   - Class activation maps (CAM) for interpretability
   - ROC curves and AUC analysis

## 📚 Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
pandas>=1.5.0
numpy>=1.24.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
pillow>=9.0.0
jupyter>=1.0.0
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Dataset**: Borkowski AA, Bui MM, Thomas LB, Wilson CP, DeLand LA, Mastorides SM. Lung and Colon Cancer Histopathological Image Dataset (LC25000). arXiv:1912.12142v1 [eess.IV] 27 Dec 2019. Available from: https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images
- **PyTorch Team**: For the deep learning framework and pretrained models
- **torchvision**: For computer vision utilities and transforms
- **ImageNet**: For pretrained ResNet50 weights

### Citation

If you use this code in your research, please cite:

```bibtex
@misc{lung_cancer_classification_2024,
  title={Lung Cancer Classification using Deep Learning: CNN vs ResNet50 Transfer Learning},
  author={[Your Name]},
  year={2024},
  howpublished={\url{https://github.com/[your-username]/lung-cancer-classification}}
}
```

**Original Dataset Citation**:
```bibtex
@article{borkowski2019lung,
  title={Lung and Colon Cancer Histopathological Image Dataset (LC25000)},
  author={Borkowski, Andrew A and Bui, Marilyn M and Thomas, L Brannon and Wilson, Catherine P and DeLand, Lauren A and Mastorides, Stephen M},
  journal={arXiv preprint arXiv:1912.12142},
  year={2019}
}
```

## 📞 Contact

For questions or collaboration opportunities, please reach out through GitHub issues.

---

**Note**: This project is for educational and research purposes. Medical applications require proper validation and regulatory approval.