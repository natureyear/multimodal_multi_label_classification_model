# Multi-Modal Multi-Label Classification

## Project Introduction
This is a multimodal, multi-label image classification project that combines image and text (caption) information for classification.
- Image Features: Extract features using a timm pre-trained CNN (e.g., ResNet34).
- Text Features: Encode the caption in BigRAM and then map it to the feature space using a fully connected layer.
- Output: A multi-label binary vector (19 labels, 12 of which are skipped).

This project includes the complete data cleaning, visualization, and model training process.

---
## File structure
```python
├── src/ # Source code  
│ ├── config.py # Configuration file  
│ ├── data_processing.py # Data cleaning and visualization  
│ ├── multi_model.py # Dataset class and model definition  
│ ├── model_training.py # Model training script  
│ ├── output/ # Output directory  
│ │ ├── train_cleaned.csv  
│ │ ├── test_cleaned.csv  
│ │ └── multimodal_model.pth  
├── multi_label_dataset/ # Original dataset  
│ ├── train.csv  
│ ├── test.csv  
│ └── data/ # Image folder  
└── README.md  
```
---
## Dependencies
```python
- Python 3.10+
- PyTorch
- torchvision
- timm
- torchmetrics
- pandas
- numpy
- matplotlib
- scikit-learn
- Pillow
```
### Install with pip:
```bash
pip install torch torchvision timm torchmetrics pandas numpy matplotlib scikit-learn pillow
```
---
## Data Processing

1. Clean the CSV files:
```python

python src/data_processing.py

```
### Outputs:
- src/output/train_cleaned.csv

- src/output/test_cleaned.csv

- Label distribution plot: src/output/label_distribution.png

2. Cleaning rules:

- Fix rows with incorrect number of fields

- Remove empty labels

- Skip label 12

- Merge extra caption fields in test CSV

---

## Model Training

1. Configure parameters in src/config.py:

- Training parameters: batch size, epochs, learning rate

- Model parameters: model_name, num_classes

- Data paths

2. Run training:
```python
python src/model_training.py
```

3. Output model:
```python
src/output/multimodal_model.pth
```
### Model Architecture

- Image Branch: Pre-trained CNN extracts image features

- Text Branch: Bigram encoding → Linear(256) → ReLU

- Feature Fusion: Concatenate image and text features → Linear → 19 logits

- Loss Function: BCEWithLogitsLoss for multi-label classification

- Evaluation Metric: F1 score (torchmetrics)

### Usage Example
#### Predict a Single Image
```python
from src.multi_model import MultiLabelClassifier, encode_captions, alphabet_mapping
import torch
from PIL import Image
from torchvision.transforms import v2

# Load model
model = MultiLabelClassifier("resnet34", caption_dim=len(alphabet_mapping), num_classes=19)
model.load_state_dict(torch.load("src/output/multimodal_model.pth"))
model.eval()

# Image preprocessing

transform = v2.Compose([
    v2.Resize(224),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

image = Image.open("multi_label_dataset/data/example.jpg").convert("RGB")
image = transform(image).unsqueeze(0)  # Add batch dimension

# Caption encoding
caption = "example caption"
caption_encoding = encode_captions([caption])

# Prediction
with torch.no_grad():
    output = model(image, caption_encoding)
    probs = torch.sigmoid(output)
    print(probs)
```
---

## Notes:

- On macOS MPS: DataLoader(num_workers=0, pin_memory=False). 

- CSV file paths and image paths must match. 

- Label order must match MultiLabelBinarizer. 

- For performance reasons, the data set has been significantly reduced, but the overall performance is good.

---
