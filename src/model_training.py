import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2
import torchmetrics
from multi_model import MultiLabelClassifier, MultiLabelDataset, alphabet_mapping
from config import CONFIG

# Tool function
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device() -> torch.device:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        print("Using MPS")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("Using CUDA")
        return torch.device("cuda")
    print("Using CPU")
    return torch.device("cpu")

def get_model_size(model, model_name: str = "Model") -> tuple[int, float]:
    total_params = sum(p.numel() for p in model.parameters())
    size_mb = total_params * 4 / (1024 * 1024)
    print(f"{model_name} - Total Parameters: {total_params:,}, Size: {size_mb:.2f} MB")
    return total_params, size_mb

# Main training
if __name__ == "__main__":
    set_seed(CONFIG["seed"])
    device = get_device()

    # Data Augment
    transform = v2.Compose([
        v2.RandomResizedCrop(CONFIG["image_size"], scale=(0.8, 1.0)),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        v2.ToImage(),   # Transform PIL Image to tensor
        v2.ToDtype(torch.float32, scale=True),  # Normalize to 0,1
        v2.Normalize(mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225])
    ])

    # Load data
    train_dataset = MultiLabelDataset(CONFIG["train_cleaned_csv"], transform=transform, has_labels=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],  # MPS just can use 0
        pin_memory=False,
    )

    # Model
    model = MultiLabelClassifier(CONFIG["model_name"], caption_dim=len(alphabet_mapping),
                                 num_classes=CONFIG["num_classes"]).to(device)
    get_model_size(model, CONFIG["model_name"])

    # Loss and Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

    # Evaluation
    metric_f1 = torchmetrics.F1Score(task="multilabel", num_labels=CONFIG["num_classes"]).to(device)

    # Training
    for epoch in range(CONFIG["epochs"]):
        model.train()
        running_loss = 0.0
        for images, captions, labels in train_loader:
            # Move to device
            images = images.to(device)
            captions = captions.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images, captions)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{CONFIG['epochs']}], Loss: {avg_loss:.4f}")

    # Save model
    os.makedirs("output", exist_ok=True)
    torch.save(model.state_dict(), "output/multimodal_model.pth")
    print("The model has been saved at 'output/multimodal_model.pth'")
