import itertools
import os
import string
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from PIL import Image
import timm
from sklearn.preprocessing import MultiLabelBinarizer
from config import CONFIG

# Caption Coding
alphabet_combinations = {
    '1': string.ascii_lowercase,
    '2': string.ascii_lowercase
}
alphabet_mapping = {
    ''.join(combo): i
    for i, combo in enumerate(
        itertools.product(*[alphabet_combinations[k] for k in sorted(alphabet_combinations.keys())])
    )
}

def encode_captions(captions: list) -> torch.Tensor:
    word_encoding_array = np.zeros((len(captions), len(alphabet_mapping)), dtype=np.float32)
    for caption_num, caption in enumerate(captions):
        split_text = [x for x in caption.lower() if x in string.ascii_lowercase]
        for idx in range(len(split_text) - 1):
            combination = ''.join(split_text[idx:idx + 2])
            if combination in alphabet_mapping:
                word_encoding_array[caption_num][alphabet_mapping[combination]] += 1
    return torch.from_numpy(word_encoding_array).float()


# Dataset Class
class MultiLabelDataset(Dataset):
    def __init__(self, csv_file, transform=None, has_labels=True):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.has_labels = has_labels
        if has_labels:
            self.data['Labels'] = self.data['Labels'].apply(lambda x: list(map(int, x.split())))
            mlb = MultiLabelBinarizer(classes=list(range(CONFIG["num_classes"])))
            self.labels = mlb.fit_transform(self.data['Labels'])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = os.path.join("../multi_label_dataset/data", self.data.iloc[idx, 0])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        caption = self.data.iloc[idx, -1]
        caption_encoding = encode_captions([caption])[0]
        if self.has_labels:
            labels = torch.tensor(self.labels[idx], dtype=torch.float32)
            return image, caption_encoding, labels
        else:
            return image, caption_encoding


# Model definition
class MultiLabelClassifier(nn.Module):
    def __init__(self, image_model_name, caption_dim, num_classes):
        super(MultiLabelClassifier, self).__init__()
        # Image backbone
        self.image_model = timm.create_model(image_model_name, pretrained=True, num_classes=0)
        image_feature_dim = self.image_model.num_features
        # Caption Fully Connected
        self.caption_fc = nn.Linear(caption_dim, 256)
        # Final Classification
        self.fc = nn.Linear(image_feature_dim + 256, num_classes)

    def forward(self, image, caption):
        image_features = self.image_model(image)
        caption_features = torch.relu(self.caption_fc(caption))
        combined = torch.cat((image_features, caption_features), dim=1)
        output = self.fc(combined)
        return output