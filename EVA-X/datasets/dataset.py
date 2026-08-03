import os
import random
from typing import List, Optional, Callable
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class ChestXrayDataset(Dataset):
    """
    A unified dataset class for Chest X-ray datasets (NIH ChestX-ray14, CheXpert, etc.)
    """
    def __init__(
        self, 
        list_file: str, 
        image_dir: str, 
        labels: List[str], 
        transform: Optional[Callable] = None, 
        is_csv: bool = False,
        uncertainty_strategy: str = "zeros", # "zeros" or "ones"
        data_pct: float = 1.0,
        seed: int = 42
    ):
        self.image_dir = image_dir
        self.labels = labels
        self.transform = transform
        self.data_pct = data_pct
        self.seed = seed
        
        if not os.path.exists(list_file):
            raise FileNotFoundError(f"Dataset list file not found at {list_file}")

        self.img_paths = []
        self.img_labels = []
        
        if is_csv:
            # Parse CSV (CheXpert style)
            df = pd.read_csv(list_file)
            
            # Map paths (strip prefixes that commonly exist in CheXpert paths)
            df['CleanPath'] = df['Path'].str.replace('CheXpert-v1.0-small/', '', regex=False)
            df['CleanPath'] = df['CleanPath'].str.replace('CheXpert-v1.0/', '', regex=False)
            
            paths_list = df['CleanPath'].tolist()
            self.img_paths = [os.path.join(image_dir, p) for p in paths_list]
            
            # Extract labels
            labels_list = []
            for _, row in df.iterrows():
                row_labels = []
                for label in labels:
                    if label in row:
                        val = row[label]
                        if pd.isna(val):
                            row_labels.append(0.0)
                        elif val == -1:
                            row_labels.append(1.0 if uncertainty_strategy == "ones" else 0.0)
                        else:
                            row_labels.append(float(val))
                    else:
                        row_labels.append(0.0)
                labels_list.append(row_labels)
            self.img_labels = labels_list
        else:
            # Parse space-separated TXT file (NIH ChestX-ray14 style)
            # Line format: image_name label_0 label_1 ... label_13
            with open(list_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    img_path = os.path.join(image_dir, parts[0])
                    # Parse label integers
                    labels_vals = [float(p) for p in parts[1:]]
                    
                    # If number of labels in the file doesn't match target classes, pad/clip
                    if len(labels_vals) < len(labels):
                        labels_vals += [0.0] * (len(labels) - len(labels_vals))
                    elif len(labels_vals) > len(labels):
                        labels_vals = labels_vals[:len(labels)]
                        
                    self.img_paths.append(img_path)
                    self.img_labels.append(labels_vals)
                    
        # Apply data percentage for subset training/eval
        if 0.0 < data_pct < 1.0:
            random.seed(seed)
            total_samples = len(self.img_paths)
            sampled_indices = random.sample(range(total_samples), int(total_samples * data_pct))
            self.img_paths = [self.img_paths[i] for i in sampled_indices]
            self.img_labels = [self.img_labels[i] for i in sampled_indices]

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        label = self.img_labels[idx]
        
        # Load image
        img = Image.open(img_path).convert("RGB")
        
        if self.transform:
            img = self.transform(img)
            
        return img, torch.tensor(label, dtype=torch.float32)


def get_official_transform(is_training: bool = False, image_size: int = 224) -> transforms.Compose:
    """
    Returns the official EVA-X image transformation pipeline.
    """
    mean = (0.49185243, 0.49185243, 0.49185243)
    std = (0.28509309, 0.28509309, 0.28509309)
    
    if is_training:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    else:
        # Resize to maintain ratio relative to 224-size images (e.g. 256 for 224 size)
        crop_pct = 224 / 256
        resize_size = int(image_size / crop_pct)
        return transforms.Compose([
            transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
