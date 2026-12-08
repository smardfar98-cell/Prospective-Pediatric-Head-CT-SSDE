import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split


class PediatricScoutDataset(Dataset):
    """PyTorch Dataset for cropped pediatric lateral scout radiographs."""
    def __init__(self, dataframe: pd.DataFrame, npy_dir: str, target_column: str = 'Mean Dw (cm)', transform=None):
        self.data = dataframe.reset_index(drop=True)
        self.npy_dir = npy_dir
        self.target_column = target_column
        self.transform = transform

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        patient_id = self.data.loc[idx, 'Patient']
        npy_path = os.path.join(self.npy_dir, f"{patient_id}.npy")

        # Radiometric windowing [-1000, 2000] HU and linear normalization to [0, 1]
        hu_matrix = np.load(npy_path)
        hu_clipped = np.clip(hu_matrix, -1000.0, 2000.0)
        hu_normalized = (hu_clipped - (-1000.0)) / (2000.0 - (-1000.0))

        image_tensor = torch.tensor(hu_normalized, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(self.data.loc[idx, self.target_column], dtype=torch.float32)

        if self.transform:
            image_tensor = self.transform(image_tensor)

        return image_tensor, label


def get_transforms():
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256), antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize((256, 256), antialias=True),
    ])
    return train_transforms, eval_transforms


def create_dataloaders(excel_path: str, npy_dir: str, target_col: str, batch_size: int = 4, seed: int = 42):
    df = pd.read_excel(excel_path)
    df_clean = df[df['Status'] == 'Clean'].copy()

    # 70% Train / 15% Validation / 15% Holdout Test split
    train_val_df, test_df = train_test_split(df_clean, test_size=0.15, random_state=seed)
    train_df, val_df = train_test_split(train_val_df, test_size=0.1765, random_state=seed)

    test_out_path = os.path.join(os.path.dirname(excel_path), 'Holdout_Test_Set.xlsx')
    test_df.to_excel(test_out_path, index=False)

    train_tf, eval_tf = get_transforms()
    train_dataset = PediatricScoutDataset(train_df, npy_dir, target_col, transform=train_tf)
    val_dataset = PediatricScoutDataset(val_df, npy_dir, target_col, transform=eval_tf)
    test_dataset = PediatricScoutDataset(test_df, npy_dir, target_col, transform=eval_tf)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader
