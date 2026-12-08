import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import ScoutRegressionResNet
from dataset import create_dataloaders


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(model, train_loader, val_loader, save_path: str, epochs: int = 40, lr: float = 1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = model.to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * images.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        scheduler.step()

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item() * images.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        current_lr = optimizer.param_groups[0]['lr']
        print(
            f"Epoch [{epoch+1:02d}/{epochs}] | LR: {current_lr:.6f} | "
            f"Train MAE: {epoch_train_loss:.4f} cm | Val MAE: {epoch_val_loss:.4f} cm"
        )

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved checkpoint (Val MAE: {best_val_loss:.4f} cm)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet-34 regression models for pediatric Dw.")
    parser.add_argument("--excel_path", type=str, default="./outputs/Dataset_Metadata.xlsx")
    parser.add_argument("--npy_dir", type=str, default="./outputs/Cropped_Scouts_NPY")
    parser.add_argument("--weights_dir", type=str, default="./weights")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.weights_dir, exist_ok=True)

    # 1. Train Volumetric Mean Dw Model
    print("\n--- Training Volumetric Mean Dw Model ---")
    train_loader_m, val_loader_m, _ = create_dataloaders(
        args.excel_path, args.npy_dir, target_col='Mean Dw (cm)', batch_size=args.batch_size, seed=args.seed
    )
    model_mean = ScoutRegressionResNet(pretrained=True)
    train_model(
        model_mean, train_loader_m, val_loader_m,
        save_path=os.path.join(args.weights_dir, "best_model_MEAN_dw.pth"),
        epochs=args.epochs, lr=args.lr
    )

    # 2. Train Central-Slice Dw Model
    print("\n--- Training Central-Slice Dw Model ---")
    train_loader_c, val_loader_c, _ = create_dataloaders(
        args.excel_path, args.npy_dir, target_col='Central Slice Dw (cm)', batch_size=args.batch_size, seed=args.seed
    )
    model_central = ScoutRegressionResNet(pretrained=True)
    train_model(
        model_central, train_loader_c, val_loader_c,
        save_path=os.path.join(args.weights_dir, "best_model_CENTRAL_dw.pth"),
        epochs=args.epochs, lr=args.lr
    )
