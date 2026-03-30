import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.utils import save_image
from torch.utils.data import DataLoader, Subset

import os
import random
import cv2
import yaml
import numpy as np
from tqdm import tqdm

from hat_arch import HAT
from hat_feat import HAT_feat
from build import load_cfg, build_model 
from dataset import DIV2KFeatureDataset
from visualization import save_feature_map
from loss import compute_loss

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# dataset & dataloader
dataset = DIV2KFeatureDataset(root='../datasets/DIV2K_train_HR')

train_idx = list(range(96))  # 前 96 張做 train
val_idx = list(range(97, 104))  # 後 8 張做 validation
train_dataset = Subset(dataset, train_idx)
val_dataset = Subset(dataset, val_idx)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=True)

# model
cfg = load_cfg("config.yml")
backbone = build_model(cfg, device=device)

# load checkpoint
if cfg["path"].get("resume_state", None) is not None and os.path.exists(cfg["path"]["resume_state"]):
    print("Resume training from checkpoint")

    ckpt = torch.load(cfg["path"]["resume_state"], map_location=device)
    model = HAT_feat(backbone).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.load_state_dict(ckpt["optimizer"])

    start_epoch = ckpt["epoch"] + 1

else:
    print("Load pretrained HAT")

    checkpoint = torch.load(cfg['path']['pretrain_network_g'], map_location=device)
    param_key = cfg['path'].get('param_key_g', None)
    state_dict = checkpoint[param_key] if param_key else checkpoint
    backbone.load_state_dict(state_dict, strict=False)
    
    model = HAT_feat(backbone).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

criterion = nn.L1Loss()

# training loop
for epoch in range(100):

    # training
    model.train()
    
    train_match_loss = 0
    train_contrastive_loss = 0
    train_loss = 0

    for hr_img, lr_patch, (x, y) in tqdm(train_loader, desc="Processing batches"):
        hr_img = hr_img.to(device)
        lr_patch = lr_patch.to(device)

        optimizer.zero_grad()

        # HR feature（整張圖）
        hr_feat = model(hr_img)   # (B, C, 64*2, 64*2)

        # LR feature（小patch）
        lr_feat = model(lr_patch) # (B, C, 16*2, 16*2)


        # 對應 HR 位置（注意scale）
        upscale = cfg["network_g"]["upscale"]
        x = x * upscale   
        y = y * upscale

        hr_crop_feat = []
        for i in range(hr_feat.shape[0]):
            xi, yi = x[i], y[i]
            hr_crop_feat.append(
                hr_feat[i:i+1, :, xi:xi+lr_feat.shape[2], yi:yi+lr_feat.shape[3]]
            )
        hr_crop_feat = torch.cat(hr_crop_feat, dim=0)

        total_loss, match_loss, contrast_loss = compute_loss(lr_feat, hr_crop_feat, criterion)
        loss = total_loss

        train_match_loss += match_loss.item()
        train_contrastive_loss += contrast_loss.item()
        train_loss += loss.item()

        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} training loss: {train_loss/len(train_loader):.6f} (match: {train_match_loss/len(train_loader):.6f}, contrastive: {train_contrastive_loss/len(train_loader):.6f})")

    # validation
    model.eval()

    val_match_loss = 0
    val_contrastive_loss = 0
    val_loss = 0.0
    
    with torch.no_grad():
        for i, (hr_img, lr_patch, (x, y)) in enumerate(val_loader):
            hr_img, lr_patch = hr_img.to(device), lr_patch.to(device)

            hr_feat = model(hr_img)
            lr_feat = model(lr_patch)

            xi, yi = x[0].item(), y[0].item()

            hr_crop_feat = hr_feat[:, :, xi:xi+lr_feat.shape[2], yi:yi+lr_feat.shape[3]]

            total_loss, match_loss, contrast_loss = compute_loss(lr_feat, hr_crop_feat, criterion)
            loss = total_loss

            val_match_loss += match_loss.item()
            val_contrastive_loss += contrast_loss.item()
            val_loss += loss.item()

            # save images for visualization

            # HR with red box
            save_feature_map(
                hr_feat,
                path=f"./output/epoch_{epoch}_val_{i}_HR_full.png",
                is_hr=True,
                x=xi,
                y=yi,
                size=lr_feat.shape[2]   # 注意用 lr_feat
            )

            # HR cropped region
            hr_crop_vis = hr_feat[:, :, xi:xi+lr_feat.shape[2], yi:yi+lr_feat.shape[3]]

            save_feature_map(
                hr_crop_vis,
                path=f"./output/epoch_{epoch}_val_{i}_HR_crop.png",
                is_hr=False
            )

            # LR cropped region
            save_feature_map(
                lr_feat,
                path=f"./output/epoch_{epoch}_val_{i}_LR_crop.png"
            )

        print(f"Epoch {epoch} validation loss: {val_loss/len(val_loader):.6f} (match: {val_match_loss/len(val_loader):.6f}, contrastive: {val_contrastive_loss/len(val_loader):.6f})")

    # my checkpoint
    if epoch % 10 == 0:
        save_path = f"./checkpoints/hat_feat_epoch_{epoch}.pth"

        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, save_path)   

        print(f"Saved checkpoint to {save_path}")