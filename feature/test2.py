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
from build import load_cfg, build_model 
from dataset import DIV2KFeatureDataset
from visualization import save_feature_map
from visualization import save_match_vis
from loss import compute_loss

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# dataset & dataloader
root = '../datasets/DIV2K_train_HR'
all_paths = sorted([os.path.join(root, x) for x in os.listdir(root)])
train_paths = all_paths[:96]
val_paths = all_paths[96:104]

train_dataset = DIV2KFeatureDataset(train_paths, mode='train')
val_dataset = DIV2KFeatureDataset(val_paths, mode='val')

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# model
cfg = load_cfg("config.yml")
model = build_model(cfg, device=device)

# load checkpoint
resume_dir = cfg['path']['resume_dir']
resume_epoch = 0
resume_path = f'{resume_dir}/hat_feat_epoch_{resume_epoch}.pth'

if resume_path is not None and os.path.exists(resume_path):
    print("Resume training from checkpoint", "resum_epoch =", resume_epoch)

    ckpt = torch.load(resume_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"], strict=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.load_state_dict(ckpt["optimizer"])

    start_epoch = ckpt["epoch"] + 1

else:
    print("Load pretrained HAT")
    resume_epoch = 0

    checkpoint = torch.load(cfg['path']['pretrain_network_g'], map_location=device)
    param_key = cfg['path'].get('param_key_g', None)
    state_dict = checkpoint[param_key] if param_key else checkpoint
    model.load_state_dict(state_dict, strict=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

criterion = nn.L1Loss()

# training loop
start_epoch = resume_epoch + 1
for epoch in range(start_epoch, 100):

    # training
    model.train()
    
    sum_total_loss = 0
    sum_feature_alignment_loss = 0
    sum_contrastive_loss = 0
    sum_pixel_matching_loss = 0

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
        x_up = x * upscale   
        y_up = y * upscale

        hr_crop_feat = []
        for i in range(hr_feat.shape[0]):
            xi, yi = x_up[i], y_up[i]
            hr_crop_feat.append(
                hr_feat[i:i+1, :, xi:xi+lr_feat.shape[2], yi:yi+lr_feat.shape[3]]
            )
        hr_crop_feat = torch.cat(hr_crop_feat, dim=0)

        total_loss, feature_alignment_loss, contrast_loss, pixel_matching_loss = compute_loss(
            lr_feat, hr_crop_feat, hr_feat,
            criterion, x, y, upscale
        )
        loss = total_loss

        sum_total_loss += total_loss.item()
        sum_feature_alignment_loss += feature_alignment_loss.item()
        sum_contrastive_loss += contrast_loss.item()
        sum_pixel_matching_loss += pixel_matching_loss.item()

        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} training loss: {sum_total_loss/len(train_loader):.6f} (feature alignment: {sum_feature_alignment_loss/len(train_loader):.6f}, contrastive: {sum_contrastive_loss/len(train_loader):.6f}, pixel matching: {sum_pixel_matching_loss/len(train_loader):.6f})")

    # validation
    model.eval()

    sum_total_loss = 0
    sum_feature_alignment_loss = 0
    sum_contrastive_loss = 0
    sum_pixel_matching_loss = 0

    with torch.no_grad():
        for val, (hr_img, lr_patch, (x, y)) in enumerate(val_loader):
            hr_img = hr_img.to(device)
            lr_patch = lr_patch.to(device)

            # HR feature（整張圖）
            hr_feat = model(hr_img)   # (B, C, 64*2, 64*2)

            # LR feature（小patch）
            lr_feat = model(lr_patch) # (B, C, 16*2, 16*2)


            # 對應 HR 位置（注意scale）
            upscale = cfg["network_g"]["upscale"]
            x_up = x * upscale   
            y_up = y * upscale

            hr_crop_feat = []
            for i in range(hr_feat.shape[0]):
                xi, yi = x_up[i], y_up[i]
                hr_crop_feat.append(
                    hr_feat[i:i+1, :, xi:xi+lr_feat.shape[2], yi:yi+lr_feat.shape[3]]
                )
            hr_crop_feat = torch.cat(hr_crop_feat, dim=0)

            total_loss, feature_alignment_loss, contrast_loss, pixel_matching_loss = compute_loss(
                lr_feat, hr_crop_feat, hr_feat,
                criterion, x, y, upscale
            )
            loss = total_loss

            sum_total_loss += total_loss.item()
            sum_feature_alignment_loss += feature_alignment_loss.item()
            sum_contrastive_loss += contrast_loss.item()
            sum_pixel_matching_loss += pixel_matching_loss.item()

            # save images for visualization

            # HR with red box
            save_feature_map(
                hr_feat,
                path=f"./output/epoch_{epoch}_val_{val}_HR_full.png",
                is_hr=True,
                x=x_up,
                y=y_up,
                size=lr_feat.shape[2],   # 注意用 lr_feat
                epoch = epoch
            )

            # HR cropped region
            save_feature_map(
                hr_crop_feat,
                path=f"./output/epoch_{epoch}_val_{val}_HR_crop.png",
                is_hr=False,
                epoch = epoch
            )

            # LR cropped region
            save_feature_map(
                lr_feat,
                path=f"./output/epoch_{epoch}_val_{val}_LR_crop.png",
                epoch = epoch
            )

            save_match_vis(
                hr_feat, 
                lr_feat, 
                path=f"./output/epoch_{epoch}_val_{val}_match.png",
                x=x_up,
                y=y_up,
                size=lr_feat.shape[2],   # 注意用 lr_feat
                epoch = epoch,
                num_lines=20
            )

        print(f"Epoch {epoch} validation loss: {sum_total_loss/len(val_loader):.6f} (feature alignment: {sum_feature_alignment_loss/len(val_loader):.6f}, contrastive: {sum_contrastive_loss/len(val_loader):.6f}, pixel matching: {sum_pixel_matching_loss/len(val_loader):.6f})")

    # my checkpoint
    if epoch % 10 == 0:
        save_path = f"{cfg['path']['resume_dir']}/hat_feat_epoch_{epoch}.pth"

        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, save_path)   

        print(f"Saved checkpoint to {save_path}")