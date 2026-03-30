import os
import random
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
from hat_arch import HAT
from torch.utils.data import DataLoader
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset
import yaml
from torchvision.utils import save_image
import torch.nn.functional as F
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

class DIV2KFeatureDataset(Dataset):
    def __init__(self, root, img_size=64, crop_size=16):
        self.paths = [os.path.join(root, x) for x in os.listdir(root)]
        self.img_size = img_size
        self.crop_size = crop_size

        self.to_tensor = T.ToTensor()
        self.resize = T.Resize((img_size, img_size))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')

        # ✅ 先統一大小 256x256
        img = self.resize(img)
        img = self.to_tensor(img)  # (C,256,256)

        C, H, W = img.shape  # 一定是256

        # ✅ 隨機切一塊 16x16
        x = random.randint(0, H - self.crop_size)
        y = random.randint(0, W - self.crop_size)

        lr_patch = img[:, x:x+self.crop_size, y:y+self.crop_size]

        # ✅ 回傳：
        # img = HR整張圖
        # lr_patch = 小塊
        # (x, y) = 座標
        return img, lr_patch, (x, y)
    
def build_hat_from_cfg(cfg, device='cuda'):
    """
    根據 yml 配置建立 HAT model
    cfg: dict，包含 network_g 配置
    device: 'cuda' 或 'cpu'
    """
    net_cfg = cfg["network_g"]
    # 過濾掉 HAT init 裡沒有的 key（保險）
    valid_keys = [
        "upscale", "in_chans", "img_size", "window_size", "embed_dim",
        "depths", "num_heads", "mlp_ratio", "upsampler", "resi_connection",
        "compress_ratio", "squeeze_factor", "conv_scale", "overlap_ratio", "img_range"
    ]
    hat_args = {k: net_cfg[k] for k in valid_keys if k in net_cfg}

    model = HAT(**hat_args).to(device)
    return model

dataset = DIV2KFeatureDataset(root='../datasets/DIV2K_train_HR')

train_idx = list(range(96))  # 前 95 張做 train
val_idx = list(range(97, 104))  # 後 5 張做 validation

train_dataset = Subset(dataset, train_idx)
val_dataset = Subset(dataset, val_idx)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=True)

upscale = 2

def save_feature_map(feat, path, is_hr=False, x=None, y=None, size=None):
    # feat: (B, C, H, W)
    feat = feat[0].mean(dim=0).cpu().numpy()  # (H, W)

    # normalize 到 0~255
    feat = (feat - feat.min()) / (feat.max() + 1e-8)
    feat = (feat * 255).astype(np.uint8)

    # 轉 RGB
    feat = cv2.cvtColor(feat, cv2.COLOR_GRAY2BGR)

    # 如果是 HR → 畫框
    if is_hr:
        assert x is not None and y is not None and size is not None
        cv2.rectangle(feat, (y, x), (y + size, x + size), (0, 0, 255), 2)

    cv2.imwrite(path, feat)

# 讀 yml
with open("config.yml", "r") as f:
    cfg = yaml.safe_load(f)
model = build_hat_from_cfg(cfg, device=device)
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
"""
checkpoint = torch.load(cfg['path']['pretrain_network_g'], map_location=device)

# 如果有 param_key_g，取對應 key
param_key = cfg['path'].get('param_key_g', None)
if param_key is not None:
    state_dict = checkpoint[param_key]
else:
    state_dict = checkpoint

# 載入權重
model.load_state_dict(state_dict, strict=cfg['path']['strict_load_g'])
"""

for epoch in range(10):
    model.train()
    train_match_loss = 0
    train_contrastive_loss = 0
    train_loss = 0

    for hr_img, lr_patch, (x, y) in tqdm(train_loader, desc="Processing batches"):
        hr_img = hr_img.to(device)
        lr_patch = lr_patch.to(device)

        optimizer.zero_grad()

        # HR feature（整張圖）
        hr_feat = model(hr_img)   # (B, C, H, W)

        # LR feature（小patch）
        lr_feat = model(lr_patch) # (B, C, 16, 16)

        #print("hr_feat:", hr_feat.shape)  # (B, C, 256, 256)
        #print("lr_feat:", lr_feat.shape)  # (B, C, 16, 16)

        # 對應 HR 位置（注意scale）
        x = x * upscale   # 已經是HR座標
        y = y * upscale

        hr_crop_feat = []
        for i in range(hr_feat.shape[0]):
            xi, yi = x[i], y[i]
            hr_crop_feat.append(
                hr_feat[i:i+1, :, xi:xi+lr_feat.shape[2], yi:yi+lr_feat.shape[3]]
            )

            #print(hr_crop_feat[i].shape)  # (1, C, 16, 16)
        hr_crop_feat = torch.cat(hr_crop_feat, dim=0)

        # ===== 1. matching loss =====
        match_loss = criterion(lr_feat, hr_crop_feat)

        # ===== 2. contrastive loss =====
        B = lr_feat.size(0)

        # flatten
        lr_vec = lr_feat.view(B, -1)
        hr_vec = hr_crop_feat.view(B, -1)

        # normalize（很重要）
        lr_vec = F.normalize(lr_vec, dim=1)
        hr_vec = F.normalize(hr_vec, dim=1)

        # similarity matrix (B x B)
        sim = lr_vec @ hr_vec.T

        # label: 對角線是正樣本
        labels = torch.arange(B).to(sim.device)

        contrast_loss = F.cross_entropy(sim, labels)

        # ===== 3. total loss =====
        loss = match_loss + 0.1 * contrast_loss


        train_match_loss += match_loss.item()
        train_contrastive_loss += contrast_loss.item()
        train_loss += loss.item()

        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} training loss: {train_loss/len(train_loader):.6f} (match: {train_match_loss/len(train_loader):.6f}, contrastive: {train_contrastive_loss/len(train_loader):.6f})")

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

            # ===== 對應區塊 =====
            hr_crop_feat = hr_feat[:, :, xi:xi+lr_feat.shape[2], yi:yi+lr_feat.shape[3]]

            # ===== 1. matching loss =====
            match_loss = criterion(lr_feat, hr_crop_feat)

            # ===== 2. contrastive loss =====
            B = lr_feat.size(0)

            # flatten
            lr_vec = lr_feat.view(B, -1)
            hr_vec = hr_crop_feat.reshape(B, -1)

            # normalize（很重要）
            lr_vec = F.normalize(lr_vec, dim=1)
            hr_vec = F.normalize(hr_vec, dim=1)

            # similarity matrix (B x B)
            sim = lr_vec @ hr_vec.T

            # label: 對角線是正樣本
            labels = torch.arange(B).to(sim.device)

            contrast_loss = F.cross_entropy(sim, labels)

            # ===== 3. total loss =====
            loss = match_loss + 0.1 * contrast_loss


            val_match_loss += match_loss.item()
            val_contrastive_loss += contrast_loss.item()
            val_loss += loss.item()

            # ===== 存圖 =====

            # HR（有紅框）
            save_feature_map(
                hr_feat,
                path=f"./output/epoch_{epoch}_val_{i}_HR.png",
                is_hr=True,
                x=xi,
                y=yi,
                size=lr_feat.shape[2]   # 注意用 lr_feat
            )

            # LR（沒框）
            save_feature_map(
                lr_feat,
                path=f"./output/epoch_{epoch}_val_{i}_LR.png"
            )
        val_loss /= len(val_loader)
        print(f"Epoch {epoch} validation loss: {val_loss:.6f} (match: {val_match_loss/len(val_loader):.6f}, contrastive: {val_contrastive_loss/len(val_loader):.6f})")
