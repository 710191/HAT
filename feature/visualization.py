import cv2
import numpy as np
from sklearn.decomposition import PCA

import torch
import torch.nn.functional as F

# ========= PCA =========
def to_img(feat):
    feat_np = feat.numpy()
    C, H, W = feat_np.shape
    feat_reshaped = feat_np.reshape(C, -1).T

    pca = PCA(n_components=3)
    feat_pca = pca.fit_transform(feat_reshaped)
    feat_pca = feat_pca.reshape(H, W, 3)

    feat_min = feat_pca.min(axis=(0,1), keepdims=True)
    feat_max = feat_pca.max(axis=(0,1), keepdims=True)
    feat_img = (feat_pca - feat_min) / (feat_max - feat_min + 1e-8)
    feat_img = (feat_img * 255).astype(np.uint8)
    return feat_img

def save_feature_map(feat, path, is_hr=False, x=None, y=None, size=None, epoch=0):
    # feat: (B, C, H, W)
    feat = feat[epoch % feat.shape[0]].cpu().numpy()  # (C, H, W)
    y = y[epoch % len(y)].item() if y is not None else None
    x = x[epoch % len(x)].item() if x is not None else None

    C, H, W = feat.shape
    feat_reshaped = feat.reshape(C, -1).T  # (H*W, C)

    # PCA 降到 3 維
    pca = PCA(n_components=3)
    feat_pca = pca.fit_transform(feat_reshaped)  # (H*W, 3)
    feat_pca = feat_pca.reshape(H, W, 3)

    # normalize 到 0~255
    feat_min = feat_pca.min(axis=(0,1), keepdims=True)
    feat_max = feat_pca.max(axis=(0,1), keepdims=True)
    feat_img = (feat_pca - feat_min) / (feat_max - feat_min + 1e-8)
    feat_img = (feat_img * 255).astype(np.uint8)


    # 如果是 HR → 畫框

    if is_hr:
        assert x is not None and y is not None and size is not None
        cv2.rectangle(feat_img, (y, x), (y + size, x + size), (0, 0, 255), 2)

    cv2.imwrite(path, feat_img)

def save_match_vis(hr_feat, lr_feat, path, x=None, y=None, size=None, epoch=0, num_lines=100):
    hr = hr_feat[epoch % hr_feat.shape[0]].cpu()  # (C, Hh, Wh)
    lr = lr_feat[epoch % lr_feat.shape[0]].cpu()  # (C, Hl, Wl)

    y = y[epoch % len(y)].item() if y is not None else None
    x = x[epoch % len(x)].item() if x is not None else None

    C, Hh, Wh = hr.shape
    _, Hl, Wl = lr.shape

    hr_img = to_img(hr)
    lr_img = to_img(lr)

    # ========= padding =========
    lr_pad = np.zeros((Hh, Wh, 3), dtype=np.uint8)
    lr_pad[y:y+size, x:x+size] = lr_img

    # ========= similarity =========
    hr_flat = hr.reshape(C, -1).T
    lr_flat = lr.reshape(C, -1).T

    hr_flat = F.normalize(hr_flat, dim=1)
    lr_flat = F.normalize(lr_flat, dim=1)

    sim = torch.matmul(lr_flat, hr_flat.T)

    sim_val, idx = sim.max(dim=1)  # 取最大 similarity

    # normalize similarity → 0~1（用於顏色）
    sim_min = sim_val.min()
    sim_max = sim_val.max()
    sim_norm = (sim_val - sim_min) / (sim_max - sim_min + 1e-8)

    idx = sim.argmax(dim=1)  # (Hl*Wl,)

    # ========= 拼接 =========
    canvas = np.concatenate([hr_img, lr_pad], axis=1)

    # ========= 隨機選 n 條 =========
    total = Hl * Wl
    n = min(num_lines, total)
    rand_idx = np.random.choice(total, n, replace=False)

    # ========= 畫線 =========
    for i in rand_idx:
        lr_y = i // Wl
        lr_x = i % Wl

        hr_i = idx[i].item()
        hr_y = hr_i // Wh
        hr_x = hr_i % Wh

        pt_hr = (hr_x, hr_y)
        pt_lr = (lr_x + Wh + x, lr_y + y)

        s = sim_norm[i].item()

        cv2.line(canvas, pt_lr, pt_hr, (0, int(s * 255), int((1 - s) * 255)), 1)

    cv2.rectangle(canvas, (y, x), (y + size, x + size), (0, 0, 255), 2)

    cv2.imwrite(path, canvas)