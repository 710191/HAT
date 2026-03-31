import cv2
import numpy as np
from sklearn.decomposition import PCA

def save_feature_map(feat, path, is_hr=False, x=None, y=None, size=None, epoch=0):
    # feat: (B, C, H, W)
    feat = feat[epoch % feat.shape[0]].cpu().numpy()  # (C, H, W)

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