import cv2
import numpy as np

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