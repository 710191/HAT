import torchvision.transforms as T
from torch.utils.data import Dataset

import os
import random
from PIL import Image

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
        # (x, y) = 左上座標
        return img, lr_patch, (x, y)