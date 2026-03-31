import torchvision.transforms as T
from torch.utils.data import Dataset

import os
import random
from PIL import Image

class DIV2KFeatureDataset(Dataset):
    def __init__(self, paths, img_size=64, crop_size=16, mode='train'):
        self.paths = paths
        self.img_size = img_size
        self.crop_size = crop_size
        self.mode = mode

        self.to_tensor = T.ToTensor()
        self.resize = T.Resize((img_size, img_size))

        # ✔ 每次重新跑程式會變的 seed
        self.seed = random.randint(0, 10**9)

        self.seed = 1234

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')

        img = self.resize(img)
        img = self.to_tensor(img)

        C, H, W = img.shape

        if self.mode == 'train':
            x = random.randint(0, H - self.crop_size)
            y = random.randint(0, W - self.crop_size)

        else:
            rng = random.Random(self.seed + idx)
            x = rng.randint(0, H - self.crop_size)
            y = rng.randint(0, W - self.crop_size)

        lr_patch = img[:, x:x+self.crop_size, y:y+self.crop_size]

        return img, lr_patch, (x, y)