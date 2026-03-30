import torch.nn as nn
from hat_arch import HAT

class HAT_feat(nn.Module):
    def __init__(self, hat):
        super().__init__()
        self.hat = hat

        # feature projection head
        self.conv_feature = nn.Conv2d(3, 128, 1)

    def forward(self, x):
        sr = self.hat(x)          # (B, 3, H, W)
        feat = self.conv_feature(sr)
        return feat