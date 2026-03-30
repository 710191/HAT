import torch
import torch.nn.functional as F

def compute_loss(lr_feat, hr_crop_feat, criterion):
    # ===== matching loss =====
    match_loss = criterion(lr_feat, hr_crop_feat)

    # ===== contrastive loss =====
    B = lr_feat.size(0)

    lr_vec = F.normalize(lr_feat.reshape(B, -1), dim=1)
    hr_vec = F.normalize(hr_crop_feat.reshape(B, -1), dim=1)

    sim = lr_vec @ hr_vec.T / 0.7  # temperature = 0.7
    labels = torch.arange(B, device=sim.device)

    contrast_loss = F.cross_entropy(sim, labels)

    total_loss = 10 * match_loss + 0.1 * contrast_loss

    return total_loss, match_loss, contrast_loss