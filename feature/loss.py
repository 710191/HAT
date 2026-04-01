import torch
import torch.nn.functional as F

def compute_loss(lr_feat, hr_crop_feat, hr_feat, criterion, x, y, upscale):
    # ===== matching loss =====
    feature_alignment_loss = criterion(lr_feat, hr_crop_feat)

    # ===== contrastive loss =====
    B = lr_feat.size(0)

    lr_vec = F.normalize(lr_feat.reshape(B, -1), dim=1)
    hr_vec = F.normalize(hr_crop_feat.reshape(B, -1), dim=1)

    sim = lr_vec @ hr_vec.T / 0.7  # temperature = 0.7
    labels = torch.arange(B, device=sim.device)

    contrast_loss = F.cross_entropy(sim, labels)

    # ===== pixel-level classification loss =====
    _, C, H1, W1 = lr_feat.shape
    _, _, H2, W2 = hr_feat.shape

    N1 = H1 * W1
    N2 = H2 * W2

    lr = F.normalize(lr_feat.view(B, C, N1), dim=1)
    hr = F.normalize(hr_feat.view(B, C, N2), dim=1)

    sim_pixel = torch.bmm(lr.transpose(1, 2), hr)  # (B, N1, N2)

    # GT index
    x_hr = x * upscale
    y_hr = y * upscale

    gt_idx = torch.zeros((B, N1), dtype=torch.long, device=lr_feat.device)

    for i in range(B):
        xi = int(x_hr[i])
        yi = int(y_hr[i])

        idx = 0
        for dx in range(H1):
            for dy in range(W1):
                gt_idx[i, idx] = (xi + dx) * W2 + (yi + dy)
                idx += 1

    sim_pixel = sim_pixel.view(B * N1, N2)
    gt_idx = gt_idx.view(-1)

    pixel_matching_loss = F.cross_entropy(sim_pixel, gt_idx)

    # ===== total loss =====
    total_loss = 10 * feature_alignment_loss + 0.1 * contrast_loss + 0.01 * pixel_matching_loss

    return total_loss, feature_alignment_loss, contrast_loss, pixel_matching_loss