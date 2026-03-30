import yaml
import torch
from hat_arch import HAT
from hat_feat import HAT_feat

# load model
def load_cfg(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def build_model(cfg, device="cuda"):
    net_cfg = cfg["network_g"].copy()

    # 如果你 YAML 有 type，就保留（未來可擴展）
    model_type = net_cfg.pop("type", "HAT")

    if model_type == "HAT":
        model = HAT(**net_cfg)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model.to(device)