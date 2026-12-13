"""Load MAE initialization or a complete trained fusion model."""

import torch


def read_state(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict", "params", "net"):
        if isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
            break
    return {k[7:] if k.startswith("module.") else k: v for k, v in checkpoint.items()}


def load_mae_backbone(model, path):
    """Freeze MAE parameters, leaving new adapters and fusion layers trainable."""
    state = read_state(path)
    if not any(key.startswith("blocks.") for key in state) or "patch_embed.proj.weight" not in state:
        raise ValueError(f"Expected a MAE backbone checkpoint at {path}")
    model.load_state_dict(state, strict=False)
    for name, parameter in model.named_parameters():
        if name in state:
            parameter.requires_grad_(False)


def load_fusion_checkpoint(model, path):
    state = read_state(path)
    result = model.load_state_dict(state, strict=False)
    missing = set(result.missing_keys).intersection(dict(model.named_parameters()))
    if missing:
        raise ValueError(f"Incomplete FMoA-RG checkpoint. Missing parameters: {sorted(missing)[:8]}")
