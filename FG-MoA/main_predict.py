"""Fuse the selected image pairs with a trained FMoA-RG checkpoint."""

import argparse
from pathlib import Path

import torch

from dataloader.dataloader_evaluate import EvaluateDataSet
from model import ViT_MAE
from split_manifest import load_config, read_pairs
from util.checkpoint_utils import load_fusion_checkpoint


def fuse_pair(model, first, second, metadata, device, batch_size):
    if first.ndim == 3:
        first, second = first.unsqueeze(0), second.unsqueeze(0)
    predictions = []
    for a, b in zip(first.split(batch_size), second.split(batch_size)):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            _, fused, _ = model(
                a.to(device), b.to(device), metadata["task_index"], keyword_info=metadata
            )
        predictions.append(fused.float().cpu())
    return torch.cat(predictions) if len(predictions) > 1 else predictions[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", default="FG-MoA/config/predict.yaml")
    args = parser.parse_args()
    config = load_config(args.config_path)
    checkpoint = Path(config["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Fusion checkpoint: {checkpoint}")
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a CUDA-enabled PyTorch installation.")

    records = read_pairs(config["split_json"], config.get("split", "test"))
    batch_size = int(config.get("window_batch_size", 4))
    if batch_size < 1:
        raise ValueError("window_batch_size must be positive")
    dataset = EvaluateDataSet(records, config)
    model = getattr(ViT_MAE, config["model_type"])(config)
    load_fusion_checkpoint(model, checkpoint)
    model = model.to(device).eval()

    with torch.inference_mode():
        for index, (first, second, metadata) in enumerate(dataset):
            fused = fuse_pair(model, first, second, metadata, device, batch_size)
            dataset.save_img_NewLoader(fused, config["result_path"], metadata)
            if (index + 1) % 50 == 0 or index + 1 == len(dataset):
                print(f"Fused {index + 1}/{len(dataset)} pairs", flush=True)


if __name__ == "__main__":
    main()
