"""Joint training and fine-tuning for the three fusion scenarios."""

import argparse
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from timm.optim.optim_factory import param_groups_weight_decay

from dataloader.train_pairs import TrainingPairs
from engine_train import train_one_epoch
from model import ViT_MAE
from split_manifest import load_config, read_pairs
from util.checkpoint_utils import load_fusion_checkpoint, load_mae_backbone


def build_loaders(config, rank, world_size):
    records = read_pairs(config["split_json"], "train")
    loaders = {}
    for task in ("VIF", "MEF", "MFF"):
        task_records = [row for row in records if row["label"] == task]
        if not task_records:
            raise ValueError(f"No training images for {task}")
        dataset = TrainingPairs(task_records, config)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
        loaders[task] = DataLoader(
            dataset, sampler=sampler, batch_size=config["batch_size"],
            num_workers=config["num_workers"], pin_memory=True,
        )
    return loaders


def train(config):
    if not torch.cuda.is_available() or not config["device"].startswith("cuda"):
        raise RuntimeError("Fusion training requires a CUDA-enabled PyTorch installation.")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    device = torch.device("cuda", torch.cuda.current_device()) if distributed else torch.device(config["device"])
    seed = config["seed"] + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    loaders = build_loaders(config, rank, world_size)
    model = getattr(ViT_MAE, config["model_type"])(config)
    base = config["ftem"].get("base_checkpoint")
    if base:
        load_fusion_checkpoint(model, base)
    else:
        load_mae_backbone(model, config["pretrain_weight_path"])
    model.to(device)
    if rank == 0:
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {count:,}")
    training_model = model
    if distributed:
        training_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index], find_unused_parameters=True
        )
    groups = param_groups_weight_decay(model, config["weight_decay"])
    optimizer = torch.optim.AdamW(groups, lr=config["lr"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")
    output = Path(config["output_dir"])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    for epoch in range(config["epochs"]):
        for loader in loaders.values():
            loader.sampler.set_epoch(epoch)
        loss = train_one_epoch(training_model, loaders, optimizer, device, epoch, scaler, config)
        if rank == 0:
            target = output / f"checkpoint-{epoch}-{config['method_name']}.pth"
            torch.save({"model": model.state_dict()}, target)
            print(f"Epoch {epoch + 1}/{config['epochs']}  loss={loss:.4f}  saved {target}", flush=True)
    if distributed:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", default="FG-MoA/config/train.yaml")
    args = parser.parse_args()
    train(load_config(args.config_path))


if __name__ == "__main__":
    main()
