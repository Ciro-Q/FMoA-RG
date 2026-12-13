# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# Adapted from https://github.com/facebookresearch/mae
# CC BY-NC 4.0: https://github.com/facebookresearch/mae/blob/main/LICENSE
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import torch
from torch import distributed as dist

from util.lr_sched import adjust_learning_rate


def repeat_batches(loader):
    """Restart shorter loaders without caching their images or augmentations."""
    while True:
        yield from loader


def train_one_epoch(model, loaders, optimizer, device, epoch, scaler, config):
    """Each VIF batch is followed by one MEF and one MFF optimizer update."""
    model.train()
    mef = repeat_batches(loaders["MEF"])
    mff = repeat_batches(loaders["MFF"])
    steps = len(loaders["VIF"])
    total = torch.zeros((), device=device)
    for step, vif in enumerate(loaders["VIF"]):
        adjust_learning_rate(optimizer, epoch + step / steps, config)
        for task, (a, b, metadata) in enumerate((vif, next(mef), next(mff))):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                losses, _, _ = model(
                    a.to(device, non_blocking=True), b.to(device, non_blocking=True),
                    task, epoch, keyword_info=metadata,
                )
                loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}, task {task}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach()
    if dist.is_initialized():
        dist.all_reduce(total)
        total /= dist.get_world_size()
    return total.item() / steps
