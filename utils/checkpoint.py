"""Saving and restoring training checkpoints.

A checkpoint holds everything needed to rebuild a run: the model weights, the
optimizer/scheduler state, and the config the model was built from. The config
is stored alongside the weights because the embedding tables are sized from it
(notably `vocab_size`, which the tokenizer -- not the YAML -- decides), so the
model has to be reconstructed with the same values before the state dict fits.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_DIR = os.path.join("runs", "checkpoint")


def save_checkpoint(model, optimizer=None, lr_scheduler=None, config=None, epoch=None,
                    checkpoint_dir=DEFAULT_CHECKPOINT_DIR, run_name=None):
    """Write a checkpoint to `<checkpoint_dir>/<run_name>.pt` and return its path.

    The directory is created if it does not already exist.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    run_name = run_name or "checkpoint"
    path = os.path.join(checkpoint_dir, f"{run_name}.pt")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "lr_scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "config": config,
        "epoch": epoch,
    }

    torch.save(checkpoint, path)
    logger.info("Saved checkpoint to: %s", path)
    return path


def load_checkpoint(path, model, optimizer=None, lr_scheduler=None, device=None):
    """Restore a checkpoint in place and return the raw checkpoint dict.

    `model` must already be built with the same config the checkpoint was saved
    with -- see `checkpoint["config"]` for those values. `optimizer` and
    `lr_scheduler` are restored only if both they and their saved state exist,
    so a checkpoint can also be loaded for inference alone.
    """
    # weights_only=True refuses to unpickle arbitrary objects; the checkpoint is
    # plain tensors and a config dict, so nothing here needs the escape hatch.
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    state_dict = {
        key: value for key, value in checkpoint["model_state_dict"].items()
        if not key.endswith(("cos_table", "sin_table", "causal_mask", "inv_freq"))
    }
    model.load_state_dict(state_dict)
    if device is not None:
        model.to(device)

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if lr_scheduler is not None and checkpoint.get("lr_scheduler_state_dict") is not None:
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])

    logger.info("Loaded checkpoint from: %s (epoch %s)", path, checkpoint.get("epoch"))
    return checkpoint
