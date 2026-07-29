import torch.optim.lr_scheduler as lr_scheduler

def get_lr_scheduler(optimizer, warm_up_steps, total_steps, start_factor=1e-8, eta_min=1e-8):
    """
    Returns a learning rate scheduler that first linearly warms up the learning rate over
    ``warm_up_steps`` optimizer steps, and then applies cosine decay over the remaining
    ``total_steps - warm_up_steps`` steps.

    The scheduler is expected to be stepped once per optimizer step (i.e. per batch).

    Args:
        optimizer: the optimizer to schedule.
        warm_up_steps: number of steps to linearly ramp the LR up to the base LR.
        total_steps: total number of optimizer steps across the whole run.
        start_factor: fraction of the base LR to start warmup from.
        eta_min: minimum LR the cosine decay anneals down to.
    """
    linear_warmup = lr_scheduler.LinearLR(
        optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warm_up_steps)
    cosine_decay = lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps - warm_up_steps, eta_min=eta_min)
    scheduler = lr_scheduler.SequentialLR(
        optimizer, schedulers=[linear_warmup, cosine_decay], milestones=[warm_up_steps])

    return scheduler
