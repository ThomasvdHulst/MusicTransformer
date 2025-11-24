"""
Optimizer and learning rate scheduling for Music Transformer.
"""

# Import used libraries
import torch
from torch.optim import Optimizer, Adam, AdamW
from torch.optim.lr_scheduler import _LRScheduler
from typing import Optional


class TransformerLRScheduler(_LRScheduler):
    """
    Learning rate scheduler from the Transformer paper (Vaswani et al., 2017).
    The learning rate increases linearly during warmup, then decreases proportionally
    to the inverse square root of the step number:

    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))

    This is scaled by a factor to match the desired peak learning rate.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        d_model: int,
        warmup_steps: int,
        last_epoch: int = -1,
        verbose: bool = False,
    ):
        """
        Initialize Transformer learning rate scheduler.

        Args:
            optimizer: Wrapped optimizer
            d_model: Model dimension (used for scaling)
            warmup_steps: Number of warmup steps
            last_epoch: The index of last epoch
            verbose: If True, prints a message for each update
        """

        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.num_param_groups = len(optimizer.param_groups)

        # PyTorch version compatibility: older versions don't support 'verbose'
        try:
            super().__init__(optimizer, last_epoch=last_epoch, verbose=verbose)
        except TypeError:
            # Fallback for older PyTorch versions without 'verbose' parameter
            super().__init__(optimizer, last_epoch=last_epoch)


    def get_lr(self):
        """
        Calculate learning rate for current step.

        Original Transformer schedule from Vaswani et al. (2017):
        lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))

        This produces:
        - During warmup: linear increase
        - After warmup: inverse square root decay

        The d_model^(-0.5) scaling ensures larger models use smaller learning rates.
        """

        # PyTorch scheduler increments last_epoch before calling get_lr()
        # So last_epoch represents the current step (starting from 0)
        step = max(1, self.last_epoch + 1) # Convert to 1-indexed step, avoid zero

        # Original Transformer formula
        scale = self.d_model ** (-0.5)
        lr_factor = min(step ** (-0.5), step * (self.warmup_steps ** (-1.5)))

        return [base_lr * scale * lr_factor for base_lr in self.base_lrs]


def create_optimizer(model: torch.nn.Module, config) -> Optimizer:
    """
    Create optimizer based on configuration.

    Args:
        model: Model to optimize
        config: Training configuration

    Returns:
        Configured optimizer
    """

    # Get model parameters
    params = model.parameters()

    # Create optimizer
    if config.optimizer.lower() == "adam":
        optimizer = Adam(
            params,
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
            weight_decay=getattr(config, "weight_decay", 0.0),
        )
    elif config.optimizer.lower() == "adamw":
        optimizer = AdamW(
            params,
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
            weight_decay=config.weight_decay,
        )
    
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")

    return optimizer


def create_scheduler(
    optimizer: Optimizer,
    config,
    total_steps: Optional[int] = None,
) -> Optional[_LRScheduler]:
    """
    Create learning rate scheduler based on configuration.

    Args:
        optimizer: Optimizer to schedule
        config: Training configuration
        total_steps: Total number of training steps (required for cosine schedule)
        
        Returns:
        Configured scheduler or None if schedule is "constant"
    """

    if config.lr_schedule == "constant":
        return None

    elif config.lr_schedule == "transformer":
        return TransformerLRScheduler(
            optimizer=optimizer,
            d_model=config.d_model,
            warmup_steps=config.warmup_steps,
        )

    else:
        raise ValueError(f"Unknown learning rate schedule: {config.lr_schedule}")


def get_learning_rate(optimizer: Optimizer) -> float:
    """
    Get current learning rate from optimizer.

    Args:
        optimizer: Optimizer to get learning rate from

    Returns:
        Current learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']