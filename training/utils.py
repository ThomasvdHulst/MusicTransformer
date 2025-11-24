"""
Utility functions for training Music Transformer.

Includes checkpointing, logging, metrics, and sample generation.
"""

# Import used libraries
import json
import torch
import random
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import shutil


def set_seed(seed: int, deterministic: bool = False):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed
        deterministic: If True, use deterministic algorithms (slower but reproducible)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.

    Args:
        model: PyTorch model

    Returns:
        Dictionary with parameter counts
    """

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params,
    }


def format_number(num: int) -> str:
    """Format large numbers with K, M, B suffixes."""
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return str(num)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    step: int,
    epoch: int,
    best_loss: float,
    config: Any,
    checkpoint_dir: str,
    is_best: bool = False,
):
    """
    Save training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Learning rate scheduler state
        step: Current training step
        epoch: Current epoch
        best_loss: Best validation loss so far
        config: Training configuration
        checkpoint_dir: Directory to save checkpoint
        is_best: If True, also save as best model
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare checkpoint
    checkpoint = {
        'step': step,
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_loss': best_loss,
        'config': config.to_dict() if hasattr(config, 'to_dict') else config,
    }
    
    # Save checkpoint
    checkpoint_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")
    
    # Save as best model if applicable
    if is_best:
        best_path = checkpoint_dir / "best_model.pt"
        shutil.copy(checkpoint_path, best_path)
        print(f"Saved best model to {best_path}")
    
    # Save as latest checkpoint
    latest_path = checkpoint_dir / "latest_checkpoint.pt"
    shutil.copy(checkpoint_path, latest_path)
    
    # Clean up old checkpoints (keep last 3)
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_step_*.pt"))
    if len(checkpoints) > 3:
        for old_checkpoint in checkpoints[:-3]:
            old_checkpoint.unlink()


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
        device: Device to load checkpoint on

    Returns:
        Dictionary with checkpoint metadata
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    # Load to CPU first to avoid device compatibility issues
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load optimizer state
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Load scheduler state
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Loaded checkpoint from step {checkpoint['step']}, epoch {checkpoint['epoch']}")
    
    return {
        'step': checkpoint.get('step', 0),
        'epoch': checkpoint.get('epoch', 0),
        'best_loss': checkpoint.get('best_loss', float('inf')),
    }


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    """Track training metrics over time."""
    
    def __init__(self):
        self.metrics = {}
    
    def update(self, metrics: Dict[str, float]):
        """Update metrics."""
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = AverageMeter()
            self.metrics[key].update(value)
    
    def get_averages(self) -> Dict[str, float]:
        """Get average values."""
        return {key: meter.avg for key, meter in self.metrics.items()}
    
    def reset(self):
        """Reset all meters."""
        for meter in self.metrics.values():
            meter.reset()


def save_samples(
    samples: torch.Tensor,
    step: int,
    output_dir: str,
    encoder=None,
):
    """
    Save generated samples.
    
    Args:
        samples: Generated token sequences of shape (batch, seq_len)
        step: Current training step
        output_dir: Directory to save samples
        encoder: MIDI encoder to decode samples (optional)
    """
    output_dir = Path(output_dir) / "samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save raw tokens
    tokens_path = output_dir / f"sample_step_{step}_tokens.pt"
    torch.save(samples, tokens_path)
    print(f"Saved samples to {tokens_path}")


def save_training_info(config: Any, output_dir: str):
    """
    Save training configuration and environment info.
    
    Args:
        config: Training configuration
        output_dir: Directory to save info
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    info = {
        'config': config.to_dict() if hasattr(config, 'to_dict') else str(config),
        'timestamp': datetime.now().isoformat(),
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
    }
    
    # Save as JSON
    info_path = output_dir / "training_info.json"
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"Saved training info to {info_path}")


def format_time(seconds: float) -> str:
    """Format time in seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def print_training_header(config: Any):
    """Print training configuration header."""
    print("=" * 80)
    print("Music Transformer Training")
    print("=" * 80)
    print(f"Experiment: {config.experiment_name}")
    print(f"Model: {config.d_model}d x {config.num_layers}L x {config.num_heads}H")
    print(f"Sequence length: {config.seq_length}")
    print(f"Batch size: {config.batch_size} (effective: {config.effective_batch_size})")
    print(f"Learning rate: {config.learning_rate} (schedule: {config.lr_schedule})")
    print(f"Device: {config.device}")
    print("=" * 80)