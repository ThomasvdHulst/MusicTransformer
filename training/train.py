"""
Main training script for Music Transformer.

Simple usage:

    # Test with tiny model (fast, for debugging):
    python train.py --config tiny
    
    # Train medium model (good performance, reasonable speed):
    python train.py --config medium
    
    # Train full Google model (best quality, slow):
    python train.py --config full
    
    # Resume from checkpoint:
    python train.py --config medium --resume checkpoints/latest_checkpoint.pt
    
    # Custom data directory:
    python train.py --config tiny --data_dir /path/to/maestro
"""

# Import used libraries
import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from torch.utils.data import DataLoader

# Config, trainer, utils (try package, then local)
try:
    from training.config import (
        TrainingConfig,
        get_tiny_config,
        get_medium_config,
        get_full_config,
    )
    from training.trainer import Trainer
    from training.utils import set_seed, print_training_header
except ImportError:
    from config import (
        TrainingConfig,
        get_tiny_config,
        get_medium_config,
        get_full_config,
    )
    from trainer import Trainer
    from utils import set_seed, print_training_header


# Model (prefer local path import first to avoid package shadowing)
try:
    sys.path.append(str(Path(__file__).parent.parent / "model"))
    from transformer import MusicTransformer
except ImportError:
    from model.transformer import MusicTransformer

# Data (prefer local path import first; avoid 'data' package name collision)
try:
    sys.path.append(str(Path(__file__).parent.parent / "data"))
    from maestro import MAESTRODataset
except ImportError:
    from data.maestro import MAESTRODataset


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Train Music Transformer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Quick test on tiny model
    python train.py --config tiny
    
    # Train medium model  
    python train.py --config medium
    
    # Train full Google model
    python train.py --config full
    
    # Resume training
    python train.py --config medium --resume checkpoints/latest_checkpoint.pt
        """,
    )
    
    # Main configuration choice
    parser.add_argument(
        "--config",
        type=str,
        default="tiny",
        choices=["tiny", "medium", "full"],
        help="""
        Choose model size:
          tiny   - Fast testing (2 layers, 128d, 5 pieces)
          medium - Good balance (4 layers, 256d, 2 years)
          full   - Exact Google size (6 layers, 512d, all data)
        """,
    )
    
    # Optional overrides
    parser.add_argument(
        "--data_dir",
        type=str,
        help="Path to MAESTRO dataset (default: ../DataFiles/MAESTRO)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        help="Custom experiment name (default: auto-generated)",
    )
    parser.add_argument(
        "--no_tensorboard",
        action="store_true",
        help="Disable TensorBoard logging",
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging",
    )
    
    return parser.parse_args()


def create_config(args) -> TrainingConfig:
    """
    Create training configuration from arguments.
    
    Args:
        args: Command line arguments
        
    Returns:
        Training configuration
    """
    # Select predefined config
    config_map = {
        "tiny": get_tiny_config,
        "medium": get_medium_config,
        "full": get_full_config,
    }
    
    config = config_map[args.config]()
    
    # Apply overrides
    if args.data_dir:
        config.data_dir = args.data_dir
    
    if args.resume:
        config.resume_from_checkpoint = args.resume
    
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    
    if args.no_tensorboard:
        config.use_tensorboard = False
    
    if args.use_wandb:
        config.use_wandb = True
    
    return config


def create_dataloaders(config: TrainingConfig):
    """
    Create training and validation data loaders.
    
    Args:
        config: Training configuration
        
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    print("Loading datasets...")
    
    # Training dataset
    train_dataset = MAESTRODataset(
        data_dir=config.data_dir,
        split='train',
        seq_length=config.seq_length,
        years=config.years,
        max_pieces=config.max_pieces,
        augmentation=config.augmentation,
    )
    
    # Validation dataset
    val_dataset = MAESTRODataset(
        data_dir=config.data_dir,
        split='validation',
        seq_length=config.seq_length,
        years=config.years,
        augmentation=False,  # No augmentation for validation
    )
    
    print(f"Training samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    
    # Create data loaders (MPS-friendly defaults)
    is_mps = (config.device == "mps")
    pin_memory = False if is_mps else config.pin_memory
    num_workers = config.num_workers if not (is_mps and config.num_workers == 0) else 4
    persistent_workers = (num_workers > 0)
    prefetch_kwargs = {"prefetch_factor": 2} if num_workers > 0 else {}
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=True,
        **prefetch_kwargs,
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=False,
        **prefetch_kwargs,
    )
    
    return train_dataloader, val_dataloader


def create_model(config: TrainingConfig) -> MusicTransformer:
    """
    Create Music Transformer model.
    
    Args:
        config: Training configuration
        
    Returns:
        MusicTransformer model
    """
    print("Creating model...")
    
    model = MusicTransformer(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        max_rel_dist=config.max_rel_dist,
        max_seq_len=config.max_seq_len,
        dropout=config.dropout,
        pre_norm=config.pre_norm,
        tie_weights=config.tie_weights,
        causal=config.causal,
        use_positional_encoding=config.use_positional_encoding,
        compile_model=config.compile_model,
    )
    
    print(f"Model created with {model.get_num_params():,} parameters")
    
    return model


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Create configuration
    config = create_config(args)
    
    # Set random seed
    set_seed(config.seed, config.deterministic)
    
    # Print training header
    print_training_header(config)
    
    # Create data loaders
    train_dataloader, val_dataloader = create_dataloaders(config)
    
    # Create model
    model = create_model(config)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
    )
    
    # Start training
    trainer.train()
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()