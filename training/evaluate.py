"""
Evaluation script for trained Music Transformer models.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pt --split test
    python evaluate.py --checkpoint checkpoints/best_model.pt --generate_samples 10
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

# Config/utils (try package, then local)
try:
    from training.config import TrainingConfig, get_device
    from training.utils import load_checkpoint, MetricsTracker, save_samples, format_number
except ImportError:
    from config import TrainingConfig, get_device
    from utils import load_checkpoint, MetricsTracker, save_samples, format_number

# Model (prefer local path import first)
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
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Music Transformer")
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../DataFiles/MAESTRO",
        help="Path to MAESTRO dataset",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate on",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cuda, mps, or cpu). Auto-detected if not specified.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loader workers",
    )
    
    # Generation
    parser.add_argument(
        "--generate_samples",
        type=int,
        default=0,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--primer_length",
        type=int,
        default=128,
        help="Length of primer for generation",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum length for generation",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-k sampling",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Top-p (nucleus) sampling",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for results",
    )
    
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str):
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        device: Device to load model on
        
    Returns:
        Tuple of (model, config)
    """
    print(f"Loading model from {checkpoint_path}")
    
    # Load checkpoint to CPU first (avoids MPS/CUDA compatibility issues)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config_dict = checkpoint['config']
    
    # Create config
    if isinstance(config_dict, dict):
        config = TrainingConfig.from_dict(config_dict)
    else:
        config = config_dict
    
    # Create model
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
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model loaded with {format_number(model.get_num_params())} parameters")
    print(f"Checkpoint from step {checkpoint['step']}, epoch {checkpoint['epoch']}")
    
    return model, config


def create_dataloader(config: TrainingConfig, args) -> DataLoader:
    """
    Create data loader for evaluation.
    
    Args:
        config: Model configuration
        args: Command line arguments
        
    Returns:
        Data loader
    """
    print(f"Loading {args.split} dataset...")
    
    dataset = MAESTRODataset(
        data_dir=args.data_dir,
        split=args.split,
        seq_length=config.seq_length,
        augmentation=False,  # No augmentation for evaluation
    )
    
    print(f"Dataset size: {len(dataset):,} sequences")
    
    # Use num_workers=0 for evaluation to avoid multiprocessing issues
    # Evaluation is not I/O bound so single-process is fine
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # Single process for compatibility
        pin_memory=True,
    )
    
    return dataloader


@torch.no_grad()
def evaluate(model: nn.Module, dataloader: DataLoader, device: str, pad_token_id: int) -> dict:
    """Evaluate model on dataset."""
    print("Evaluating model...")
    model.eval()

    metrics_tracker = MetricsTracker()

    for batch in tqdm(dataloader, desc="Evaluation", dynamic_ncols=True):
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass
        logits = model(input_ids)

        # Compute loss
        loss = nn.functional.cross_entropy(
            logits.transpose(1, 2),
            labels,
            ignore_index=pad_token_id,
        )

        # Compute metrics
        perplexity = torch.exp(loss)
        predictions = torch.argmax(logits, dim=-1)
        if pad_token_id is not None:
            mask = (labels != pad_token_id)
            correct = ((predictions == labels) & mask).float().sum()
            denom = mask.float().sum().clamp_min(1.0)
            accuracy = (correct / denom).item()
        else:
            accuracy = (predictions == labels).float().mean().item()

        metrics_tracker.update({
            'loss': loss.item(),
            'perplexity': perplexity.item(),
            'accuracy': accuracy,
        })

    return metrics_tracker.get_averages()


@torch.no_grad()
def generate_samples(
    model: nn.Module,
    dataloader: DataLoader,
    num_samples: int,
    args,
) -> torch.Tensor:
    """
    Generate samples from model.
    
    Args:
        model: Model to generate from
        dataloader: Data loader for primers
        num_samples: Number of samples to generate
        args: Command line arguments
        
    Returns:
        Generated samples tensor
    """
    print(f"\nGenerating {num_samples} samples...")
    model.eval()
    
    # Get primers from dataset
    batch = next(iter(dataloader))
    primers = batch['input_ids'][:num_samples, :args.primer_length]
    primers = primers.to(args.device)
    
    print(f"Primer shape: {primers.shape}")
    print(f"Generating up to length {args.max_length}...")
    
    # Generate
    samples = model.generate(
        primer=primers,
        max_length=args.max_length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    
    print(f"Generated samples shape: {samples.shape}")
    
    return samples


def save_results(metrics: dict, output_dir: str):
    """
    Save evaluation results.
    
    Args:
        metrics: Evaluation metrics
        output_dir: Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics as JSON
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nResults saved to {results_path}")


def print_results(metrics: dict):
    """Print evaluation results."""
    print("\n" + "=" * 80)
    print("Evaluation Results")
    print("=" * 80)
    
    for key, value in metrics.items():
        if key == 'perplexity':
            print(f"{key.capitalize():20s}: {value:8.2f}")
        else:
            print(f"{key.capitalize():20s}: {value:8.4f}")
    
    print("=" * 80 + "\n")


def main():
    """Main evaluation function."""
    args = parse_args()

    # Auto-detect device if not specified
    if args.device is None:
        args.device = get_device()
        print(f"Auto-detected device: {args.device}")

    # Load model
    model, config = load_model(args.checkpoint, args.device)

    # Create data loader
    dataloader = create_dataloader(config, args)

    # Evaluate
    metrics = evaluate(model, dataloader, args.device, config.pad_token_id)

    # Print results
    print_results(metrics)

    # Save results
    save_results(metrics, args.output_dir)

    # Generate samples if requested
    if args.generate_samples > 0:
        samples = generate_samples(
            model=model,
            dataloader=dataloader,
            num_samples=args.generate_samples,
            args=args,
        )

        # Save samples
        save_samples(
            samples=samples,
            step=0,
            output_dir=args.output_dir,
        )

        print(f"Samples saved to {args.output_dir}/samples")

    print("Evaluation completed successfully!")


if __name__ == "__main__":
    main()
