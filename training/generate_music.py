"""
Generate music using a trained Music Transformer model.

This script can:
1. Generate music from scratch
2. Continue/extend an existing MIDI file
3. Save output as MIDI files you can play

Usage:
    # Generate from scratch
    python generate_music.py --checkpoint checkpoints/medium_model/best_model.pt --output my_song.mid
    
    # Continue an existing MIDI
    python generate_music.py --checkpoint checkpoints/medium_model/best_model.pt --primer song.mid --output continued.mid
    
    # Generate multiple variations
    python generate_music.py --checkpoint checkpoints/medium_model/best_model.pt --num_samples 5 --temperature 1.2
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import json
import random

# Config (try package, then local)
try:
    from training.config import TrainingConfig, get_device
except ImportError:
    from config import TrainingConfig, get_device

# Model (prefer local path import first)
try:
    sys.path.append(str(Path(__file__).parent.parent / "model"))
    from transformer import MusicTransformer
except ImportError:
    from model.transformer import MusicTransformer

# Data encoding (prefer local path import first; avoid 'data' package name collision)
try:
    sys.path.append(str(Path(__file__).parent.parent / "data"))
    from encoding import MIDIEncoder
except ImportError:
    from data.encoding import MIDIEncoder


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate music with Music Transformer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate from scratch
    python generate_music.py --checkpoint checkpoints/medium_model/best_model.pt
    
    # Continue a random MAESTRO piece (RECOMMENDED!)
    python generate_music.py --checkpoint checkpoints/medium_model/best_model.pt --primer maestro
    
    # Continue a specific MIDI file
    python generate_music.py --checkpoint checkpoints/medium_model/best_model.pt --primer input.mid --output continued.mid
    
    # Generate 5 variations from random MAESTRO samples
    python generate_music.py --checkpoint checkpoints/full_music_transformer_paper/best_model.pt --primer maestro --num_samples 5
    
    # Generate longer continuation with higher creativity
    python generate_music.py --checkpoint checkpoints/medium_model/best_model.pt --primer maestro --max_length 2048 --temperature 1.2
        """,
    )
    
    # Required
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (e.g., checkpoints/medium_model/best_model.pt)",
    )
    
    # Optional generation parameters
    parser.add_argument(
        "--primer",
        type=str,
        default=None,
        help="MIDI file to use as primer. Use 'maestro' for random MAESTRO sample. If not provided, generates from scratch.",
    )
    parser.add_argument(
        "--primer_length",
        type=int,
        default=512,
        help="Number of tokens to use from primer (default: 512)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../DataFiles/MAESTRO",
        help="Path to MAESTRO dataset (for random primer)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=1024,
        help="Maximum length of generated sequence in tokens (default: 1024)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature. Higher = more random, lower = more predictable (default: 1.0)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=40,
        help="Top-k sampling parameter (default: 40)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p (nucleus) sampling parameter (default: 0.9)",
    )
    
    # Output options
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output MIDI filename (default: generated_music_{timestamp}.mid)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="generated_music",
        help="Output directory for generated files (default: generated_music/)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of samples to generate (default: 1)",
    )
    
    # Device
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cuda, mps, or cpu). Auto-detected if not specified.",
    )
    
    return parser.parse_args()


def load_model(checkpoint_path: str, device: str):
    """Load model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")
    
    # Load checkpoint to CPU first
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
    
    # Load weights and move to device
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded ({model.get_num_params():,} parameters)")
    print(f"✓ Checkpoint from step {checkpoint['step']}, epoch {checkpoint['epoch']}")
    
    return model, config


def get_random_maestro_file(data_dir: str, split: str = 'test') -> str:
    """Get a random MIDI file from MAESTRO dataset."""
    data_dir = Path(data_dir)
    metadata_path = data_dir / "maestro-v3.0.0.json"
    
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"MAESTRO metadata not found at {metadata_path}. "
            "Make sure --data_dir points to your MAESTRO dataset."
        )
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Get files for the split
    files = []
    for idx_str in metadata['split'].keys():
        if metadata['split'][idx_str] == split:
            midi_file = metadata['midi_filename'][idx_str]
            title = metadata['canonical_title'][idx_str]
            files.append({
                'path': str(data_dir / midi_file),
                'title': title,
                'year': metadata['year'][idx_str],
            })
    
    if not files:
        raise ValueError(f"No files found in {split} split")
    
    # Pick random file
    selected = random.choice(files)
    return selected


def create_primer(
    primer_arg: str,
    encoder: MIDIEncoder,
    primer_length: int,
    device: str,
    data_dir: str = None,
):
    """Create primer from MIDI file, MAESTRO sample, or generate random primer.
    
    Returns:
        (primer_tensor, description, actual_primer_length)
    """
    if primer_arg and primer_arg.lower() == 'maestro':
        # Use random MAESTRO sample
        print("\nSelecting random MAESTRO sample as primer...")
        maestro_file = get_random_maestro_file(data_dir, split='test')
        
        print(f"✓ Selected: {maestro_file['title']} ({maestro_file['year']})")
        print(f"  File: {Path(maestro_file['path']).name}")
        
        tokens = encoder.encode_midi_file(maestro_file['path'])
        
        # Use FIRST primer_length tokens (not last, to continue from beginning)
        if len(tokens) > primer_length:
            tokens = tokens[:primer_length]
        
        actual_length = len(tokens)
        print(f"✓ Using first {actual_length} tokens as primer")
        description = f"MAESTRO: {maestro_file['title']}"
        
    elif primer_arg:
        # Use user-provided MIDI file
        print(f"\nLoading primer from {primer_arg}...")
        tokens = encoder.encode_midi_file(primer_arg)
        
        # Use first primer_length tokens
        if len(tokens) > primer_length:
            tokens = tokens[:primer_length]
        
        actual_length = len(tokens)
        print(f"✓ Primer loaded: {actual_length} tokens")
        description = f"Custom: {Path(primer_arg).name}"
        
    else:
        # Generate from scratch
        print("\nGenerating from scratch (random primer)...")
        # Create a simple starting primer: velocity + a few notes
        tokens = [
            356,  # Set velocity (token 356 = velocity bin 0)
            0,    # Note on C (middle C)
            256,  # Time shift (10ms)
            128,  # Note off C
        ]
        actual_length = len(tokens)
        print(f"✓ Using minimal primer: {actual_length} tokens")
        description = "From scratch"
    
    # Convert to tensor
    primer = torch.tensor([tokens], dtype=torch.long, device=device)
    return primer, description, actual_length


@torch.no_grad()
def generate_music(
    model: MusicTransformer,
    primer: torch.Tensor,
    max_length: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
) -> torch.Tensor:
    """Generate music tokens using the model."""
    print(f"\nGenerating music...")
    print(f"  Primer length: {primer.shape[1]} tokens")
    print(f"  Target length: {max_length} tokens")
    print(f"  Temperature: {temperature}")
    print(f"  Top-k: {top_k}, Top-p: {top_p}")
    
    # Generate
    generated = model.generate(
        primer=primer,
        max_length=max_length,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    
    print(f"✓ Generated {generated.shape[1]} tokens")
    return generated


def save_as_midi(
    tokens: torch.Tensor,
    encoder: MIDIEncoder,
    output_path: str,
    sample_idx: int = 0,
    primer_length: int = 0,
):
    """Convert tokens to MIDI and save.
    
    Args:
        tokens: Generated token sequence
        encoder: MIDI encoder
        output_path: Path to save MIDI
        sample_idx: Which sample in batch to save
        primer_length: Number of tokens that were from the primer (for separation info)
    """
    # Convert to list
    token_list = tokens[sample_idx].cpu().numpy().tolist()
    
    # Filter out special tokens and invalid tokens
    token_list = [t for t in token_list if 0 <= t < 388]
    
    print(f"\nConverting to MIDI...")
    print(f"  Total tokens: {len(token_list)}")
    print(f"  Primer tokens: {primer_length}")
    print(f"  Generated tokens: {len(token_list) - primer_length}")
    
    # Convert to MIDI (full version)
    midi_full = encoder.tokens_to_midi(token_list)
    
    # Save full version
    midi_full.write(output_path)
    print(f"\nv Saved full MIDI: {output_path}")
    
    # Also save primer-only version for comparison
    if primer_length > 0:
        primer_tokens = token_list[:primer_length]
        midi_primer = encoder.tokens_to_midi(primer_tokens)
        
        primer_path = output_path.replace('.mid', '_primer_only.mid')
        midi_primer.write(primer_path)
        print(f"v Saved primer-only MIDI: {primer_path}")
        
        # Calculate timing split
        if midi_primer.instruments and midi_primer.instruments[0].notes:
            primer_duration = midi_primer.instruments[0].notes[-1].end
        else:
            primer_duration = 0
        
        if midi_full.instruments and midi_full.instruments[0].notes:
            full_duration = midi_full.instruments[0].notes[-1].end
            generated_duration = full_duration - primer_duration
        else:
            full_duration = 0
            generated_duration = 0
        
        print(f"\nv Timing breakdown:")
        print(f"  Primer (original): 0.0 - {primer_duration:.1f}s")
        print(f"  Generated (new):   {primer_duration:.1f}s - {full_duration:.1f}s")
        print(f"  Total duration:    {full_duration:.1f}s")
    
    # Print stats for full version
    if midi_full.instruments:
        notes = midi_full.instruments[0].notes
        if notes:
            duration = notes[-1].end
            print(f"\nv Full piece stats:")
            print(f"  Notes: {len(notes)}")
            pitch_range = (min(n.pitch for n in notes), max(n.pitch for n in notes))
            print(f"  Pitch range: {pitch_range[0]} to {pitch_range[1]} (MIDI)")
    
    return midi_full


def main():
    """Main generation function."""
    args = parse_args()
    
    # Auto-detect device
    if args.device is None:
        args.device = get_device()
        print(f"Auto-detected device: {args.device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model, config = load_model(args.checkpoint, args.device)
    
    # Create encoder
    encoder = MIDIEncoder()
    
    # Generate multiple samples
    for i in range(args.num_samples):
        print("\n" + "=" * 80)
        print(f"Generating sample {i + 1}/{args.num_samples}")
        print("=" * 80)
        
        # Create primer
        primer, primer_description, actual_primer_length = create_primer(
            args.primer,
            encoder,
            args.primer_length,
            args.device,
            args.data_dir,
        )
        print(f"  Primer source: {primer_description}")
        
        # Generate music
        generated = generate_music(
            model,
            primer,
            args.max_length,
            args.temperature,
            args.top_k,
            args.top_p,
            args.device,
        )
        
        # Determine output filename
        if args.output and args.num_samples == 1:
            output_path = output_dir / args.output
        else:
            # Auto-generate filename
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = output_dir / f"generated_music_{timestamp}_sample{i+1}.mid"
        
        # Save as MIDI (with primer separation info)
        save_as_midi(generated, encoder, str(output_path), primer_length=actual_primer_length)
    
    print("\n" + "=" * 80)
    print("v Generation complete!")
    print("=" * 80)
    print(f"\nGenerated files saved to: {output_dir}/")
    print(f"\nYou can play them with any MIDI player or import into your DAW!")


if __name__ == "__main__":
    main()

