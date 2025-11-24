"""
Training configuration for Music Transformer.

Simple usage:
    From tiny (for testing): config = get_tiny_config()
    To medium (smaller than Google but usable): config = get_medium_config()
    To full (exact Google size): config = get_full_config()
"""

# Import used libraries
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path
import torch

_PAD_TOKEN = 388


def get_device() -> str:
    """ Automatically detect the best available device. """
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps" # Apple Silicon
    else:
        return "cpu"


@dataclass
class TrainingConfig:
    """ Configuration for Music Transformer training. """

    # Model configuration
    vocab_size: int = 391 # MIDI-like encoding vocab size (includes special tokens PAD/SOS/EOS)
    d_model: int = 512
    num_layers: int = 6
    num_heads: int = 8
    d_ff: int = 2048
    max_rel_dist: int = 1024
    max_seq_len: int = 5000
    dropout: float = 0.1
    pre_norm: bool = True
    tie_weights: bool = True
    causal: bool = True

    # Data configuration
    data_dir: str = "../DataFiles/MAESTRO"
    seq_length: int = 2048 # Sequence length for training (paper uses 2048)
    years: Optional[List[str]] = None # e.g., ['2018'] for single year
    max_pieces: Optional[int] = None # Limit number of pieces (for testing)

    # Data augmentation (from paper)
    augmentation: bool = True
    pitch_augment_range: List[int] = field(default_factory=lambda: [-3, -2, -1, 0, 1, 2, 3])
    time_stretch_range: List[float] = field(default_factory=lambda: [0.95, 0.975, 1.0, 1.025, 1.05])

    pad_token_id: int = _PAD_TOKEN # Ensure masking aligns with dataset padding

    # Training configuration
    batch_size: int = 2 # per GPU batch size
    gradient_accumulation_steps: int = 8 # Effective batch size = batch_size * accum_steps
    num_epochs: int = 100

    # Learning rate (Transformer schedule from paper)
    learning_rate: float = 0.1 # Peak learning rate for Transformer schedule
    warmup_steps: int = 4000 # Warmup steps for LR schedule
    lr_schedule: str = "transformer" # "transformer" or "constant"

    # Optimization
    optimizer: str = "adam"
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_epsilon: float = 1e-9
    max_grad_norm: float = 1.0 # Gradient clipping

    # Regularization
    label_smoothing: float = 0.0

    # Checkpointing & Logging
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"

    save_every: int = 1000 # Save checkpoint every N steps
    eval_every: int = 500 # Evaluate every N steps
    log_every: int = 100 # Log metrics every N steps
    generate_samples_every: int = 1000 # Generate samples every N steps

    # Early stopping
    early_stopping: bool = True
    patience: int = 10 # Stop if no improvement for N evaluations
    min_delta: float = 0.001 # Minimum change to qualify as improvement

    # Resume training
    resume_from_checkpoint: Optional[str] = None

    # Evaluation & Generation
    eval_batch_size: int = 4
    num_sample_generations: int = 3
    generation_primer_length: int = 128
    generation_max_length: int = 512
    generation_temperature: float = 1.0
    generation_top_k: Optional[int] = 40
    generation_top_p: Optional[float] = 0.9

    # Hardware & Performance
    device: str = field(default_factory=get_device) # Auto-detect device
    num_workers: int = 0 # Can be changed???
    pin_memory: bool = True
    mixed_precision: bool = False
    compile_model: bool = False

    # Distributed training
    distributed: bool = False
    local_rank: int = -1

    # Logging & Monitoring
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: Optional[str] = "music-transformer"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None

    # Reproducibility
    seed: int = 37
    deterministic: bool = False

    # Experiment metadata
    experiment_name: str = "music_transformer"
    notes: str = ""

    def __post_init__(self):
        """ Create directories and validate configuration. """
        # Add experiment name to paths to keep different configs separate
        base_output = Path(self.output_dir)
        base_checkpoint = Path(self.checkpoint_dir)
        base_log = Path(self.log_dir)

        # Create experiment-specific subdirectories
        self.output_dir = str(base_output / self.experiment_name)
        self.checkpoint_dir = str(base_checkpoint / self.experiment_name)
        self.log_dir = str(base_log / self.experiment_name)

        # Create all directories
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)

        # Disable mixed precision when not running on CUDA for stability
        if self.device != "cuda":
            self.mixed_precision = False

        assert self.d_model % self.num_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"

        # Auto-configure based on device
        if self.device == "cuda":
            # Optimal settings for NVIDIA GPUs
            if not self.mixed_precision:
                print("Consider enabling mixed_precision=True on CUDA for faster training")
            if self.num_workers == 0:
                print("Consider increasing num_workers (2-4) for faster data loading")
        elif self.device == "mps":
            # Apple Silicon - conservative settings
            self.mixed_precision = False
            if self.num_workers > 0:
                print("Setting num_workers=0 on MPS (multiprocessing can be unstable)")

        else: # CPU
            self.mixed_precision = False
            print("Training on CPU - consider using get_tiny_config() for faster iterations")

        # Validate configuration
        assert self.d_model % self.num_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
        assert self.d_ff == 4 * self.d_model or self.experiment_name == "tiny_test", \
            f"d_ff should be 4x d_model (expected {4*self.d_model}, got {self.d_ff})"
        assert self.max_rel_dist <= self.seq_length, \
            f"max_rel_dist ({self.max_rel_dist}) should be <= seq_length ({self.seq_length})"


    @property
    def effective_batch_size(self) -> int:
        """ Calculate effective batch size including gradient accumulation. """
        return self.batch_size * self.gradient_accumulation_steps

    
    def to_dict(self):
        """ Convert config to dictionary. """
        return {k: v for k, v in self.__dict__.items()}


    @classmethod
    def from_dict(cls, config_dict):
        """
        Create config from dictionary.

        Notes
        -----
        This is intentionally **backwards compatible** with older checkpoints.
        If a checkpoint was saved with fields that no longer exist in the
        current `TrainingConfig` (e.g. `use_positional_encoding`), those keys
        are silently dropped before constructing the dataclass.
        """
        # Keep only keys that correspond to current dataclass fields
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered)


# ============================================================================
# PREDEFINED CONFIGURATIONS
# ============================================================================

def get_tiny_config() -> TrainingConfig:
    """
    TINY configuration - for quick testing and debugging.
    
    Use this when you want to:
    - Test your code works
    - Debug issues quickly
    - Run on limited hardware (CPU or small GPU)
    """
    return TrainingConfig(
        # Model - very small
        d_model=128,
        num_layers=2,
        num_heads=4,
        d_ff=512,
        max_rel_dist=256,
        seq_length=256,
        dropout=0.1,
        
        # Data - single year, limited pieces
        years=['2018'],  # Only 2018 data
        max_pieces=5,    # Only 5 pieces
        augmentation=False,  # No augmentation for speed
        
        # Training - quick iterations
        batch_size=4,
        gradient_accumulation_steps=1,  # Effective batch size: 4
        num_epochs=5,
        
        # Learning rate
        learning_rate=0.001,
        warmup_steps=100,
        lr_schedule="constant",
        
        # Checkpointing
        save_every=100,
        eval_every=50,
        log_every=10,
        generate_samples_every=200,
        
        # Early stopping - aggressive
        early_stopping=True,
        patience=5,
        
        # Hardware
        mixed_precision=False,  # Disable for stability
        num_workers=0,
        
        # Experiment
        experiment_name="tiny_test",
        notes="Tiny model for testing - 2 layers, 128d, 2018 data only",
    )


def get_medium_config() -> TrainingConfig:
    """
    MEDIUM configuration - practical for single GPU training.
    
    Use this when you want to:
    - Train a capable model on consumer hardware (8-12GB GPU)
    - Get good results in reasonable time (~8-12 hours)
    - Experiment with the architecture
    
    Differences from paper:
    - Smaller model: 256d vs 512d, 4 layers vs 6
    - Shorter sequences: 1024 vs 2048 (fits in memory better)
    - Subset of data: 4 years instead of all
    """
    return TrainingConfig(
        # ========== Model Architecture ==========
        # Scaled down from paper but proportions maintained
        d_model=256,                    # Paper: 512 (we use half)
        num_layers=4,                   # Paper: 6 (we use 4)
        num_heads=8,                    # Paper: 8 (kept same)
        d_ff=1024,                      # Paper: 2048 (4× d_model, correct ratio)
        max_rel_dist=512,               # Paper: 1024 (half of seq_length)
        max_seq_len=5000,               # Maximum possible length
        seq_length=1024,                # Training chunk size (paper: 2048)
        
        # Architecture choices (from paper)
        dropout=0.1,                    # Paper: 0.1
        pre_norm=True,                  # Paper: Pre-LN (better than Post-LN)
        tie_weights=True,               # Paper: Yes (saves parameters)
        causal=True,                    # Autoregressive
        
        # ========== Data Configuration ==========
        data_dir="../DataFiles/MAESTRO",
        years=['2015', '2016', '2017', '2018'],  # Recent 4 years (good variety)
        max_pieces=None,                         # Use all pieces from these years
        
        # Data augmentation (from paper)
        augmentation=True,
        pitch_augment_range=[-3, -2, -1, 0, 1, 2, 3],  # Paper: +-3 semitones
        time_stretch_range=[0.95, 0.975, 1.0, 1.025, 1.05],  # Paper: +-5%
        
        # ========== Training Configuration ==========
        # Memory-optimized batch sizing
        batch_size=4,                   # Per-GPU batch size (fits 8GB GPU)
        gradient_accumulation_steps=4,  # Effective batch: 4x4 = 16
        num_epochs=30,                  # Fewer epochs for medium model
        
        # ========== Optimization ==========
        # Modern best practices + paper settings
        optimizer="adamw",              # Changed: AdamW > Adam
        learning_rate=1.0,              # Paper: 1.0 for Transformer schedule
        warmup_steps=2000,              # Paper: 4000 (we use half for shorter training)
        lr_schedule="transformer",      # Paper: Transformer schedule
        
        # Adam parameters (from paper)
        adam_beta1=0.9,                 # Paper: 0.9
        adam_beta2=0.98,                # Paper: 0.98 (not 0.999!)
        adam_epsilon=1e-9,              # Paper: 1e-9
        weight_decay=0.01,              # Modern: 0.01 (works well with AdamW)
        
        # Gradient clipping (essential for stability)
        max_grad_norm=1.0,              # Paper: 1.0
        
        # ========== Regularization ==========
        label_smoothing=0.0,            # Can try 0.1 if overfitting
        
        # ========== Checkpointing & Logging ==========
        save_every=1000,                # Save every 1k steps
        eval_every=500,                 # Evaluate every 500 steps
        log_every=100,                  # Log every 100 steps
        generate_samples_every=1000,    # Generate samples every 1k steps
        
        # Early stopping (practical for medium model)
        early_stopping=True,
        patience=10,                    # 10 evals = 5k steps without improvement
        min_delta=0.001,
        
        # ========== Hardware & Performance ==========
        # Optimized for modern GPUs
        mixed_precision=False,          
        compile_model=False,            # PyTorch 2.0+ only, can enable if available
        num_workers=0,                  # Changed: 2-4 workers for faster loading
        pin_memory=True,
        
        # ========== Evaluation & Generation ==========
        eval_batch_size=8,              # Can eval with larger batch
        num_sample_generations=3,
        generation_primer_length=128,
        generation_max_length=512,
        generation_temperature=1.0,
        generation_top_k=40,            # Paper: top-k sampling
        generation_top_p=0.9,           # Nucleus sampling
        
        # ========== Logging ==========
        use_tensorboard=True,
        use_wandb=False,                # Enable if you use W&B
        
        # ========== Experiment ==========
        experiment_name="medium_music_transformer",
        notes="Medium model - 4L/256d/8H, AdamW, 2015-2018 data, optimized for single GPU",
    )


def get_full_config() -> TrainingConfig:
    """
    FULL configuration - exact Google Music Transformer architecture.
    
    This matches the paper "Music Transformer: Generating Music with 
    Long-Term Structure" (Huang et al., 2018) with modern optimizations.
    
    Use this when you want to:
    - Replicate the paper's results
    - Train the best possible model
    - Have access to good hardware (16GB+ GPU)
    
    Paper configuration (EXACT):
    - d_model: 512 
    - num_layers: 6 
    - num_heads: 8 
    - d_ff: 2048  (4x d_model)
    - max_rel_dist: 1024  (half of seq_length)
    - seq_length: 2048 
    - dropout: 0.1 
    - Pre-LN: True 
    - Relative attention only 
    
    Modern improvements (not in paper):
    - AdamW instead of Adam (better weight decay handling)
    - Mixed precision training (faster, same accuracy)
    - Better checkpointing strategy
    """
    return TrainingConfig(
        # ========== Model Architecture ==========
        vocab_size=391,                 # MIDI encoding + special tokens
        d_model=512,                    # Paper: 512
        num_layers=6,                   # Paper: 6 
        num_heads=8,                    # Paper: 8
        d_ff=2048,                      # Paper: 2048 (4x d_model)
        max_rel_dist=1024,              # Paper: 1024 (half of training length)
        max_seq_len=5000,               # Maximum sequence length
        seq_length=2048,                # Paper: 2048
        
        # Architecture choices
        dropout=0.1,                    # Paper: 0.1
        pre_norm=True,                  # Paper: Pre-LN
        tie_weights=True,               # Paper: Yes
        causal=True,                    # Paper: Autoregressive
        
        # ========== Data Configuration ==========
        data_dir="../DataFiles/MAESTRO",
        years=None,                     # All years (full dataset)
        max_pieces=None,                # All pieces
        
        # Data augmentation (EXACT PAPER)
        augmentation=True,              # Paper: Yes
        pitch_augment_range=[-3, -2, -1, 0, 1, 2, 3],  # Paper: +-3 semitones
        time_stretch_range=[0.95, 0.975, 1.0, 1.025, 1.05],  # Paper: +-5%
        
        # ========== Training Configuration ==========
        # Batch sizing for 16GB+ GPU
        batch_size=2,                   # Paper doesn't specify exactly
        gradient_accumulation_steps=8,  # Effective batch: 2x8 = 16
        num_epochs=100,                 # Train until convergence
        
        # ========== Optimization (PAPER + MODERN) ==========
        optimizer="adamw",              # Changed: AdamW > Adam
        learning_rate=1.0,              # Paper: 1.0 (base for Transformer schedule)
        warmup_steps=4000,              # Paper: 4000
        lr_schedule="transformer",      # Paper: Transformer schedule
        
        # Adam parameters (EXACT PAPER)
        adam_beta1=0.9,                 # Paper: 0.9
        adam_beta2=0.98,                # Paper: 0.98 (not 0.999!)
        adam_epsilon=1e-9,              # Paper: 1e-9
        weight_decay=0.01,              # Modern: 0.01 for AdamW
        
        # Gradient clipping (PAPER)
        max_grad_norm=1.0,              # Paper: 1.0
        
        # ========== Regularization ==========
        label_smoothing=0.0,            # Paper doesn't mention, so 0
        
        # ========== Checkpointing & Logging ==========
        save_every=1000,                # Save every 1k steps
        eval_every=500,                 # Evaluate every 500 steps
        log_every=100,                  # Log frequently
        generate_samples_every=2000,    # Generate samples every 2k steps
        
        # Early stopping (practical)
        early_stopping=True,
        patience=10,                    # 10 evals without improvement
        min_delta=0.001,
        
        # ========== Hardware & Performance ==========
        # Optimized for modern hardware
        mixed_precision=False,          
        compile_model=False,            # Can enable with PyTorch 2.0+
        num_workers=0,                  # Changed: Faster data loading
        pin_memory=True,
        
        # ========== Evaluation & Generation ==========
        eval_batch_size=4,
        num_sample_generations=5,
        generation_primer_length=128,
        generation_max_length=1024,     # Generate longer sequences
        generation_temperature=1.0,
        generation_top_k=40,
        generation_top_p=0.9,
        
        # ========== Logging ==========
        use_tensorboard=True,
        use_wandb=False,                # Enable if using Weights & Biases
        
        # ========== Experiment ==========
        experiment_name="full_music_transformer_paper",
        notes="Full Google Music Transformer (Huang et al. 2018) - 6L/512d/8H, "
              "AdamW optimizer, full MAESTRO dataset, paper-exact architecture",
    )


# Backward compatibility
def get_base_config() -> TrainingConfig:
    """Alias for get_full_config() - kept for backward compatibility."""
    return get_full_config()


def get_small_config() -> TrainingConfig:
    """Alias for get_tiny_config() - kept for backward compatibility."""
    return get_tiny_config()