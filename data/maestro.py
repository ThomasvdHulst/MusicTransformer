"""
MAESTRO dataset loader for Music Transformer.
"""

# Import used libraries
import os
import json
import random
from pathlib import Path
from typing import List, Dict, Optional
import torch
from torch.utils.data import Dataset

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

try:
    from data.encoding import MIDIEncoder, PAD_TOKEN, NOTE_ON_OFFSET, NOTE_OFF_OFFSET
    from data.preprocessing import MIDIPreprocessor
    from data.augmentation import MIDIAugmenter
except ImportError:
    from encoding import MIDIEncoder, PAD_TOKEN, NOTE_ON_OFFSET, NOTE_OFF_OFFSET
    from preprocessing import MIDIPreprocessor
    from augmentation import MIDIAugmenter


class MAESTRODataset(Dataset):
    """
    MAESTRO dataset for Music Transformer training.
    
    MAESTRO (MIDI and Audio Edited for Synchronous TRacks and Organization) is a dataset
    of ~200 hours of virtuosic piano performances with MIDI and audio.
    
    Download: https://magenta.tensorflow.org/datasets/maestro
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        seq_length: int = 2048,
        years: Optional[List[str]] = None,
        max_pieces: Optional[int] = None,
        augmentation: bool = True,
        encoder_config: Optional[Dict] = None,
        augment_config: Optional[Dict] = None,
        sustain_pedal_extend: bool = True,
        random_crop: Optional[bool] = None,
        preencode_train: bool = True,
        token_pitch_shift_range: Optional[List[int]] = None,
    ):
        """
        Initialize MAESTRO dataset.
        
        Args:
            data_dir: Path to MAESTRO dataset directory
            split: 'train', 'validation', or 'test'
            seq_length: Sequence length for training (model will receive this many tokens)
            years: Optional list of years to include (e.g., ['2018'])
            max_pieces: Optional maximum number of pieces to load
            augmentation: Whether to use data augmentation (train only)
            encoder_config: Configuration for MIDIEncoder
            augment_config: Configuration for MIDIAugmenter
            sustain_pedal_extend: Whether to extend notes based on sustain pedal
            random_crop: Whether to use random crops (True) or sequential chunks (False)
        """

        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_length = seq_length
        self.years = years
        self.max_pieces = max_pieces
        self.augmentation = augmentation and (split == 'train')
        self.preencode_train = preencode_train if split == 'train' else True
        # Token-level pitch shift for pre-encoded fast path (cheap augmentation)
        self.token_pitch_shift_range = token_pitch_shift_range or ([-3, -2, -1, 0, 1, 2, 3] if self.augmentation else [])
        
        # Random crop only for training; validation uses fixed sequences for consistent metrics
        if random_crop is None:
            self.random_crop = (split == 'train')
        else:
            self.random_crop = random_crop
        
        # Initialize encoder and preprocessor
        encoder_config = encoder_config or {}
        self.encoder = MIDIEncoder(**encoder_config)
        self.preprocessor = MIDIPreprocessor(sustain_pedal_extend=sustain_pedal_extend)
        
        # Initialize augmenter if needed
        if self.augmentation:
            augment_config = augment_config or {}
            # Use correct parameter names
            self.augmenter = MIDIAugmenter(
                transpose_semitones=augment_config.get('transpose_semitones', [-3, -2, -1, 0, 1, 2, 3]),
                time_stretch_factors=augment_config.get('time_stretch_factors', [0.95, 0.975, 1.0, 1.025, 1.05])
            )
        else:
            self.augmenter = None
        
        # Load dataset metadata
        self.pieces = self._load_metadata()
        
        # Strategy:
        # - Validation/test: always pre-encode
        # - Train:
        #     - If preencode_train=True (default): pre-encode and apply optional token-level pitch shift per sample
        #     - Else: on-the-fly MIDI augmentation (transpose + time-stretch) and encoding
        if self.split == 'train' and self.augmentation and not self.preencode_train:
            print(f"Loaded {len(self.pieces)} pieces for {split} split (on-the-fly MIDI augmentation)")
            self.encoded_pieces = None  # Will encode on-the-fly
            self.sequence_indices = self._create_sequence_indices_from_pieces()
        else:
            print(f"Pre-encoding {len(self.pieces)} pieces for {split} split (fast path)...")
            self.encoded_pieces = []
            self.sequence_indices = []
            self._encode_all_pieces()
            print(f"Loaded {len(self.pieces)} pieces, {len(self.sequence_indices)} sequences")


    def _load_metadata(self) -> List[Dict]:
        """Load metadata from MAESTRO JSON file (handles multiple formats)."""
        metadata_path = Path(self.data_dir) / "maestro-v3.0.0.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")

        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        # ─────────────────────────────────────────────
        # CASE 1: Modern structure (list of dicts)
        # ─────────────────────────────────────────────
        if isinstance(metadata, dict) and "maestro-v3.0.0" in metadata:
            entries = metadata["maestro-v3.0.0"]

            pieces = [
                {
                    "canonical_title": m["canonical_title"],
                    "midi_filename": str(Path(self.data_dir) / m["midi_filename"]),
                    "year": int(m["year"]),
                    "duration": float(m["duration"]),
                }
                for m in entries
                if m["split"] == self.split
            ]

        # ─────────────────────────────────────────────
        # CASE 2: Column-style structure
        # ─────────────────────────────────────────────
        elif isinstance(metadata, dict) and "split" in metadata and isinstance(metadata["split"], dict):
            pieces = []
            split_dict = metadata["split"]

            # All indices
            indices = list(split_dict.keys())

            for i in indices:
                if split_dict[i] != self.split:
                    continue

                pieces.append({
                    "canonical_title": metadata["canonical_title"].get(i, f"Piece_{i}"),
                    "midi_filename": str(Path(self.data_dir) / metadata["midi_filename"].get(i, "")),
                    "year": int(metadata["year"].get(i, 0)),
                    "duration": float(metadata["duration"].get(i, 0.0)),
                })

        else:
            raise ValueError("Unrecognized MAESTRO metadata format")

        # Filter by year if needed
        if self.years and self.split == "train":
            pieces = [p for p in pieces if str(p["year"]) in self.years]
            print(f"Filtered to years {self.years}: {len(pieces)} pieces")

        # Limit number of pieces if specified
        if self.max_pieces and self.split == "train":
            pieces = pieces[: self.max_pieces]
            print(f"Limited to {self.max_pieces} pieces for {self.split} split")

        return pieces


    def _create_sequence_indices_from_pieces(self) -> List[int]:
        """
        Create sequence indices when using on-the-fly encoding.
        Just estimates number of sequences per piece.
        """
        sequence_indices = []
        for piece_idx, piece in enumerate(self.pieces):
            # Estimate: ~2 tokens per 10ms, 1 minute = 60s = 6000 tokens
            # This is rough but avoids encoding everything upfront
            estimated_tokens = int(piece['duration'] * 100)  # ~100 tokens/second
            num_sequences = max(1, estimated_tokens // self.seq_length)
            
            for _ in range(num_sequences):
                sequence_indices.append(piece_idx)
        
        return sequence_indices
    

    def _encode_all_pieces(self):
        """Encode all MIDI files and create sequence indices (for validation/test)."""
        for i, piece in enumerate(self.pieces):
            try:
                # Load and preprocess MIDI
                import pretty_midi
                midi = pretty_midi.PrettyMIDI(piece['midi_filename'])
                midi = self.preprocessor.preprocess(midi)
                
                # Encode to tokens
                tokens = self.encoder._events_to_tokens(
                    self.encoder._extract_events(midi)
                )
                
                # Skip if too short (need seq_length + 1 for autoregressive training)
                if len(tokens) <= self.seq_length:
                    print(f"Skipping {piece['canonical_title']} (too short: {len(tokens)} tokens)")
                    continue
                
                # Store encoded piece
                piece_idx = len(self.encoded_pieces)
                self.encoded_pieces.append(tokens)
                
                # Create sequence indices for this piece
                if self.random_crop:
                    # For random cropping, create multiple references to this piece
                    num_crops = max(1, (len(tokens) - 1) // self.seq_length)
                    for _ in range(num_crops):
                        self.sequence_indices.append(piece_idx)
                else:
                    # For sequential chunks, create non-overlapping windows
                    # Extract seq_length + 1 tokens to create proper input/label pairs
                    for start_idx in range(0, len(tokens) - self.seq_length, self.seq_length):
                        self.sequence_indices.append((piece_idx, start_idx))
                
                if (i + 1) % 50 == 0:
                    print(f"Encoded {i + 1}/{len(self.pieces)} pieces...")
                
            except Exception as e:
                print(f"Error encoding {piece['canonical_title']}: {e}")
                import traceback
                traceback.print_exc()
                continue
    

    def _load_and_encode_piece(self, piece: Dict, apply_augmentation: bool = False) -> List[int]:
        """Load and encode a single piece on-the-fly."""
        import pretty_midi
        
        # Load MIDI
        midi = pretty_midi.PrettyMIDI(piece['midi_filename'])
        
        # Apply augmentation if enabled
        if apply_augmentation and self.augmenter is not None:
            midi = self.augmenter.random_augment(midi)  # ✓ FIXED: use random_augment
        
        # Preprocess (sustain pedal)
        midi = self.preprocessor.preprocess(midi)
        
        # Encode to tokens
        tokens = self.encoder._events_to_tokens(
            self.encoder._extract_events(midi)
        )
        
        return tokens
    

    def __len__(self) -> int:
        """Return number of sequences (not pieces)."""
        return len(self.sequence_indices)
    

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get one training sequence.
        
        Returns:
            dict: {
                'input_ids': LongTensor [seq_length],     # Input tokens for model
                'labels': LongTensor [seq_length],        # Target tokens (shifted by 1)
            }
        """
        # --- Load or retrieve piece ---
        if self.encoded_pieces is not None:
            # Pre-encoded pieces (validation/test or preencoded train)
            if self.random_crop:
                piece_idx = self.sequence_indices[idx]
                tokens = self.encoded_pieces[piece_idx]
                
                # Random crop: sample seq_length + 1 tokens
                max_start = len(tokens) - self.seq_length - 1
                if max_start < 0:
                    # Piece too short, pad it
                    tokens = tokens + [PAD_TOKEN] * (self.seq_length + 1 - len(tokens))
                    start_idx = 0
                else:
                    start_idx = random.randint(0, max_start)
            else:
                # Sequential chunks
                piece_idx, start_idx = self.sequence_indices[idx]
                tokens = self.encoded_pieces[piece_idx]
        else:
            # On-the-fly encoding (training with augmentation)
            piece_idx = self.sequence_indices[idx]
            piece = self.pieces[piece_idx]
            
            tokens = self._load_and_encode_piece(piece, apply_augmentation=self.augmentation)
            
            # Random crop
            if len(tokens) <= self.seq_length:
                # Piece too short after augmentation, skip augmentation
                tokens = self._load_and_encode_piece(piece, apply_augmentation=False)
                
                if len(tokens) <= self.seq_length:
                    # Still too short, pad
                    tokens = tokens + [PAD_TOKEN] * (self.seq_length + 1 - len(tokens))
                    start_idx = 0
                else:
                    max_start = len(tokens) - self.seq_length - 1
                    start_idx = random.randint(0, max(0, max_start))
            else:
                max_start = len(tokens) - self.seq_length - 1
                start_idx = random.randint(0, max(0, max_start))

        # --- Extract sequence of length seq_length + 1 ---
        # We need seq_length + 1 tokens to create input/label pairs of length seq_length
        sequence = tokens[start_idx : start_idx + self.seq_length + 1]
        
        # Handle edge case: sequence too short (shouldn't happen but be safe)
        if len(sequence) < self.seq_length + 1:
            # Pad with PAD tokens
            sequence = sequence + [PAD_TOKEN] * (self.seq_length + 1 - len(sequence))
        
        # Optional token-level pitch shift augmentation on pre-encoded fast path (train only)
        if self.split == 'train' and self.encoded_pieces is not None and self.token_pitch_shift_range:
            shift = random.choice(self.token_pitch_shift_range)
            if shift != 0:
                sequence = self._apply_token_pitch_shift(sequence, shift)
        
        assert len(sequence) == self.seq_length + 1, (
            f"Sequence length mismatch: expected {self.seq_length + 1}, got {len(sequence)}"
        )

        # --- Convert to tensor ---
        sequence = torch.tensor(sequence, dtype=torch.long)

        # --- Create autoregressive input/label pairs ---
        # Input: first seq_length tokens [0, 1, 2, ..., seq_length-1]
        # Label: last seq_length tokens [1, 2, 3, ..., seq_length]
        # This way model predicts position i+1 given positions [0, ..., i]
        input_ids = sequence[:-1]  # Length seq_length
        labels = sequence[1:]      # Length seq_length

        return {
            "input_ids": input_ids,
            "labels": labels,
        }


    def _apply_token_pitch_shift(self, tokens: List[int], semitone_shift: int) -> List[int]:
        """
        Apply a uniform pitch shift to NOTE_ON and NOTE_OFF tokens in a token sequence.
        Safe-guards: if any shifted pitch would go out of [0,127], return original tokens.
        """
        # Scan to find min/max pitches in this sequence for feasibility check
        min_pitch = 127
        max_pitch = 0
        has_notes = False
        for t in tokens:
            if NOTE_ON_OFFSET <= t < NOTE_ON_OFFSET + 128:
                pitch = t - NOTE_ON_OFFSET
                min_pitch = min(min_pitch, pitch)
                max_pitch = max(max_pitch, pitch)
                has_notes = True
            elif NOTE_OFF_OFFSET <= t < NOTE_OFF_OFFSET + 128:
                pitch = t - NOTE_OFF_OFFSET
                min_pitch = min(min_pitch, pitch)
                max_pitch = max(max_pitch, pitch)
                has_notes = True
        if not has_notes:
            return tokens
        # Check bounds
        if min_pitch + semitone_shift < 0 or max_pitch + semitone_shift > 127:
            return tokens  # Skip shifting if would exceed MIDI pitch bounds
        
        # Apply shift
        shifted = []
        for t in tokens:
            if NOTE_ON_OFFSET <= t < NOTE_ON_OFFSET + 128:
                pitch = (t - NOTE_ON_OFFSET) + semitone_shift
                shifted.append(NOTE_ON_OFFSET + pitch)
            elif NOTE_OFF_OFFSET <= t < NOTE_OFF_OFFSET + 128:
                pitch = (t - NOTE_OFF_OFFSET) + semitone_shift
                shifted.append(NOTE_OFF_OFFSET + pitch)
            else:
                shifted.append(t)
        return shifted


def test_maestro_dataset():
    """Test MAESTRO dataset loading."""
    # You'll need to update this path to where you downloaded MAESTRO
    data_dir = "../DataFiles/MAESTRO"
    
    if not os.path.exists(data_dir):
        print("MAESTRO dataset not found. Please download it first.")
        print("Download from: https://magenta.tensorflow.org/datasets/maestro")
        return
    
    print("=== Testing Training Dataset (with augmentation) ===")
    train_dataset = MAESTRODataset(
        data_dir=data_dir,
        split='train',
        seq_length=512,  # Small for testing
        years=['2018'],  # Just one year
        max_pieces=5,  # Just 5 pieces
        augmentation=True,
    )
    
    print(f"Train dataset size: {len(train_dataset)} sequences")
    
    # Get first item
    item = train_dataset[0]
    print(f"Input shape: {item['input_ids'].shape}")
    print(f"Label shape: {item['labels'].shape}")
    print(f"First 10 input tokens: {item['input_ids'][:10].tolist()}")
    print(f"First 10 label tokens: {item['labels'][:10].tolist()}")
    
    # Verify shift: labels should be input shifted by 1
    assert torch.all(item['input_ids'][1:] == item['labels'][:-1]), "Labels should be inputs shifted by 1"
    
    print("\n=== Testing Validation Dataset (pre-encoded) ===")
    val_dataset = MAESTRODataset(
        data_dir=data_dir,
        split='validation',
        seq_length=512,
        augmentation=False,
    )
    
    print(f"Validation dataset size: {len(val_dataset)} sequences")
    val_item = val_dataset[0]
    print(f"Val input shape: {val_item['input_ids'].shape}")
    print(f"Val label shape: {val_item['labels'].shape}")
    
    # Verify consistency
    assert val_item['input_ids'].shape[0] == 512, "Sequence length should match"
    assert val_item['labels'].shape[0] == 512, "Sequence length should match"
    
    print("\n✓ MAESTRO dataset test passed!")


if __name__ == "__main__":
    test_maestro_dataset()