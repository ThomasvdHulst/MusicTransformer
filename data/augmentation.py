"""
Data augmentation: pitch transposition and time stretching.

Implements the augmentation strategy from the Music Transformer paper:
- Pitch transpositions: uniformly sampled from {-3, -2, -1, 0, 1, 2, 3} semitones
- Time stretches: uniformly sampled from {0.95, 0.975, 1.0, 1.025, 1.05}
"""

# Import used libraries
import pretty_midi
import numpy as np
from copy import deepcopy
from typing import List, Optional

class MIDIAugmenter:
    """
    Augments MIDI data with pitch transposition and time stretching.
    
    Following the Music Transformer paper, augmentation is applied stochastically
    during training to increase data diversity without requiring explicit storage
    of augmented versions.
    """

    def __init__(
        self,
        transpose_semitones: Optional[List[int]] = None,
        time_stretch_factors: Optional[List[float]] = None,
        verbose: bool = False,
    ):
        """
        Initialize augmenter with discrete augmentation parameters.
        
        Args:
            transpose_semitones: List of allowed transposition values in semitones.
                                Default: [-3, -2, -1, 0, 1, 2, 3] (as in paper)
            time_stretch_factors: List of allowed time stretch factors.
                                 Default: [0.95, 0.975, 1.0, 1.025, 1.05] (as in paper)
        """
        # Default values from Music Transformer paper
        if transpose_semitones is None:
            transpose_semitones = [-3, -2, -1, 0, 1, 2, 3]
        if time_stretch_factors is None:
            time_stretch_factors = [0.95, 0.975, 1.0, 1.025, 1.05]
        
        self.transpose_semitones = transpose_semitones
        self.time_stretch_factors = time_stretch_factors
        self.verbose = verbose
        
        if self.verbose:
            print(f"MIDIAugmenter initialized:")
            print(f"  Transpose range: {transpose_semitones} semitones")
            print(f"  Time stretch range: {time_stretch_factors}")
    

    def augment(
        self,
        midi: pretty_midi.PrettyMIDI,
        transpose_semitones: int = 0,
        time_stretch_factor: float = 1.0
    ) -> pretty_midi.PrettyMIDI:
        """
        Augment MIDI with specific transposition and time stretching parameters.
        
        Args:
            midi: Input PrettyMIDI object
            transpose_semitones: Number of semitones to transpose (can be negative)
            time_stretch_factor: Time stretch factor (> 1.0 = slower, < 1.0 = faster)
            
        Returns:
            Augmented PrettyMIDI object (deep copy)
        """
        # Create a deep copy to avoid modifying the original
        midi = deepcopy(midi)
        
        # Apply transposition
        if transpose_semitones != 0:
            self._apply_transposition(midi, transpose_semitones)
        
        # Apply time stretching
        if time_stretch_factor != 1.0:
            self._apply_time_stretch(midi, time_stretch_factor)
        
        return midi
    

    def random_augment(self, midi: pretty_midi.PrettyMIDI) -> pretty_midi.PrettyMIDI:
        """
        Apply random augmentation by uniformly sampling from allowed values.
        
        This is the method that should be called during training for stochastic
        data augmentation.
        
        Args:
            midi: Input PrettyMIDI object
            
        Returns:
            Augmented PrettyMIDI object (deep copy)
        """
        # Uniformly sample transposition and time stretch
        transpose_semitones = np.random.choice(self.transpose_semitones)
        time_stretch_factor = np.random.choice(self.time_stretch_factors)
        
        return self.augment(midi, transpose_semitones, time_stretch_factor)
    

    def _apply_transposition(self, midi: pretty_midi.PrettyMIDI, semitones: int):
        """
        Transpose all non-drum notes by a given number of semitones.
        
        Modifies midi in-place. Pitches are clipped to valid MIDI range [0, 127].
        
        Args:
            midi: PrettyMIDI object to modify
            semitones: Number of semitones to transpose (positive = up, negative = down)
        """
        for instrument in midi.instruments:
            if instrument.is_drum:
                continue  # Don't transpose drum tracks
            
            for note in instrument.notes:
                # Transpose and clip to valid MIDI range [0, 127]
                new_pitch = note.pitch + semitones
                note.pitch = np.clip(new_pitch, 0, 127)
    

    def _apply_time_stretch(self, midi: pretty_midi.PrettyMIDI, factor: float):
        """
        Stretch all time values by a given factor.
        
        Modifies midi in-place. Affects:
        - Note start and end times
        - Control change times
        - Pitch bend times
        
        Args:
            midi: PrettyMIDI object to modify
            factor: Time stretch factor
                   > 1.0: slower (stretched)
                   < 1.0: faster (compressed)
                   = 1.0: no change
        """
        for instrument in midi.instruments:
            # Stretch note times
            for note in instrument.notes:
                note.start *= factor
                note.end *= factor
            
            # Stretch control changes (e.g., sustain pedal)
            for cc in instrument.control_changes:
                cc.time *= factor
            
            # Stretch pitch bends
            for pb in instrument.pitch_bends:
                pb.time *= factor


def test_augmentation():
    """Test augmentation with comprehensive scenarios."""
    
    print("=== Test 1: No augmentation (identity) ===")
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    note = pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=1.0)
    instrument.notes.append(note)
    midi.instruments.append(instrument)
    
    augmenter = MIDIAugmenter()
    identity = augmenter.augment(midi, transpose_semitones=0, time_stretch_factor=1.0)
    
    assert identity.instruments[0].notes[0].pitch == 60, "Pitch should be unchanged"
    assert identity.instruments[0].notes[0].end == 1.0, "Time should be unchanged"
    print("v Identity augmentation test passed!")
    
    print("\n=== Test 2: Pitch transposition ===")
    transposed_up = augmenter.augment(midi, transpose_semitones=2, time_stretch_factor=1.0)
    assert transposed_up.instruments[0].notes[0].pitch == 62, "Should transpose up 2 semitones (C4 -> D4)"
    print(f"  C4 (60) -> D4 (62): v")
    
    transposed_down = augmenter.augment(midi, transpose_semitones=-2, time_stretch_factor=1.0)
    assert transposed_down.instruments[0].notes[0].pitch == 58, "Should transpose down 2 semitones (C4 -> A#3)"
    print(f"  C4 (60) -> A#3 (58): v")
    
    print("\n=== Test 3: Pitch clipping ===")
    # Test upper bound clipping
    high_note_midi = pretty_midi.PrettyMIDI()
    high_instrument = pretty_midi.Instrument(program=0)
    high_note = pretty_midi.Note(velocity=100, pitch=126, start=0.0, end=1.0)
    high_instrument.notes.append(high_note)
    high_note_midi.instruments.append(high_instrument)
    
    clipped_up = augmenter.augment(high_note_midi, transpose_semitones=3, time_stretch_factor=1.0)
    assert clipped_up.instruments[0].notes[0].pitch == 127, "Should clip to MIDI max (127)"
    print(f"  126 + 3 -> 127 (clipped): v")
    
    # Test lower bound clipping
    low_note_midi = pretty_midi.PrettyMIDI()
    low_instrument = pretty_midi.Instrument(program=0)
    low_note = pretty_midi.Note(velocity=100, pitch=1, start=0.0, end=1.0)
    low_instrument.notes.append(low_note)
    low_note_midi.instruments.append(low_instrument)
    
    clipped_down = augmenter.augment(low_note_midi, transpose_semitones=-3, time_stretch_factor=1.0)
    assert clipped_down.instruments[0].notes[0].pitch == 0, "Should clip to MIDI min (0)"
    print(f"  1 - 3 -> 0 (clipped): v")
    
    print("\n=== Test 4: Time stretching ===")
    stretched_slow = augmenter.augment(midi, transpose_semitones=0, time_stretch_factor=2.0)
    assert abs(stretched_slow.instruments[0].notes[0].end - 2.0) < 0.001, "Should double duration"
    print(f"  1.0s * 2.0 -> 2.0s: v")
    
    stretched_fast = augmenter.augment(midi, transpose_semitones=0, time_stretch_factor=0.5)
    assert abs(stretched_fast.instruments[0].notes[0].end - 0.5) < 0.001, "Should halve duration"
    print(f"  1.0s * 0.5 -> 0.5s: v")
    
    print("\n=== Test 5: Combined augmentation ===")
    combined = augmenter.augment(midi, transpose_semitones=3, time_stretch_factor=1.05)
    assert combined.instruments[0].notes[0].pitch == 63, "Should transpose to D#4 (63)"
    assert abs(combined.instruments[0].notes[0].end - 1.05) < 0.001, "Should stretch to 1.05s"
    print(f"  Pitch: 60 -> 63, Time: 1.0s -> 1.05s: v")
    
    print("\n=== Test 6: Random augmentation ===")
    np.random.seed(42)  # For reproducibility
    for i in range(5):
        random_aug = augmenter.random_augment(midi)
        pitch = random_aug.instruments[0].notes[0].pitch
        end_time = random_aug.instruments[0].notes[0].end
        print(f"  Sample {i+1}: pitch={pitch}, end_time={end_time:.3f}s")
        
        # Verify pitch is in valid range
        assert 0 <= pitch <= 127, "Pitch out of range"
        # Verify time is positive
        assert end_time > 0, "Time must be positive"
    print("v Random augmentation test passed!")
    
    print("\n=== Test 7: Sustain pedal time stretching ===")
    midi_with_pedal = pretty_midi.PrettyMIDI()
    instrument_with_pedal = pretty_midi.Instrument(program=0)
    
    note_pedal = pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=1.0)
    instrument_with_pedal.notes.append(note_pedal)
    
    # Add sustain pedal control
    sustain_down = pretty_midi.ControlChange(number=64, value=127, time=0.5)
    sustain_up = pretty_midi.ControlChange(number=64, value=0, time=1.5)
    instrument_with_pedal.control_changes.extend([sustain_down, sustain_up])
    
    midi_with_pedal.instruments.append(instrument_with_pedal)
    
    stretched_with_pedal = augmenter.augment(midi_with_pedal, transpose_semitones=0, time_stretch_factor=2.0)
    
    # Check note times are stretched
    assert abs(stretched_with_pedal.instruments[0].notes[0].end - 2.0) < 0.001
    
    # Check control change times are stretched
    cc_times = [cc.time for cc in stretched_with_pedal.instruments[0].control_changes]
    assert abs(cc_times[0] - 1.0) < 0.001, "Sustain down should be at 1.0s"
    assert abs(cc_times[1] - 3.0) < 0.001, "Sustain up should be at 3.0s"
    print(f"  Sustain pedal times stretched correctly: v")
    
    print("\nv All augmentation tests passed!")


if __name__ == "__main__":
    test_augmentation()