"""
MIDI preprocessing: sustain pedal handling and cleaning.
"""

# Import used libraries
import pretty_midi
from typing import List, Tuple
from copy import deepcopy

class MIDIPreprocessor:
    """ Preprocesses MIDI files before encoding. """

    def __init__(self, sustain_pedal_extend: bool = True):
        """
        Initialize preprocessor.

        Args:
            sustain_pedal_extend: Whether to extend note durations based on sustain pedal.
        """
        self.sustain_pedal_extend = sustain_pedal_extend


    def preprocess(self, midi: pretty_midi.PrettyMIDI) -> pretty_midi.PrettyMIDI:
        """
        Preprocess MIDI file.

        Args:
            midi: Input PrettyMIDI object

        Returns:
            Preprocessed PrettyMIDI object (deep copy)
        """
        # Create a deep copy to avoid modifying the original
        midi = deepcopy(midi)

        # Process each instrument
        for instrument in midi.instruments:
            if instrument.is_drum:
                continue
            
            if self.sustain_pedal_extend:
                self._extend_sustain_pedal(instrument)
        
        return midi
    

    def _extend_sustain_pedal(self, instrument: pretty_midi.Instrument):
        """
        Extend note durations based on sustain pedal.

        Implements the Music Transformer paper's preprocessing:
        When sustain pedal is down (CC 64 >= 64), notes that are released
        during this period are extended until either:
        1. The next note of the same pitch, or
        2. The sustain pedal is released
        
        This modifies the instrument in-place.
        
        Args:
            instrument: PrettyMIDI Instrument object
        """
        # Get sustain pedal events
        sustain_periods = self._get_sustain_periods(instrument)
        
        if not sustain_periods:
            return  # No sustain pedal used
        
        # Extend notes within sustain periods
        for note in instrument.notes:
            # Check if note's RELEASE time (note.end) falls within any sustain period
            # This is the key: we extend notes that are released while sustain is down
            for sustain_start, sustain_end in sustain_periods:
                # Check if note.end (release time) is in sustain period
                if sustain_start <= note.end <= sustain_end:
                    # Find next note of same pitch
                    next_note_time = self._find_next_note_time(
                        instrument.notes, note.pitch, note.end
                    )
                    
                    if next_note_time is not None:
                        # Extend until next note (or sustain end, whichever is earlier)
                        note.end = min(next_note_time, sustain_end)
                    else:
                        # No next note, extend until pedal release
                        note.end = sustain_end
                    
                    break  # Only extend once per note

    def _get_sustain_periods(
        self,
        instrument: pretty_midi.Instrument
    ) -> List[Tuple[float, float]]:
        """
        Get time periods when sustain pedal is down.
        
        Args:
            instrument: PrettyMIDI Instrument object
            
        Returns:
            List of (start_time, end_time) tuples representing periods when
            sustain pedal (CC 64) is down (value >= 64)
        """
        # Find sustain pedal control changes (CC 64)
        sustain_changes = [
            (cc.time, cc.value) for cc in instrument.control_changes
            if cc.number == 64
        ]
        
        if not sustain_changes:
            return []
        
        # Sort by time
        sustain_changes.sort(key=lambda x: x[0])
        
        # Track periods when pedal is down (value >= 64)
        periods = []
        pedal_down_time = None
        
        for time, value in sustain_changes:
            if value >= 64 and pedal_down_time is None:
                # Pedal pressed
                pedal_down_time = time
            elif value < 64 and pedal_down_time is not None:
                # Pedal released
                periods.append((pedal_down_time, time))
                pedal_down_time = None
        
        # If pedal is still down at the end, extend to last note
        if pedal_down_time is not None and instrument.notes:
            last_note_end = max(note.end for note in instrument.notes)
            periods.append((pedal_down_time, last_note_end))
        
        return periods
    
    def _find_next_note_time(
        self,
        notes: List[pretty_midi.Note],
        pitch: int,
        after_time: float
    ) -> float:
        """
        Find the start time of the next note with the same pitch.
        
        Args:
            notes: List of Note objects
            pitch: MIDI pitch to search for
            after_time: Only consider notes starting after this time
            
        Returns:
            Start time of next note, or None if no such note exists
        """
        matching_notes = [
            note.start for note in notes
            if note.pitch == pitch and note.start > after_time
        ]
        
        if matching_notes:
            return min(matching_notes)
        return None


def test_sustain_pedal():
    """Test sustain pedal preprocessing with multiple scenarios."""
    
    print("=== Test 1: Basic sustain extension ===")
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    
    # Note ends during sustain period
    note = pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=0.5)
    instrument.notes.append(note)
    
    # Sustain pedal down at 0.4, up at 1.0
    instrument.control_changes.append(
        pretty_midi.ControlChange(number=64, value=127, time=0.4)
    )
    instrument.control_changes.append(
        pretty_midi.ControlChange(number=64, value=0, time=1.0)
    )
    
    midi.instruments.append(instrument)
    
    preprocessor = MIDIPreprocessor(sustain_pedal_extend=True)
    processed_midi = preprocessor.preprocess(midi)
    
    processed_note = processed_midi.instruments[0].notes[0]
    print(f"Original note end: 0.5s")
    print(f"Extended note end: {processed_note.end}s")
    assert abs(processed_note.end - 1.0) < 0.001, "Note should be extended to pedal release"
    print("v Test 1 passed!")
    
    print("\n=== Test 2: Note starts before sustain ===")
    midi2 = pretty_midi.PrettyMIDI()
    instrument2 = pretty_midi.Instrument(program=0)
    
    # Note that's already playing when sustain goes down
    note2 = pretty_midi.Note(velocity=100, pitch=60, start=0.2, end=0.6)
    instrument2.notes.append(note2)
    
    instrument2.control_changes.append(
        pretty_midi.ControlChange(number=64, value=127, time=0.4)
    )
    instrument2.control_changes.append(
        pretty_midi.ControlChange(number=64, value=0, time=1.0)
    )
    
    midi2.instruments.append(instrument2)
    processed_midi2 = preprocessor.preprocess(midi2)
    processed_note2 = processed_midi2.instruments[0].notes[0]
    
    print(f"Original note: start=0.2s, end=0.6s")
    print(f"Sustain period: 0.4s to 1.0s")
    print(f"Extended note end: {processed_note2.end}s")
    assert abs(processed_note2.end - 1.0) < 0.001, "Note should be extended (release during sustain)"
    print("v Test 2 passed!")
    
    print("\n=== Test 3: Note ends before sustain ===")
    midi3 = pretty_midi.PrettyMIDI()
    instrument3 = pretty_midi.Instrument(program=0)
    
    # Note ends before sustain starts
    note3 = pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=0.3)
    instrument3.notes.append(note3)
    
    instrument3.control_changes.append(
        pretty_midi.ControlChange(number=64, value=127, time=0.4)
    )
    instrument3.control_changes.append(
        pretty_midi.ControlChange(number=64, value=0, time=1.0)
    )
    
    midi3.instruments.append(instrument3)
    processed_midi3 = preprocessor.preprocess(midi3)
    processed_note3 = processed_midi3.instruments[0].notes[0]
    
    print(f"Original note end: 0.3s")
    print(f"Sustain period: 0.4s to 1.0s")
    print(f"Processed note end: {processed_note3.end}s")
    assert abs(processed_note3.end - 0.3) < 0.001, "Note should NOT be extended (ends before sustain)"
    print("v Test 3 passed!")
    
    print("\n=== Test 4: Re-strike during sustain ===")
    midi4 = pretty_midi.PrettyMIDI()
    instrument4 = pretty_midi.Instrument(program=0)
    
    # First note
    note4a = pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=0.5)
    instrument4.notes.append(note4a)
    
    # Re-strike same pitch
    note4b = pretty_midi.Note(velocity=100, pitch=60, start=0.7, end=0.9)
    instrument4.notes.append(note4b)
    
    instrument4.control_changes.append(
        pretty_midi.ControlChange(number=64, value=127, time=0.4)
    )
    instrument4.control_changes.append(
        pretty_midi.ControlChange(number=64, value=0, time=1.5)
    )
    
    midi4.instruments.append(instrument4)
    processed_midi4 = preprocessor.preprocess(midi4)
    
    processed_note4a = processed_midi4.instruments[0].notes[0]
    processed_note4b = processed_midi4.instruments[0].notes[1]
    
    print(f"First note: original end=0.5s, extended end={processed_note4a.end}s")
    print(f"Second note (re-strike): original end=0.9s, extended end={processed_note4b.end}s")
    
    # First note should be extended to second note's start (0.7), not pedal release
    assert abs(processed_note4a.end - 0.7) < 0.001, "Should extend to re-strike time"
    # Second note should be extended to pedal release
    assert abs(processed_note4b.end - 1.5) < 0.001, "Should extend to pedal release"
    print("v Test 4 passed!")
    
    print("\nv All sustain pedal tests passed!")


if __name__ == "__main__":
    test_sustain_pedal()