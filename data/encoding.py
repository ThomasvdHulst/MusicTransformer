"""
MIDI to token encoding for Music Transformer.

Implements the event-based representation.
- 128 NOTE_ON events (pitches 0-127)
- 128 NOTE_OFF events (pitches 0-127)
- 100 TIME_SHIFT events (10ms to 1000ms in 10ms increments)
- 32 SET_VELOCITY events (quantized from 128 MIDI velocities)
Total vocabulary: 388 tokens
"""

# Import used libraries
from typing import List, Tuple, Optional
import pretty_midi
from dataclasses import dataclass


# Token type constants
NOTE_ON_OFFSET = 0
NOTE_OFF_OFFSET = 128
TIME_SHIFT_OFFSET = 256
VELOCITY_OFFSET = 356

# Special tokens
PAD_TOKEN = 388
SOS_TOKEN = 389  # Start of sequence
EOS_TOKEN = 390  # End of sequence

VOCAB_SIZE = 391  # 388 + 3 special tokens


@dataclass
class Event:
    """ A single musical event with timing information. """
    time: float # Time in seconds
    type: str # 'note_on', 'note_off', 'velocity'
    pitch: Optional[int] = None # For note events
    velocity: Optional[int] = None # For note_on and velocity events


class MIDIEncoder:
    """ Encodes MIDI files into token sequences for the Music Transformer. """

    PAD_TOKEN = PAD_TOKEN
    SOS_TOKEN = SOS_TOKEN
    EOS_TOKEN = EOS_TOKEN
    VOCAB_SIZE = VOCAB_SIZE

    def __init__(
        self,
        velocity_bins: int = 32,
        max_time_shift: int = 1000,
        time_shift_resolution: int = 10,
        min_duration: int = 10,
    ):
        """
        Initialize the MIDI encoder.

        Args:
            velocity_bins: Number of velocity bins
            max_time_shift: Maximum time shift in ms
            time_shift_resolution: Time shift resolution in ms
            min_duration: Minimum note duration in ms
        """

        self.velocity_bins = velocity_bins
        self.max_time_shift = max_time_shift
        self.time_shift_resolution = time_shift_resolution
        self.min_duration = min_duration

        # Number of time shift tokens
        self.num_time_shifts = max_time_shift // time_shift_resolution

        # Validate vocabulary size
        expected_vocab = 128 + 128 + self.num_time_shifts + velocity_bins
        assert expected_vocab == 388, f"Vocab size mismatch: {expected_vocab} != 388"


    def encode_midi_file(self, midi_path: str) -> List[int]:
        """
        Encode a MIDI file into a sequence of tokens.

        Args:
            midi_path: Path to MIDI file

        Returns:
            List of token IDs
        """
        # Load MIDI file
        midi = pretty_midi.PrettyMIDI(midi_path)

        # Extract events
        events = self._extract_events(midi)

        # Convert events to tokens
        tokens = self._events_to_tokens(events)

        return tokens


    def _extract_events(self, midi: pretty_midi.PrettyMIDI) -> List[Event]:
        """

        Extract all note events from MIDI.

        Args:
            midi: PrettyMIDI object

        Returns:
            List of Events, sorted by time and event type
        """
        events = []

        # Iterate through all instruments
        for instrument in midi.instruments:
            if instrument.is_drum:
                continue # Skip drum tracks

            # Just extract the note as-is
            for note in instrument.notes:
                # Filter out very short notes
                duration_ms = (note.end - note.start) * 1000
                if duration_ms < self.min_duration:
                    continue

                # Add NOTE_ON event
                events.append(Event(
                    time=note.start,
                    type='note_on',
                    pitch=note.pitch,
                    velocity=note.velocity
                ))

                # Add NOTE_OFF event
                events.append(Event(
                    time=note.end,
                    type='note_off',
                    pitch=note.pitch
                ))

        # Sort events
        type_priority = {'note_off': 0, 'note_on': 1}
        events.sort(key=lambda e: (e.time, type_priority.get(e.type, 2), e.pitch or 0))

        return events


    def _apply_sustain_pedal(self, instrument: pretty_midi.Instrument) -> List[pretty_midi.Note]:
        """
        Extend note durations based on sustain pedal control changes.

        Args:
            instrument: PrettyMIDI Instrument

        Returns:
            List of notes with adjusted durations
        """
        # Get sustain pedal events (CC 64)
        sustain_changes = [(cc.time, cc.value >= 64) for cc in instrument.control_changes if cc.number == 64]
        sustain_changes.sort(key=lambda x: x[0])

        if not sustain_changes:
            return instrument.notes # No sustain pedal used

        # Build sustain periods
        sustain_periods = []
        sustain_on = False
        period_start = 0.0

        for time, is_down in sustain_changes:
            if is_down and not sustain_on:
                period_start = time
                sustain_on = True
            elif not is_down and sustain_on:
                sustain_periods.append((period_start, time))
                sustain_on = False

        # If sustain still on at end, extend to last note
        if sustain_on:
            last_note_time = max(note.end for note in instrument.notes) if instrument.notes else period_start
            sustain_periods.append((period_start, last_note_time))

        # Create pitch-to-notes mapping for finding next note
        notes_by_pitch = {}
        for note in instrument.notes:
            if note.pitch not in notes_by_pitch:
                notes_by_pitch[note.pitch] = []
            notes_by_pitch[note.pitch].append(note)

        # Sort notes of each pitch by start time
        for pitch_notes in notes_by_pitch.values():
            pitch_notes.sort(key=lambda n: n.start)
            
        # Extend note durations
        extended_notes = []
        for note in instrument.notes:
            extended_end = note.end

            # Check if note is within any sustain period
            for period_start, period_end in sustain_periods:
                if period_start <= note.start <= period_end:
                    # Find next note of same pitch
                    same_pitch_notes = notes_by_pitch[note.pitch]
                    next_note_time = None
                    for other_note in same_pitch_notes:
                        if other_note.start > note.start:
                            next_note_time = other_note.start
                            break
                            
                    # Extend to min of (period end, next note)
                    # Take max with original duration to never shorten
                    if next_note_time:
                        extended_end = max(extended_end, min(next_note_time, period_end))
                    else:
                        extended_end = max(extended_end, period_end)
                    break
            
            extended_notes.append(pretty_midi.Note(
                velocity=note.velocity,
                pitch=note.pitch,
                start=note.start,
                end=extended_end
            ))
        
        return extended_notes


    def _events_to_tokens(self, events: List[Event]) -> List[int]:
        """
        Convert events to token sequence.

        Args:
            events: List of Events

        Returns:
            List of token IDs
        """
        tokens = []
        current_time = 0.0 # Qunatized time in seconds
        current_velocity = 64 # Default velocity (mid-range)

        for event in events:
            # Calculate time shift in milliseconds
            time_shift_ms = (event.time - current_time) * 1000

            # Add time shift tokens if needed
            if time_shift_ms > 0:
                # Encode time shift and get actual quantized shift
                shift_tokens, actual_shift_ms = self._encode_time_shift(time_shift_ms)
                tokens.extend(shift_tokens)

                # Update current_time with QUANTIZED time, not original event time
                current_time += actual_shift_ms / 1000.0

            if event.type == 'note_on':
                # Set velocity if it changed
                if event.velocity != current_velocity:
                    velocity_token = self._encode_velocity(event.velocity)
                    tokens.append(velocity_token)
                    current_velocity = event.velocity
                
                # Add NOTE_ON token
                note_on_token = NOTE_ON_OFFSET + event.pitch
                tokens.append(note_on_token)
            
            elif event.type == 'note_off':
                # Add NOTE_OFF token
                note_off_token = NOTE_OFF_OFFSET + event.pitch
                tokens.append(note_off_token)

        return tokens


    def _encode_time_shift(self, time_shift_ms: float) -> Tuple[List[int], int]:
        """
        Encode a time shift as one or more TIME_SHIFT tokens.

        Time shifts are quantized to multiples of time_shift_resolution (10ms).
        Large shifts are split into multiple tokens.

        Args:
            time_shift_ms: Time shift in milliseconds

        Returns:
            Tuple of (list of TIME_SHIFT token IDs, actual quantized time in ms)
        """
        tokens = []
        # Quantize to nearest multiple of resolution
        time_shift_ms = round(time_shift_ms / self.time_shift_resolution) * self.time_shift_resolution
        original_shift_ms = time_shift_ms # Store for return value

        # Split into multiple tokens if necessary
        while time_shift_ms > 0:
            # Take the maximum possible shift
            shift = min(time_shift_ms, self.max_time_shift)
            
            # Convert to token ID (0-indexed: 10ms=0, 20ms=1, ..., 1000ms=99)
            shift_index = (shift // self.time_shift_resolution) - 1
            token = TIME_SHIFT_OFFSET + shift_index
            tokens.append(token)

            time_shift_ms -= shift

        return tokens, int(original_shift_ms)


    def _encode_velocity(self, velocity: int) -> int:
        """
        Encode MIDI velocity (0-127) into a velocity bin (0-31).

        Args:
            velocity: MIDI velocity (0-127)

        Returns:
            SET_VELOCITY token ID
        """
        # Quantize velocity into bins
        bin_index = int((velocity / 128) * self.velocity_bins)
        bin_index = min(bin_index, self.velocity_bins - 1) # Clamp to valid range

        return VELOCITY_OFFSET + bin_index


    def decode_tokens(self, tokens: List[int]) -> List[Tuple[float, str, int, int]]:
        """
        Decode token sequence back into events.

        Args:
            tokens: List of token IDs

        Returns:
            List of (time, type, pitch, velocity) tuples
        """
        events = []
        current_time = 0.0
        current_velocity = 64

        for token in tokens:
            # Skip special tokens
            if token in [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN]:
                continue

            if token >= VELOCITY_OFFSET:
                # SET_VELOCITY token
                bin_index = token - VELOCITY_OFFSET
                current_velocity = int((bin_index + 0.5) * (128 / self.velocity_bins))
            
            elif token >= TIME_SHIFT_OFFSET:
                # TIME_SHIFT token
                shift_index = token - TIME_SHIFT_OFFSET
                shift_ms = (shift_index + 1) * self.time_shift_resolution
                current_time += shift_ms / 1000.0
            
            elif token >= NOTE_OFF_OFFSET:
                # NOTE_OFF token
                pitch = token - NOTE_OFF_OFFSET
                events.append((current_time, 'note_off', pitch, 0))
            
            elif token >= NOTE_ON_OFFSET:
                # NOTE_ON token
                pitch = token - NOTE_ON_OFFSET
                events.append((current_time, 'note_on', pitch, current_velocity))
        
        return events


    def tokens_to_midi(self, tokens: List[int], output_path: Optional[str] = None) -> pretty_midi.PrettyMIDI:
        """
        Convert token sequence to MIDI file.

        Args:
            tokens: List of token IDs
            output_path: Optional path to save MIDI file

        Returns:
            PrettyMIDI object
        """
        # Decode tokens to events
        events = self.decode_tokens(tokens)

        # Create MIDI object
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0) # Acoustic Grand Piano

        # Track active notes (pitch -> (start_time, velocity))
        active_notes = {}

        for time, event_type, pitch, velocity in events:
            if event_type == 'note_on':
                # Start a new note
                active_notes[pitch] = (time, velocity)
            
            elif event_type == 'note_off' and pitch in active_notes:
                # End the note
                start_time, note_velocity = active_notes.pop(pitch)
                note = pretty_midi.Note(
                    velocity=note_velocity,
                    pitch=pitch,
                    start=start_time,
                    end=time
                )
                instrument.notes.append(note)
        
        # Close any remaining active notes
        max_time = events[-1][0] if events else 0
        for pitch, (start_time, velocity) in active_notes.items():
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=start_time,
                end=max_time + 0.5 # Extend by 0.5 seconds
            )
            instrument.notes.append(note)
        
        midi.instruments.append(instrument)
        
        # Save if output path provided
        if output_path:
            midi.write(output_path)
        
        return midi


def test_encoding():
    """Test encoding and decoding with timing consistency."""
    encoder = MIDIEncoder()
    
    # Create events for a C major triad (C4, E4, G4) with specific timings
    # that test quantization behavior
    events = [
        Event(time=0.0, type='note_on', pitch=60, velocity=80),
        Event(time=0.01, type='note_on', pitch=64, velocity=80),   # Exactly 10ms -> stays at 0.01s
        Event(time=0.025, type='note_on', pitch=67, velocity=80),  # 15ms later -> quantizes to 20ms -> 0.03s
        Event(time=1.0, type='note_off', pitch=60),
        Event(time=1.0, type='note_off', pitch=64),
        Event(time=1.0, type='note_off', pitch=67),
    ]
    
    # Encode
    tokens = encoder._events_to_tokens(events)
    print(f"Encoded tokens: {tokens}")
    print(f"Number of tokens: {len(tokens)}")
    
    # Decode
    decoded_events = encoder.decode_tokens(tokens)
    print(f"\nDecoded events:")
    for event in decoded_events:
        print(f"  Time: {event[0]:.3f}s, Type: {event[1]}, Pitch: {event[2]}, Velocity: {event[3]}")
    
    # Verify timing consistency
    assert len(decoded_events) == 6, "Should have 6 events"
    
    # After quantization: 0.0, 0.01, 0.03 seconds
    assert abs(decoded_events[0][0] - 0.000) < 0.001, "First note should be at 0.0s"
    assert abs(decoded_events[1][0] - 0.010) < 0.001, "Second note should be at 0.01s (already quantized)"
    assert abs(decoded_events[2][0] - 0.030) < 0.001, "Third note should be at 0.03s (0.025 + 0.015 rounds to 0.03)"
    
    # Verify note-offs are all at 1.0s
    assert abs(decoded_events[3][0] - 1.000) < 0.001, "Note offs should be at 1.0s"
    
    print("\n v Encoding test passed!")
    print("v Timing consistency verified!")


def test_quantization_behavior():
    """Test the quantization behavior for edge cases."""
    encoder = MIDIEncoder()
    
    print("\n=== Quantization Behavior Test ===")
    # Test banker's rounding behavior
    test_cases = [
        (5, 0),     # 5ms: round(0.5) = 0 (banker's rounding to even)
        (10, 10),   # 10ms: exact
        (14, 10),   # 14ms: round(1.4) = 1 -> 10ms
        (15, 20),   # 15ms: round(1.5) = 2 (banker's rounding to even) -> 20ms
        (16, 20),   # 16ms: round(1.6) = 2 -> 20ms
        (24, 20),   # 24ms: round(2.4) = 2 -> 20ms
        (25, 20),   # 25ms: round(2.5) = 2 (banker's rounding to even) -> 20ms
        (26, 30),   # 26ms: round(2.6) = 3 -> 30ms
        (35, 40),   # 35ms: round(3.5) = 4 (banker's rounding to even) -> 40ms
    ]
    
    for input_ms, expected_ms in test_cases:
        tokens, actual_ms = encoder._encode_time_shift(input_ms)
        status = "v" if actual_ms == expected_ms else "x"
        print(f"  {status} {input_ms}ms -> {actual_ms}ms (expected {expected_ms}ms)")
        assert actual_ms == expected_ms, f"Quantization mismatch"
    
    print("v Quantization test passed!")


def test_quantization_behavior():
    """Test the quantization behavior for edge cases."""
    encoder = MIDIEncoder()
    
    print("\n=== Quantization Behavior Test ===")
    # Test banker's rounding behavior
    test_cases = [
        (5, 0),     # 5ms: round(0.5) = 0 (banker's rounding to even)
        (10, 10),   # 10ms: exact
        (14, 10),   # 14ms: round(1.4) = 1 -> 10ms
        (15, 20),   # 15ms: round(1.5) = 2 (banker's rounding to even) -> 20ms
        (16, 20),   # 16ms: round(1.6) = 2 -> 20ms
        (24, 20),   # 24ms: round(2.4) = 2 -> 20ms
        (25, 20),   # 25ms: round(2.5) = 2 (banker's rounding to even) -> 20ms
        (26, 30),   # 26ms: round(2.6) = 3 -> 30ms
        (35, 40),   # 35ms: round(3.5) = 4 (banker's rounding to even) -> 40ms
    ]
    
    for input_ms, expected_ms in test_cases:
        tokens, actual_ms = encoder._encode_time_shift(input_ms)
        status = "v" if actual_ms == expected_ms else "x"
        print(f"  {status} {input_ms}ms -> {actual_ms}ms (expected {expected_ms}ms)")
        assert actual_ms == expected_ms, f"Quantization mismatch"
    
    print("v Quantization test passed!")


def test_roundtrip_with_quantization():
    """Test that quantization is consistent between encoding and decoding."""
    encoder = MIDIEncoder()
    
    print("\n=== Roundtrip Test with Quantization ===")
    
    # Create events with off-grid timings
    events = [
        Event(time=0.0, type='note_on', pitch=60, velocity=80),
        Event(time=0.015, type='note_on', pitch=64, velocity=80),  # Will quantize to 20ms
        Event(time=0.047, type='note_on', pitch=67, velocity=80),  # Will quantize to 50ms (32ms delta from 15ms)
        Event(time=0.5, type='note_off', pitch=60),
        Event(time=0.5, type='note_off', pitch=64),
        Event(time=0.5, type='note_off', pitch=67),
    ]
    
    # Encode
    tokens = encoder._events_to_tokens(events)
    
    # Decode
    decoded_events = encoder.decode_tokens(tokens)
    
    # Re-encode the decoded events
    events_from_decoded = [
        Event(time=t, type=typ, pitch=p, velocity=v)
        for t, typ, p, v in decoded_events
    ]
    tokens2 = encoder._events_to_tokens(events_from_decoded)
    
    # Tokens should be identical
    assert tokens == tokens2, "Roundtrip should produce identical tokens"
    
    print(f"  Original tokens: {tokens}")
    print(f"  Roundtrip tokens: {tokens2}")
    print("v Roundtrip test passed!")


if __name__ == "__main__":
    test_encoding()
    test_quantization_behavior()
    test_roundtrip_with_quantization()