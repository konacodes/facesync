"""
Audio extraction and phoneme analysis for lip sync.

Handles audio extraction from video, phoneme detection,
and viseme mapping for accurate lip synchronization.
"""

import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class PhonemeEvent:
    """
    A phoneme occurrence in the audio.

    Attributes:
        phoneme: Phoneme symbol (e.g., "AA", "EE", "M")
        start_ms: Start time in milliseconds
        end_ms: End time in milliseconds
        confidence: Detection confidence (0.0 to 1.0)
        viseme: Corresponding viseme for animation
    """
    phoneme: str
    start_ms: float
    end_ms: float
    confidence: float = 1.0
    viseme: str = "REST"

    @property
    def duration_ms(self) -> float:
        """Duration in milliseconds."""
        return self.end_ms - self.start_ms

    @property
    def center_ms(self) -> float:
        """Center timestamp."""
        return (self.start_ms + self.end_ms) / 2


@dataclass
class AudioSegment:
    """
    An audio segment with timing information.

    Attributes:
        samples: Audio samples as numpy array
        sample_rate: Sample rate in Hz
        start_ms: Start time in source audio
        duration_ms: Duration in milliseconds
    """
    samples: np.ndarray
    sample_rate: int
    start_ms: float
    duration_ms: float

    @property
    def end_ms(self) -> float:
        """End time in milliseconds."""
        return self.start_ms + self.duration_ms


class AudioProcessor:
    """
    Process audio for phoneme and viseme extraction.

    Handles audio loading, amplitude analysis, and basic phoneme
    detection for lip sync purposes.
    """

    # Phoneme to viseme mapping (Preston Blair style)
    PHONEME_TO_VISEME = {
        # Vowels
        "AA": "AA",  # father, hot
        "AE": "AA",  # cat, bat
        "AH": "AA",  # but, cup
        "AO": "OH",  # bought, law
        "AW": "OH",  # how, now
        "AY": "AA",  # my, buy
        "EH": "EE",  # bed, said
        "ER": "OH",  # bird, her
        "EY": "EE",  # say, day
        "IH": "EE",  # bit, sit
        "IY": "EE",  # see, beat
        "OW": "OH",  # go, boat
        "OY": "OH",  # boy, toy
        "UH": "OO",  # book, put
        "UW": "OO",  # boot, food

        # Consonants
        "B": "MM",   # boy, baby
        "CH": "CH",  # church, chin
        "D": "TH",   # dog, did
        "DH": "TH",  # this, that
        "F": "FF",   # five, fish
        "G": "EE",   # go, get
        "HH": "REST", # hat, hello
        "JH": "CH",  # joy, judge
        "K": "EE",   # cat, key
        "L": "TH",   # love, lily
        "M": "MM",   # mom, map
        "N": "TH",   # not, sun
        "NG": "EE",  # sing, ring
        "P": "MM",   # pop, put
        "R": "OH",   # red, run
        "S": "EE",   # sit, see
        "SH": "CH",  # she, ship
        "T": "TH",   # top, cat
        "TH": "TH",  # think, three
        "V": "FF",   # very, have
        "W": "OO",   # we, with
        "Y": "EE",   # yes, yellow
        "Z": "EE",   # zoo, has
        "ZH": "CH",  # measure, vision

        # Silence
        "SIL": "REST",
        "SP": "REST",
    }

    # Viseme set for lip sync
    VISEMES = ["REST", "AA", "EE", "OH", "OO", "MM", "FF", "TH", "CH"]

    def __init__(self, sample_rate: int = 16000):
        """
        Initialize audio processor.

        Args:
            sample_rate: Target sample rate for processing
        """
        self.sample_rate = sample_rate
        self._audio_data: Optional[np.ndarray] = None
        self._original_sample_rate: int = sample_rate

    def load_audio(self, audio_path: Union[str, Path]) -> bool:
        """
        Load audio from file.

        Args:
            audio_path: Path to audio file (WAV, MP3, etc.)

        Returns:
            True if successful, False otherwise
        """
        audio_path = Path(audio_path)

        if audio_path.suffix.lower() == ".wav":
            return self._load_wav(audio_path)
        else:
            # Convert to WAV using FFmpeg
            return self._load_via_ffmpeg(audio_path)

    def _load_wav(self, wav_path: Path) -> bool:
        """Load audio from WAV file."""
        try:
            with wave.open(str(wav_path), "rb") as wf:
                self._original_sample_rate = wf.getframerate()
                n_channels = wf.getnchannels()
                n_frames = wf.getnframes()
                sample_width = wf.getsampwidth()

                # Read raw audio data
                raw_data = wf.readframes(n_frames)

                # Convert to numpy array
                if sample_width == 1:
                    dtype = np.uint8
                elif sample_width == 2:
                    dtype = np.int16
                elif sample_width == 4:
                    dtype = np.int32
                else:
                    return False

                audio = np.frombuffer(raw_data, dtype=dtype)

                # Convert to mono if stereo
                if n_channels == 2:
                    audio = audio.reshape(-1, 2)
                    audio = audio.mean(axis=1)

                # Convert to float
                if dtype == np.uint8:
                    audio = (audio.astype(np.float32) - 128) / 128
                else:
                    audio = audio.astype(np.float32) / np.iinfo(dtype).max

                self._audio_data = audio

                # Resample if needed
                if self._original_sample_rate != self.sample_rate:
                    self._resample()

                return True

        except Exception:
            return False

    def _load_via_ffmpeg(self, audio_path: Path) -> bool:
        """Load audio by converting with FFmpeg."""
        try:
            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            # Convert to WAV
            cmd = [
                "ffmpeg", "-y",
                "-i", str(audio_path),
                "-acodec", "pcm_s16le",
                "-ar", str(self.sample_rate),
                "-ac", "1",
                tmp_path,
            ]

            result = subprocess.run(cmd, capture_output=True, check=True)

            # Load the converted WAV
            success = self._load_wav(Path(tmp_path))

            # Cleanup
            Path(tmp_path).unlink()

            return success

        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def _resample(self):
        """Resample audio to target sample rate."""
        if self._audio_data is None:
            return

        from scipy.signal import resample

        current_samples = len(self._audio_data)
        target_samples = int(
            current_samples * self.sample_rate / self._original_sample_rate
        )

        self._audio_data = resample(self._audio_data, target_samples)

    def get_amplitude_at_time(self, time_ms: float, window_ms: float = 50) -> float:
        """
        Get RMS amplitude at a specific time.

        Args:
            time_ms: Time in milliseconds
            window_ms: Window size for RMS calculation

        Returns:
            RMS amplitude (0.0 to 1.0)
        """
        if self._audio_data is None:
            return 0.0

        sample_idx = int((time_ms / 1000) * self.sample_rate)
        window_samples = int((window_ms / 1000) * self.sample_rate)

        start = max(0, sample_idx - window_samples // 2)
        end = min(len(self._audio_data), sample_idx + window_samples // 2)

        if start >= end:
            return 0.0

        window = self._audio_data[start:end]
        rms = np.sqrt(np.mean(window ** 2))

        return float(np.clip(rms, 0, 1))

    def get_amplitude_envelope(
        self,
        start_ms: float = 0,
        end_ms: Optional[float] = None,
        step_ms: float = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get amplitude envelope over time range.

        Args:
            start_ms: Start time in milliseconds
            end_ms: End time in milliseconds (None = end of audio)
            step_ms: Time step for sampling

        Returns:
            Tuple of (timestamps, amplitudes)
        """
        if self._audio_data is None:
            return np.array([]), np.array([])

        if end_ms is None:
            end_ms = self.duration_ms

        timestamps = np.arange(start_ms, end_ms, step_ms)
        amplitudes = np.array([
            self.get_amplitude_at_time(t) for t in timestamps
        ])

        return timestamps, amplitudes

    def detect_speech_segments(
        self,
        threshold: float = 0.05,
        min_duration_ms: float = 50,
    ) -> List[Tuple[float, float]]:
        """
        Detect speech segments based on amplitude.

        Args:
            threshold: Amplitude threshold for speech detection
            min_duration_ms: Minimum segment duration

        Returns:
            List of (start_ms, end_ms) tuples
        """
        timestamps, amplitudes = self.get_amplitude_envelope(step_ms=10)

        segments = []
        in_speech = False
        segment_start = 0

        for i, (t, amp) in enumerate(zip(timestamps, amplitudes)):
            if amp > threshold and not in_speech:
                in_speech = True
                segment_start = t
            elif amp <= threshold and in_speech:
                in_speech = False
                if t - segment_start >= min_duration_ms:
                    segments.append((segment_start, t))

        # Handle ongoing segment at end
        if in_speech:
            if timestamps[-1] - segment_start >= min_duration_ms:
                segments.append((segment_start, timestamps[-1]))

        return segments

    def estimate_visemes(
        self,
        timestamps_ms: List[float],
    ) -> List[Dict[str, float]]:
        """
        Estimate viseme weights for given timestamps.

        Uses amplitude-based estimation when phoneme detection
        is not available.

        Args:
            timestamps_ms: List of timestamps to get visemes for

        Returns:
            List of viseme weight dictionaries
        """
        results = []

        for t in timestamps_ms:
            amp = self.get_amplitude_at_time(t)

            # Simple amplitude-based viseme estimation
            weights = {v: 0.0 for v in self.VISEMES}

            if amp < 0.05:
                # Silence
                weights["REST"] = 1.0
            elif amp < 0.2:
                # Low amplitude - likely consonants
                weights["MM"] = 0.5
                weights["REST"] = 0.5
            elif amp < 0.4:
                # Medium amplitude
                weights["EE"] = 0.4
                weights["AA"] = 0.3
                weights["REST"] = 0.3
            else:
                # High amplitude - likely open vowels
                weights["AA"] = 0.6
                weights["OH"] = 0.3
                weights["EE"] = 0.1

            results.append(weights)

        return results

    def get_viseme_at_time(self, time_ms: float) -> str:
        """
        Get dominant viseme at a specific time.

        Args:
            time_ms: Time in milliseconds

        Returns:
            Viseme name
        """
        weights = self.estimate_visemes([time_ms])[0]
        return max(weights, key=weights.get)

    @property
    def duration_ms(self) -> float:
        """Duration of loaded audio in milliseconds."""
        if self._audio_data is None:
            return 0.0
        return (len(self._audio_data) / self.sample_rate) * 1000

    @property
    def is_loaded(self) -> bool:
        """Check if audio is loaded."""
        return self._audio_data is not None

    def get_segment(
        self,
        start_ms: float,
        end_ms: float,
    ) -> Optional[AudioSegment]:
        """
        Get an audio segment.

        Args:
            start_ms: Start time in milliseconds
            end_ms: End time in milliseconds

        Returns:
            AudioSegment or None if invalid range
        """
        if self._audio_data is None:
            return None

        start_sample = int((start_ms / 1000) * self.sample_rate)
        end_sample = int((end_ms / 1000) * self.sample_rate)

        start_sample = max(0, start_sample)
        end_sample = min(len(self._audio_data), end_sample)

        if start_sample >= end_sample:
            return None

        return AudioSegment(
            samples=self._audio_data[start_sample:end_sample].copy(),
            sample_rate=self.sample_rate,
            start_ms=start_ms,
            duration_ms=end_ms - start_ms,
        )


class VisemeBlender:
    """
    Blend between visemes for smooth lip sync transitions.
    """

    def __init__(self, transition_ms: float = 50):
        """
        Initialize viseme blender.

        Args:
            transition_ms: Default transition duration between visemes
        """
        self.transition_ms = transition_ms
        self._current_viseme = "REST"
        self._target_viseme = "REST"
        self._transition_progress = 1.0

    def update(
        self,
        target_viseme: str,
        delta_ms: float,
    ) -> Dict[str, float]:
        """
        Update blender and get current weights.

        Args:
            target_viseme: Target viseme to blend towards
            delta_ms: Time since last update

        Returns:
            Dictionary of viseme weights
        """
        if target_viseme != self._target_viseme:
            self._current_viseme = self._get_dominant_viseme()
            self._target_viseme = target_viseme
            self._transition_progress = 0.0

        # Update transition progress
        if self._transition_progress < 1.0:
            self._transition_progress += delta_ms / self.transition_ms
            self._transition_progress = min(1.0, self._transition_progress)

        # Calculate blended weights
        weights = {}
        for viseme in AudioProcessor.VISEMES:
            if viseme == self._current_viseme:
                weights[viseme] = 1.0 - self._transition_progress
            elif viseme == self._target_viseme:
                weights[viseme] = self._transition_progress
            else:
                weights[viseme] = 0.0

        return weights

    def _get_dominant_viseme(self) -> str:
        """Get current dominant viseme."""
        return self._target_viseme if self._transition_progress >= 0.5 else self._current_viseme

    def reset(self):
        """Reset blender state."""
        self._current_viseme = "REST"
        self._target_viseme = "REST"
        self._transition_progress = 1.0
