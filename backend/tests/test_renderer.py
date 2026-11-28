import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app.renderer import render_preview


def _synthetic_track(path: Path, bpm: float, duration_sec: float = 24.0) -> None:
    sample_rate = 44100
    size = int(duration_sec * sample_rate)
    audio = np.zeros(size, dtype=np.float32)
    beat_sec = 60.0 / bpm
    for beat in np.arange(0.0, duration_sec, beat_sec):
        start = int(beat * sample_rate)
        length = min(size - start, int(0.12 * sample_rate))
        if length <= 0:
            continue
        t = np.arange(length, dtype=np.float32) / sample_rate
        audio[start : start + length] += 0.7 * np.sin(2 * np.pi * 55 * t) * np.exp(-18 * t)
    sf.write(path, np.column_stack([audio, audio]), sample_rate)


class RendererTests(unittest.TestCase):
    def test_renders_an_audible_stereo_preview(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track_a = root / "a.wav"
            track_b = root / "b.wav"
            output = root / "preview.wav"
            _synthetic_track(track_a, 112)
            _synthetic_track(track_b, 108)

            report = render_preview(track_a, track_b, output, bars=4)
            rendered, sample_rate = sf.read(output, always_2d=True)

        self.assertEqual(report.bars, 4)
        self.assertEqual(report.candidates_evaluated, 32)
        self.assertIn("lanes=", report.selected_profile)
        self.assertIn("gate=", report.selected_profile)
        self.assertGreater(report.transition_sec, 4)
        self.assertEqual(rendered.shape[1], 2)
        self.assertEqual(sample_rate, 44100)
        self.assertGreater(float(np.max(np.abs(rendered))), 0.01)


if __name__ == "__main__":
    unittest.main()
