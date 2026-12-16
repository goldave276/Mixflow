import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app.renderer import _has_ffmpeg_rubberband, _stretch_stereo, render_preview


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
    @unittest.skipUnless(os.getenv("MIXFLOW_SLOW") == "1", "slow test")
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

    def test_stretch_stereo_f32le_pipe_preserves_peaks_above_unity(self) -> None:
        self.assertTrue(_has_ffmpeg_rubberband())
        sr = 44100
        t = np.arange(sr, dtype=np.float32) / sr
        wave = 1.25 * np.sin(2.0 * np.pi * 220.0 * t)
        audio = np.stack([wave, wave]).astype(np.float32)

        stretched = _stretch_stereo(audio, rate=1.05, sample_rate=sr)
        self.assertEqual(stretched.dtype, np.float32)
        self.assertEqual(stretched.ndim, 2)
        self.assertEqual(stretched.shape[0], 2)
        self.assertTrue(stretched.flags.writeable)
        self.assertTrue(np.all(np.isfinite(stretched)))
        self.assertLess(abs(stretched.shape[1] - int(round(sr / 1.05))), 512)
        self.assertGreater(float(np.max(np.abs(stretched))), 1.05)


if __name__ == "__main__":
    unittest.main()
