"""Run with python tests/test_preprocessing.py. No model or audio downloads."""
from io import BytesIO
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import librosa
import numpy as np
import soundfile as sf


class TestAudioPreprocessing(unittest.TestCase):
    def test_mono_and_stereo_inputs(self):
        def capture(samples, *, return_tensors, sampling_rate):
            self.assertEqual((return_tensors, sampling_rate), ("pt", 16000))
            return SimpleNamespace(input_values=samples)

        path = Path(__file__).resolve().parents[1] / "wham/embedding/preprocessing.py"
        stub = SimpleNamespace(from_pretrained=lambda _: capture)
        with patch.dict("sys.modules", transformers=SimpleNamespace(Wav2Vec2Processor=stub)):
            preprocess = runpy.run_path(str(path))["preprocess_audio"]

        left = np.linspace(-0.25, 0.25, 96, dtype=np.float32)
        stereo = np.column_stack((left, np.zeros_like(left)))
        for samples, rate in [(left, 48000), (stereo, 16000), (stereo, 48000)]:
            with self.subTest(rate=rate, shape=samples.shape):
                buf = BytesIO()
                sf.write(buf, samples, rate, format="WAV", subtype="FLOAT")
                buf.seek(0)
                result = preprocess(buf)
                mono = left.astype(float) if samples.ndim == 1 else left.astype(float) / 2
                expected = librosa.resample(mono, orig_sr=rate, target_sr=16000)
                self.assertEqual(result.shape, (96 * 16000 // rate,))
                np.testing.assert_allclose(result, expected, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
