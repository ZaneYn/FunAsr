import pytest
import numpy as np
import soundfile as sf


@pytest.fixture
def make_wav(tmp_path):
    """Factory fixture to create wav files."""
    def _make(name="test.wav", sr=16000, channels=1, duration=0.5):
        path = tmp_path / name
        samples = np.random.randn(int(sr * duration)).astype(np.float32)
        if channels == 2:
            samples = np.column_stack([samples, samples])
        sf.write(str(path), samples, sr)
        return str(path)
    return _make
