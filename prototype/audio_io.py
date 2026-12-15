from pathlib import Path
import numpy as np
import soundfile as sf
from safe_play import safe_play

SAMPLES = Path(__file__).parent / "samples"


def db_to_gain(db):
    gain = 10 ** (db / 20)
    return gain


def gain_to_db(gain):
    db = 20 * np.log10(gain)
    return db


if __name__ == "__main__":
    assert db_to_gain(0) == 1.0
    assert np.isclose(gain_to_db(db_to_gain(-6)), -6)
    print(f"-6 dB = {db_to_gain(-6):.4f}x,  0.5x = {gain_to_db(0.5):.4f} dB")

    in_path = SAMPLES / "test.wav"
    info = sf.info(in_path)
    audio, sr = sf.read(in_path)
    print(audio.shape, audio.dtype, sr, info.subtype)

    reduced_audio = audio * db_to_gain(-6)
    sf.write(SAMPLES / "test_reduced_6db.wav", reduced_audio, sr, subtype=info.subtype)
    safe_play(reduced_audio, sr)
