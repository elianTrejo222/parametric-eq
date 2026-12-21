import numpy as np
import pytest
from scipy.signal import butter, freqz

from rbj import lowpass, highpass, peak, low_shelf, high_shelf

SR = 44100
BUTTERWORTH_Q = 1 / np.sqrt(2)


def gain_at(b, a, f, fs=SR):
    """Gain of the filter (b, a) at frequency f, in dB."""
    _, h = freqz(b, a, worN=[f], fs=fs)
    return 20 * np.log10(np.abs(h[0]))


def normalized(b, a):
    """Divide b and a by a0 so they can be compared with SciPy's output."""
    b, a = np.asarray(b, dtype=float), np.asarray(a, dtype=float)
    return b / a[0], a / a[0]


@pytest.mark.parametrize("f0", [100, 1000, 10000])
def test_lowpass_matches_butterworth(f0):
    b, a = normalized(*lowpass(f0=f0, Q=BUTTERWORTH_Q, fs=SR))
    b_ref, a_ref = butter(2, f0, btype="lowpass", fs=SR)
    assert np.allclose(b, b_ref)
    assert np.allclose(a, a_ref)


@pytest.mark.parametrize("gain_db", [-12, -6, 6, 12])
def test_peak_hits_gain_at_f0(gain_db):
    b, a = peak(f0=1000, Q=1.0, fs=SR, gain_db=gain_db)
    assert gain_at(b, a, 1000) == pytest.approx(gain_db, abs=1e-6)
    
@pytest.mark.parametrize("f0", [100, 1000, 10000])
def test_highpass_matches_butterworth(f0):
    b, a = normalized(*highpass(f0=f0, Q=BUTTERWORTH_Q, fs=SR))
    b_ref, a_ref = butter(2, f0, btype="highpass", fs=SR)
    assert np.allclose(b, b_ref)
    assert np.allclose(a, a_ref)


def test_peak_at_0db_is_passthrough():
    b, a = normalized(*peak(f0=1000, Q=1.0, fs=SR, gain_db=0))
    assert np.allclose(b, a)


@pytest.mark.parametrize("gain_db", [-6, 6])
def test_low_shelf_gains(gain_db):
    b, a = low_shelf(f0=200, Q=BUTTERWORTH_Q, fs=SR, gain_db=gain_db)
    assert gain_at(b, a, 20) == pytest.approx(gain_db, abs=0.01)
    assert gain_at(b, a, 20000) == pytest.approx(0, abs=0.01)
    assert gain_at(b, a, 200) == pytest.approx(gain_db / 2, abs=1e-6)


@pytest.mark.parametrize("gain_db", [-6, 6])
def test_high_shelf_gains(gain_db):
    b, a = high_shelf(f0=5000, Q=BUTTERWORTH_Q, fs=SR, gain_db=gain_db)
    assert gain_at(b, a, 20) == pytest.approx(0, abs=0.01)
    assert gain_at(b, a, 20000) == pytest.approx(gain_db, abs=0.01)
    assert gain_at(b, a, 5000) == pytest.approx(gain_db / 2, abs=1e-6)