from biquad import Biquad
import numpy as np
import pytest
from scipy.signal import butter, lfilter

SR = 44100


@pytest.fixture
def noise():
    rng = np.random.default_rng(seed=0)
    return rng.standard_normal(4096)


def test_passthrough(noise):
    f = Biquad([1, 0, 0], [1, 0, 0])
    assert np.array_equal(f.process(noise), noise)


def test_impulse_response_matches_scipy():
    b, a = butter(2, 1000, fs=SR)
    impulse = np.zeros(64)
    impulse[0] = 1.0
    assert np.allclose(Biquad(b, a).process(impulse), lfilter(b, a, impulse))


@pytest.mark.parametrize("btype", ["lowpass", "highpass"])
@pytest.mark.parametrize("cutoff", [100, 1000, 10000])
def test_matches_scipy_lfilter(noise, btype, cutoff):
    b, a = butter(2, cutoff, btype=btype, fs=SR)
    assert np.allclose(Biquad(b, a).process(noise), lfilter(b, a, noise))


def test_block_split_matches_whole(noise):
    b, a = butter(2, 1000, fs=SR)
    whole = Biquad(b, a).process(noise)
    f = Biquad(b, a)
    split = np.concatenate([f.process(noise[:1000]), f.process(noise[1000:])])
    assert np.allclose(whole, split)


def test_reset_clears_state(noise):
    b, a = butter(2, 1000, fs=SR)
    f = Biquad(b, a)
    first = f.process(noise)
    f.reset()
    assert np.allclose(f.process(noise), first)


def test_normalizes_by_a0(noise):
    b, a = butter(2, 1000, fs=SR)
    scaled = Biquad(3 * b, 3 * a)
    assert np.allclose(scaled.process(noise), lfilter(b, a, noise))


def test_does_not_modify_callers_arrays():
    b, a = butter(2, 1000, fs=SR)
    b2, a2 = 2 * b, 2 * a
    b_before, a_before = b2.copy(), a2.copy()
    Biquad(b2, a2)
    assert np.array_equal(b2, b_before) and np.array_equal(a2, a_before)

