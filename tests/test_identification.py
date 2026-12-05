import numpy as np
import pytest
from awave_phasealign.identification import identify_two_input_fir, fir_frequency_response

def _conv(x, h):
    return np.convolve(x, h, mode="full")[:x.size]

def test_recovers_two_paths():
    rng = np.random.default_rng(20261205)
    n = 12000
    xr, xt = rng.standard_normal(n), rng.standard_normal(n)
    hr = np.array([0.72, 0.21, -0.08, 0.035, 0.01])
    ht = np.array([0.13, -0.31, 0.19, 0.07, -0.025])
    y = _conv(xr, hr) + _conv(xt, ht) + rng.normal(0, 1e-5, n)
    result = identify_two_input_fir(xr, xt, y, taps=hr.size)
    np.testing.assert_allclose(result.reference_fir, hr, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(result.test_fir, ht, atol=2e-5, rtol=2e-5)
    assert result.rank == 2*hr.size
    assert result.relative_residual < 1e-4

def test_rejects_identical_excitation():
    x = np.random.default_rng(7).standard_normal(2000)
    y = _conv(x, np.array([1.0, 0.2]))
    with pytest.raises(ValueError, match="ill-conditioned|rank deficient"):
        identify_two_input_fir(x, x.copy(), y, taps=2)

def test_rejects_silent_channel():
    xr = np.random.default_rng(8).standard_normal(1000)
    with pytest.raises(ValueError, match="non-zero energy"):
        identify_two_input_fir(xr, np.zeros_like(xr), xr, taps=4)

def test_fir_frequency_response_phase():
    f, H = fir_frequency_response(np.array([0.0, 1.0]), 48000, 1024)
    k = 100
    assert H[k] == pytest.approx(np.exp(-2j*np.pi*f[k]/48000))

def test_rejects_short_recording():
    x = np.ones(10)
    with pytest.raises(ValueError, match="more than twice"):
        identify_two_input_fir(x, x[::-1], x, taps=5)
