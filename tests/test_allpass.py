import numpy as np
import pytest
from awave_phasealign.allpass import allpass_response, optimize_allpass_alignment


def test_first_order_has_unity_magnitude_and_minus_90_at_center():
    h = allpass_response(np.array([1000.]), 48000., order=1, frequency_center_hz=1000.)
    assert abs(abs(h[0])-1) < 1e-12
    assert np.angle(h[0], deg=True) == pytest.approx(-90., abs=1e-8)


def test_second_order_has_unity_magnitude_and_minus_180_at_center():
    h = allpass_response(np.array([1000.]), 48000., order=2, frequency_center_hz=1000., q=.707)
    assert abs(abs(h[0])-1) < 1e-12
    assert abs(abs(np.angle(h[0], deg=True))-180.) < 1e-8


def test_allpass_unity_magnitude_over_band():
    f=np.geomspace(20,20000,2000)
    for order,q in ((1,None),(2,.5),(2,.707),(2,2.)):
        h=allpass_response(f,48000,order=order,frequency_center_hz=1000,q=q)
        assert np.max(np.abs(np.abs(h)-1)) < 1e-10


def test_invert_is_exact_180_degree_flip():
    f=np.array([100.,500.,1000.,5000.])
    a=allpass_response(f,48000,order=2,frequency_center_hz=1000,q=.8)
    b=allpass_response(f,48000,order=2,frequency_center_hz=1000,q=.8,invert=True)
    assert np.allclose(b,-a)


def test_rejects_invalid_order_and_q():
    with pytest.raises(ValueError): allpass_response(np.array([100.]),48000,order=3,frequency_center_hz=1000)
    with pytest.raises(ValueError): allpass_response(np.array([100.]),48000,order=2,frequency_center_hz=1000,q=0)


def test_optimizer_finds_known_second_order_section():
    fs=48000.; f=np.geomspace(300,3000,220)
    known=allpass_response(f,fs,order=2,frequency_center_hz=1000,q=.707)
    result=optimize_allpass_alignment(f,np.ones(f.size),np.conj(known),band_hz=(300,3000),
        sample_rate_hz=fs,frequency_candidates_hz=[800,1000,1200],q_candidates=[.707],
        delay_candidates_ms=[0],phase_candidates_deg=[0],include_bypass=True)
    assert result.allpass is not None and result.allpass.order==2
    assert result.allpass.frequency_hz==1000 and result.score>.999999


def test_optimizer_only_returns_a10d_phase_steps():
    f=np.geomspace(100,1000,30)
    r=optimize_allpass_alignment(f,np.ones(30),np.ones(30),band_hz=(100,1000),sample_rate_hz=48000,
        frequency_candidates_hz=[500],delay_candidates_ms=[0])
    assert 0<=r.phase_rotation_deg<=354 and r.phase_rotation_deg%6==0
