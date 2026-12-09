from __future__ import annotations

import numpy as np
import pytest

from awave_phasealign.rew_exchange import (
    export_rew_frd, import_rew_frd, rew_response_to_frf,
)
from awave_phasealign.signal_protocol import ComplexFrequencyResponse


def _frf():
    f = np.geomspace(20, 20000, 128)
    magnitude = -3.0 + 2.0 * np.sin(np.log(f))
    phase = np.linspace(-170, 170, len(f))
    transfer = 10 ** (magnitude / 20) * np.exp(1j * np.deg2rad(phase))
    valid = np.ones(len(f), dtype=bool)
    valid[:2] = False
    transfer[:2] = np.nan + 1j * np.nan
    magnitude[:2] = np.nan
    phase[:2] = np.nan
    return ComplexFrequencyResponse(f, transfer, magnitude, phase, 12.5, valid)


def test_rew_frd_round_trip_preserves_valid_frequency_magnitude_and_phase():
    original = _frf()
    text = export_rew_frd(
        original, title="CH1 CDT 0deg", metadata={"sample_rate_hz": "48000"},
    )
    assert text.startswith("* Awave PhaseAlign")
    assert "* Level kind: relative_transfer_db" in text
    loaded = import_rew_frd(text)
    assert loaded.title == "CH1 CDT 0deg"
    assert loaded.level_kind == "relative_transfer_db"
    assert loaded.metadata["sample_rate_hz"] == "48000"
    mask = original.valid_bins
    np.testing.assert_allclose(loaded.frequencies_hz, original.frequencies_hz[mask])
    np.testing.assert_allclose(loaded.magnitude_db, original.magnitude_db[mask])
    np.testing.assert_allclose(loaded.phase_deg, original.phase_deg[mask])


def test_rew_export_marks_missing_bins_and_does_not_invent_zero_phase():
    original = _frf()
    original = ComplexFrequencyResponse(
        original.frequencies_hz, original.transfer, original.magnitude_db,
        original.phase_deg, original.time_origin_samples,
        np.zeros_like(original.valid_bins),
    )
    with pytest.raises(ValueError, match="five valid"):
        export_rew_frd(original, title="invalid")


def test_rew_import_accepts_two_column_and_rew_comment_headers():
    source = "* Measurement: REW import\n* Freq(Hz) SPL(dB)\n20 70\n30 71\n40 72\n50 73\n60 74\n"
    loaded = import_rew_frd(source)
    assert loaded.phase_deg is None
    assert loaded.level_kind == "spl_db"


def test_rew_import_rejects_non_monotonic_or_short_data():
    with pytest.raises(ValueError, match="five data rows"):
        import_rew_frd("20 1\n30 2\n40 3\n")
    with pytest.raises(ValueError, match="increasing"):
        import_rew_frd("20 1 0\n30 2 0\n25 3 0\n40 4 0\n50 5 0\n")


def test_rew_imported_frd_is_not_timing_evidence():
    loaded = import_rew_frd("20 1 0\n30 2 0\n40 3 0\n50 4 0\n60 5 0\n")
    converted = rew_response_to_frf(loaded)
    assert converted.time_origin_samples == 0.0
    assert converted.valid_bins.all()



def test_rew_import_rejects_extra_numeric_columns_instead_of_silently_truncating():
    source = "20 70 0 123\\n30 71 0 123\\n40 72 0 123\\n50 73 0 123\\n60 74 0 123\\n"
    with pytest.raises(ValueError, match="exactly"):
        import_rew_frd(source)


def test_rew_response_metadata_is_immutable_and_string_typed():
    loaded = import_rew_frd("* Source: REW\\n20 70\\n30 71\\n40 72\\n50 73\\n60 74\\n")
    with pytest.raises(TypeError):
        loaded.metadata["source"] = "changed"
    with pytest.raises(TypeError, match="string"):
        import_rew_frd("20 70\\n30 71\\n40 72\\n50 73\\n60 74\\n").__class__(
            loaded.frequencies_hz, loaded.magnitude_db, loaded.phase_deg,
            loaded.level_kind, loaded.title, {1: "invalid"},
        )
