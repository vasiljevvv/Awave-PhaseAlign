import pytest

from awave_phasealign.crossover_config import (
    AcousticCrossoverBranch, EmitterAcousticCrossover,
    acoustic_crossover_fingerprint, validate_system_acoustic_crossovers,
)
from awave_phasealign.global_optimizer import A10D_EMITTER_CHANNEL_GROUPS


def _system():
    return [
        EmitterAcousticCrossover(group, AcousticCrossoverBranch(False),
                                 AcousticCrossoverBranch(False))
        for group in A10D_EMITTER_CHANNEL_GROUPS
    ]


def test_system_requires_exactly_seven_physical_acoustic_records():
    with pytest.raises(ValueError, match="exactly seven"):
        validate_system_acoustic_crossovers(_system()[:6])


def test_system_records_must_follow_physical_a10d_order():
    records = _system()
    records[0], records[1] = records[1], records[0]
    with pytest.raises(ValueError, match="follow A10D groups"):
        validate_system_acoustic_crossovers(records)


def test_present_acoustic_branch_requires_frequency_and_response_type():
    branch = AcousticCrossoverBranch(True, 400.0, None, 24.0)
    with pytest.raises(ValueError, match="response_type"):
        branch.validate("HPF")


def test_unknown_acoustic_shape_can_be_recorded_without_inventing_slope():
    branch = AcousticCrossoverBranch(True, 400.0, "unknown", None)
    branch.validate("HPF")


def test_absent_branch_rejects_stale_parameters():
    branch = AcousticCrossoverBranch(False, 400.0, "Linkwitz-Riley", 24.0)
    with pytest.raises(ValueError, match="must not contain"):
        branch.validate("LPF")


def test_acoustic_hpf_must_be_below_lpf():
    crossover = EmitterAcousticCrossover(
        (1,),
        AcousticCrossoverBranch(True, 500.0, "measured acoustic roll-off", 24.0),
        AcousticCrossoverBranch(True, 400.0, "measured acoustic roll-off", 24.0),
    )
    with pytest.raises(ValueError, match="acoustic HPF frequency must be lower"):
        crossover.validate()


def test_linked_subwoofer_is_one_record_for_outputs_7_8():
    records = _system()
    assert records[-1].channel_group == (7, 8)
    assert len(validate_system_acoustic_crossovers(records)) == 7


def test_response_type_label_is_preserved_without_filter_family_whitelist():
    crossover = EmitterAcousticCrossover(
        (2,),
        AcousticCrossoverBranch(True, 400.0, "measured in-car acoustic slope", 18.5),
        AcousticCrossoverBranch(False),
    )
    crossover.validate()
    assert crossover.hpf.response_type == "measured in-car acoustic slope"


def test_acoustic_configuration_fingerprint_is_deterministic_and_sensitive_to_changes():
    first = _system()
    second = _system()
    assert acoustic_crossover_fingerprint(first) == acoustic_crossover_fingerprint(second)
    second[0] = EmitterAcousticCrossover(
        (1,),
        AcousticCrossoverBranch(True, 400.0, "unknown", None),
        AcousticCrossoverBranch(False),
    )
    assert acoustic_crossover_fingerprint(first) != acoustic_crossover_fingerprint(second)


def test_fingerprint_normalizes_equivalent_integer_and_float_frequencies():
    integer_config = _system()
    float_config = _system()
    integer_config[0] = EmitterAcousticCrossover(
        (1,), AcousticCrossoverBranch(True, 400, "unknown", None),
        AcousticCrossoverBranch(False),
    )
    float_config[0] = EmitterAcousticCrossover(
        (1,), AcousticCrossoverBranch(True, 400.0, "unknown", None),
        AcousticCrossoverBranch(False),
    )
    assert acoustic_crossover_fingerprint(integer_config) == acoustic_crossover_fingerprint(float_config)
