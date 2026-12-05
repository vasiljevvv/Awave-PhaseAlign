import pytest

from awave_phasealign.crossover_config import (
    CrossoverBranch, EmitterCrossover, validate_system_crossovers,
)
from awave_phasealign.global_optimizer import A10D_EMITTER_CHANNEL_GROUPS


def _system():
    return [
        EmitterCrossover(group, CrossoverBranch(False), CrossoverBranch(False))
        for group in A10D_EMITTER_CHANNEL_GROUPS
    ]


def test_system_requires_exactly_seven_physical_crossover_records():
    with pytest.raises(ValueError, match="exactly seven"):
        validate_system_crossovers(_system()[:6])


def test_system_crossover_records_must_follow_physical_a10d_order():
    records = _system()
    records[0], records[1] = records[1], records[0]
    with pytest.raises(ValueError, match="physical channel order"):
        validate_system_crossovers(records)


def test_enabled_branch_requires_frequency_type_and_slope():
    branch = CrossoverBranch(True, 400.0, None, 24.0)
    with pytest.raises(ValueError, match="filter_type"):
        branch.validate("HPF")


def test_disabled_branch_rejects_stale_parameters():
    branch = CrossoverBranch(False, 400.0, "Linkwitz-Riley", 24.0)
    with pytest.raises(ValueError, match="must not contain"):
        branch.validate("LPF")


def test_hpf_must_be_below_lpf():
    crossover = EmitterCrossover(
        (1,),
        CrossoverBranch(True, 500.0, "Butterworth", 24.0),
        CrossoverBranch(True, 400.0, "Linkwitz-Riley", 24.0),
    )
    with pytest.raises(ValueError, match="HPF frequency must be lower"):
        crossover.validate()


def test_linked_subwoofer_is_one_crossover_record_for_outputs_7_8():
    records = _system()
    assert records[-1].channel_group == (7, 8)
    assert len(validate_system_crossovers(records)) == 7


def test_filter_type_is_preserved_verbatim_without_whitelist():
    crossover = EmitterCrossover(
        (2,),
        CrossoverBranch(True, 400.0, "DSP label exactly as shown", 24.0),
        CrossoverBranch(False),
    )
    crossover.validate()
    assert crossover.hpf.filter_type == "DSP label exactly as shown"
