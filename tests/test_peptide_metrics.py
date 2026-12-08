"""Tests for the sequence-level peptide metrics."""

# ruff: noqa: INP001, PLR2004

import math

import pytest

from boltzgen.task.analyze.peptide_metrics import (
    HELIX_PROPENSITY_COST,
    compute_peptide_metrics,
    gravy,
    helix_propensity_cost,
    hydrophobic_moment,
    net_charge,
)

AMPHIPATHIC = "LKKLLKLLKKLLKLLKKL"
ALTERNATING = "LKLKLKLKLKLKLKLKLK"
POLY_LEU = "L" * 18


def test_helix_cost_ranks_known_helix_formers():
    assert helix_propensity_cost("A" * 20) == pytest.approx(0.0)
    assert helix_propensity_cost("P" * 20) == pytest.approx(3.16)
    # A poly-Gly stretch is far worse than poly-Ala but better than poly-Pro.
    assert (
        helix_propensity_cost("A" * 20)
        < helix_propensity_cost("G" * 20)
        < helix_propensity_cost("P" * 20)
    )


def test_helix_cost_detects_a_bad_designed_sequence():
    """A real design from this repo vs a canonical helical peptide."""
    designed = "SVVDWVHNKAYMAISYFHHY"  # from Cu_APhexamer_test
    canonical = "AEELLKKAEELLKKAEELLK"
    assert helix_propensity_cost(designed) > helix_propensity_cost(canonical)


def test_hydrophobic_moment_is_periodicity_selective():
    """The moment must peak at the periodicity it is probing."""
    # A helical amphipathic sequence scores high at 100 deg, nothing at 180.
    assert hydrophobic_moment(AMPHIPATHIC, 100.0) > 0.5
    assert hydrophobic_moment(AMPHIPATHIC, 180.0) == pytest.approx(0.0, abs=1e-6)
    # An i,i+1 alternating sequence is the opposite: a beta-strand pattern.
    assert hydrophobic_moment(ALTERNATING, 180.0) > 1.0
    assert hydrophobic_moment(ALTERNATING, 100.0) == pytest.approx(0.0, abs=1e-6)


def test_hydrophobic_moment_is_zero_without_segregation():
    for seq in (POLY_LEU, "K" * 18):
        assert hydrophobic_moment(seq) == pytest.approx(0.0, abs=1e-6)


def test_net_charge_signs_and_magnitude():
    # Termini alone, on a neutral sequence, roughly cancel.
    assert net_charge("A" * 20) == pytest.approx(0.0, abs=0.1)
    assert net_charge("K" * 10) > 9.0
    assert net_charge("E" * 10) < -9.0
    # Histidine is only partly protonated at pH 7 and fully at pH 4.
    assert 0.0 < net_charge("H" * 10) - net_charge("A" * 10) < 10.0
    assert net_charge("H" * 10, ph=4.0) > net_charge("H" * 10, ph=7.0)


def test_gravy_signs():
    assert gravy("I" * 10) > 0
    assert gravy("R" * 10) < 0


def test_compute_peptide_metrics_keys_and_prefix():
    m = compute_peptide_metrics(AMPHIPATHIC)
    expected = {
        "helix_propensity_cost",
        "gravy",
        "net_charge",
        "hydrophobic_moment",
        "aromatic_fraction",
        "beta_branched_fraction",
        "helix_breaker_count",
        "proline_count",
        "glycine_count",
        "sequence_length",
        "interior_proline_count",
    }
    assert set(m) == expected
    assert m["sequence_length"] == float(len(AMPHIPATHIC))

    pref = compute_peptide_metrics(AMPHIPATHIC, prefix="design_")
    assert set(pref) == {f"design_{k}" for k in expected}


def test_interior_proline_distinguishes_terminal_from_central():
    """A terminal proline is normal; a central one wrecks a helix."""
    terminal = compute_peptide_metrics("PAAAAAAAAAAAAAAAAAAP")
    interior = compute_peptide_metrics("AAAAAAAAAPPAAAAAAAAA")
    assert terminal["proline_count"] == 2.0
    assert terminal["interior_proline_count"] == 0.0
    assert interior["interior_proline_count"] == 2.0


def test_non_canonical_characters_are_ignored():
    assert compute_peptide_metrics("AAAXXAAA")["sequence_length"] == 6.0
    for value in compute_peptide_metrics("").values():
        assert value == 0.0 or math.isnan(value)


def test_helix_cost_table_is_complete():
    assert len(HELIX_PROPENSITY_COST) == 20
