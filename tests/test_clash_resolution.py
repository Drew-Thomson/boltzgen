"""Behavioural tests for the metal/backbone clash resolver.

This function had no test coverage despite running once per ligand per
denoising step and being the only thing standing between a designed metal ion
and the peptide backbone.

Note on performance: the per-atom Python loop in here looks like an obvious
vectorisation target, but instrumenting a real six-chain Zn run showed it sees
a mean of 1.57 clashing atoms per call (max 5), with 40% of calls having none
at all. Vectorising it measured no faster end to end, so the loop was left
alone. Do not "optimise" it without measuring the real clash sizes first.
"""

# ruff: noqa: INP001, PLR2004

import torch

from boltzgen.model.modules.materials import resolve_protein_metal_clashes


def test_single_metal_1d_entry_point():
    """A bare (3,) input must round-trip as (3,)."""
    torch.manual_seed(0)
    protein = torch.randn(60, 3) * 3.0
    metal = torch.zeros(3)
    out = resolve_protein_metal_clashes(
        metal.clone(), protein_coords=protein, min_distance=3.0
    )
    assert out.shape == (3,)


def test_degenerate_all_coincident_atoms():
    """Every atom on top of the metal: the outward fallback must still fire."""
    protein = torch.zeros(20, 3)
    metal = torch.zeros(3)
    out = resolve_protein_metal_clashes(
        metal.clone(), protein_coords=protein, min_distance=3.0
    )
    assert torch.isfinite(out).all()
    # The fallback must push it clear rather than leaving it at the origin.
    assert out.norm() > 0.0


def test_no_clash_leaves_position_untouched():
    protein = torch.tensor([[50.0, 50.0, 50.0], [-50.0, -50.0, -50.0]])
    metal = torch.zeros(3)
    out = resolve_protein_metal_clashes(
        metal.clone(), protein_coords=protein, min_distance=3.0
    )
    torch.testing.assert_close(out, metal)


def test_clash_is_actually_resolved():
    """A metal buried in a loose cloud ends up further from the nearest atom."""
    torch.manual_seed(3)
    protein = torch.randn(80, 3) * 2.0
    metal = torch.zeros(3)
    before = torch.cdist(metal.unsqueeze(0), protein).min().item()
    out = resolve_protein_metal_clashes(
        metal.clone(), protein_coords=protein, assembly_com=protein.mean(0), min_distance=3.0
    )
    after = torch.cdist(out.unsqueeze(0), protein).min().item()
    assert after > before
