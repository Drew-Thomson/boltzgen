"""Regression tests for two silent failures around per-peptide ligands.

1. ``min_ligand_distance`` / ``min_protein_distance`` set on an *anchored*
   (per-peptide) ligand were never written into the layout record, so the
   guidance step always used its hard-coded 1.8 A / 3.5 A fallbacks. The bug
   was invisible whenever a spec happened to request the fallback value.

2. Per-peptide ligands are projected onto their symmetry orbit, but clash
   resolution and minimum separation then move each ligand independently,
   pulling the orbit back apart -- and ``sym_ligand_rmsd`` gates on exactly
   that asymmetry.
"""

# ruff: noqa: INP001, PLR2004

import torch

from boltzgen.model.modules.material_layout import expand_material_spec
from boltzgen.model.modules.materials import symmetrize_non_axial_ligand_items


def _per_peptide_records(ligand_spec):
    _, layout = expand_material_spec(
        3,
        [
            {"type": "protein", "name": "p", "length": 12},
            {
                "type": "ligand",
                "attach_to": "p",
                "ligands_per_peptide": 1,
                **ligand_spec,
            },
        ],
    )
    return [
        r for r in layout["chains"] if r.get("attachment_scope") == "per_peptide"
    ]


def test_anchored_ligand_records_requested_clearances():
    records = _per_peptide_records(
        {"ccd": "ZN", "min_ligand_distance": 6.0, "min_protein_distance": 2.8}
    )
    assert records
    for record in records:
        assert record["min_ligand_distance"] == 6.0
        assert record["min_protein_distance"] == 2.8
        assert record["min_distance"] == 6.0


def test_anchored_ligand_clearance_defaults_match_the_axial_branch():
    records = _per_peptide_records({"ccd": "ZN"})
    assert records
    for record in records:
        assert record["min_ligand_distance"] == 3.5
        assert record["min_protein_distance"] == 1.8


def test_min_distance_alias_is_honoured():
    records = _per_peptide_records({"ccd": "ZN", "min_distance": 4.5})
    assert all(r["min_ligand_distance"] == 4.5 for r in records)


def test_min_ligand_distance_wins_over_min_distance():
    records = _per_peptide_records(
        {"ccd": "ZN", "min_distance": 4.5, "min_ligand_distance": 7.0}
    )
    assert all(r["min_ligand_distance"] == 7.0 for r in records)


# --- symmetry re-projection -------------------------------------------------


def _ring(n, radius=9.0):
    """Ideal C_n ring COMs and rotations about z."""
    angles = torch.arange(n, dtype=torch.float32) * (2 * torch.pi / n)
    coms = torch.stack(
        [radius * torch.cos(angles), radius * torch.sin(angles), torch.zeros(n)],
        dim=-1,
    )
    rots = torch.zeros(n, 3, 3)
    for i, a in enumerate(angles):
        c, s = torch.cos(a), torch.sin(a)
        rots[i] = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return coms, rots


def _items(n, coms):
    """One single-atom ligand per ring site, perfectly symmetric to start."""
    return [
        {
            "carried": (coms[i] * 1.2).unsqueeze(0).clone(),
            "placement_idx": i,
            "template_idx": 0,
            "instance_idx": 0,
        }
        for i in range(n)
    ]


def _orbit_spread(items, coms):
    """Max deviation of the ligands' local-frame offsets from their mean."""
    local = torch.stack(
        [
            item["carried"].mean(dim=0) - coms[item["placement_idx"]]
            for item in items
        ]
    )
    radii = local.norm(dim=-1)
    return float((radii - radii.mean()).abs().max())


def test_reprojection_restores_a_broken_orbit():
    n = 6
    coms, rots = _ring(n)
    items = _items(n, coms)
    p_mean = torch.zeros(3)
    q_mean = torch.zeros(3)
    r_kabsch = torch.eye(3)

    # Perturb one member, as an independent clash push would.
    items[2]["carried"] = items[2]["carried"] + torch.tensor([[1.7, -0.9, 0.4]])
    broken = _orbit_spread(items, coms)
    assert broken > 0.5, "test setup should produce a genuinely broken orbit"

    symmetrize_non_axial_ligand_items(
        items, coms, rots, p_mean, q_mean, r_kabsch, asym_unit_size=1
    )
    repaired = _orbit_spread(items, coms)
    assert repaired < broken
    assert repaired < 1e-4, f"orbit still asymmetric: {repaired}"


def test_reprojection_is_idempotent():
    n = 6
    coms, rots = _ring(n)
    items = _items(n, coms)
    items[0]["carried"] = items[0]["carried"] + torch.tensor([[0.8, 0.3, -0.2]])
    args = (coms, rots, torch.zeros(3), torch.zeros(3), torch.eye(3))

    symmetrize_non_axial_ligand_items(items, *args, asym_unit_size=1)
    once = [item["carried"].clone() for item in items]
    symmetrize_non_axial_ligand_items(items, *args, asym_unit_size=1)
    for before, item in zip(once, items):
        torch.testing.assert_close(item["carried"], before, atol=1e-5, rtol=1e-5)


def test_separate_orbits_do_not_mix():
    """Two instances on the same ring are distinct orbits."""
    n = 4
    coms, rots = _ring(n)
    items = []
    for instance in (0, 1):
        for i in range(n):
            items.append(
                {
                    "carried": (coms[i] * (1.2 + 0.5 * instance)).unsqueeze(0).clone(),
                    "placement_idx": i,
                    "template_idx": 0,
                    "instance_idx": instance,
                }
            )
    args = (coms, rots, torch.zeros(3), torch.zeros(3), torch.eye(3))
    symmetrize_non_axial_ligand_items(items, *args, asym_unit_size=1)

    r0 = items[0]["carried"].mean(dim=0).norm()
    r1 = items[n]["carried"].mean(dim=0).norm()
    # Averaging across both orbits would collapse these to a common radius.
    assert abs(float(r0 - r1)) > 1.0


def test_two_ligands_on_one_parent_are_not_treated_as_an_orbit():
    coms, rots = _ring(4)
    items = [
        {
            "carried": torch.tensor([[10.0, 0.0, 0.0]]),
            "placement_idx": 0,
            "template_idx": 0,
            "instance_idx": 0,
        },
        {
            "carried": torch.tensor([[0.0, 10.0, 0.0]]),
            "placement_idx": 0,
            "template_idx": 0,
            "instance_idx": 0,
        },
    ]
    before = [item["carried"].clone() for item in items]
    symmetrize_non_axial_ligand_items(
        items, coms, rots, torch.zeros(3), torch.zeros(3), torch.eye(3)
    )
    for prev, item in zip(before, items):
        torch.testing.assert_close(item["carried"], prev)


def test_single_item_is_left_alone():
    coms, rots = _ring(4)
    items = [
        {
            "carried": torch.tensor([[5.0, 1.0, 0.0]]),
            "placement_idx": 0,
            "template_idx": 0,
            "instance_idx": 0,
        }
    ]
    symmetrize_non_axial_ligand_items(
        items, coms, rots, torch.zeros(3), torch.zeros(3), torch.eye(3)
    )
    torch.testing.assert_close(items[0]["carried"], torch.tensor([[5.0, 1.0, 0.0]]))
