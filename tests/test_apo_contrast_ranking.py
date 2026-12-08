"""The apo/holo contrast metrics must actually influence ranking.

``merge_counter_screen_metrics`` produces ``delta_*_vs_apo`` columns, but no
preset ranked them, so the only apo-aware signal was raw ``holo_apo_rmsd``.
That is a bare distance: it is equally large whether a peptide genuinely
reorganises on metal binding or its apo prediction simply failed. For a
metal-responsive design -- the whole point of the counter-screen -- the holo
state must be *better resolved* than the apo one, which is what
``delta_complex_plddt_vs_apo`` measures.
"""

# ruff: noqa: INP001, PLR2004

import pandas as pd

from boltzgen.task.filter.filter import Filter
from boltzgen.task.filter.material_presets import (
    ligand_counter_screen_filtering_overrides,
)


def test_preset_ranks_the_apo_confidence_contrast():
    weights = ligand_counter_screen_filtering_overrides()
    assert weights["delta_complex_plddt_vs_apo"] == 1, (
        "the holo-vs-apo confidence contrast should be a primary signal"
    )
    assert weights["delta_protein_iptm_vs_apo"] is not None
    # The raw distance stays, but is no longer the only apo-aware metric.
    assert weights["holo_apo_rmsd"] == 1


def _ranked(df, metrics):
    task = Filter.__new__(Filter)
    task.df = df.copy()
    task.metrics = metrics
    task.df["num_filters_passed"] = 0
    task.sort_df()
    return list(task.df["id"])


# Real numbers from Cu_APhexamer_2Cu_zaxis/.../aggregate_metrics_analyze.csv.
# spec_9 moved further from its apo state, but is *worse* in holo confidence
# and its apo model is the more confident of the two -- it is not a
# metal-responsive design, it is a noisier one.
_REAL = pd.DataFrame(
    {
        "id": ["material_spec_3", "material_spec_9"],
        "holo_apo_rmsd": [1.08649, 3.53202],
        "complex_plddt": [0.50161, 0.46333],
        "apo_complex_plddt": [0.50368, 0.47199],
        "delta_complex_plddt_vs_apo": [-0.00207, -0.00866],
        "delta_protein_iptm_vs_apo": [-0.01021, -0.02071],
    }
)


def test_raw_rmsd_alone_prefers_the_merely_noisier_design():
    """Documents the old behaviour that motivated the change."""
    old = {"holo_apo_rmsd": 1, "complex_plddt": 2}
    assert _ranked(_REAL, old)[0] == "material_spec_9"


def test_adding_the_contrast_prefers_the_better_resolved_holo_state():
    new = ligand_counter_screen_filtering_overrides()
    assert _ranked(_REAL, new)[0] == "material_spec_3"


def test_a_genuine_switch_still_outranks_a_static_design():
    """A real metal-responsive design must not be penalised by the change."""
    df = pd.DataFrame(
        {
            "id": ["switch", "static"],
            # The switch reorganises AND is better resolved with the metal.
            "holo_apo_rmsd": [6.0, 0.4],
            "complex_plddt": [0.85, 0.84],
            "delta_complex_plddt_vs_apo": [0.30, 0.00],
            "delta_protein_iptm_vs_apo": [0.25, 0.00],
        }
    )
    assert _ranked(df, ligand_counter_screen_filtering_overrides())[0] == "switch"


def test_ranking_is_inert_when_the_counter_screen_did_not_run():
    """Without apo columns the preset must rank exactly as before."""
    df = pd.DataFrame(
        {
            "id": ["a", "b"],
            "complex_plddt": [0.9, 0.5],
            "ligand_iptm": [0.8, 0.4],
        }
    )
    assert _ranked(df, ligand_counter_screen_filtering_overrides()) == ["a", "b"]
