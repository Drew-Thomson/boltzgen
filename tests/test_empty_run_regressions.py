"""Regressions for failure modes that silently destroyed or duplicated results.

Covers three defects found in the cyclic metal-peptide material path:

* ``merge_counter_screen_metrics`` rewriting the metrics CSV as a bare header
  when no design survived the pre-counter-screen gates, deleting the run.
* ``analyze`` overwriting ``bb_rmsd`` with the chain-order-independent lattice
  RMSD, collapsing Filter's ``global_rmsd`` and ``local_rmsd`` into one number.
* ``compute_refolded_ss_metrics`` running pydssp over all chains concatenated
  into a single pseudo-chain, fabricating H-bonds at every chain junction.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from boltzgen.task.analyze.merge_counter_screen_metrics import MergeCounterScreenMetrics


def _write_holo_csv(csv_path):
    pd.DataFrame(
        [
            {
                "id": "candidate_01",
                "complex_plddt": 85.0,
                "protein_iptm": 0.80,
                "design_iptm": 0.78,
                "min_interaction_pae": 4.0,
                "rmsd": 1.5,
                "neg_lattice_rmsd_refolded": -1.5,
            },
            {
                "id": "candidate_02",
                "complex_plddt": 82.0,
                "protein_iptm": 0.76,
                "design_iptm": 0.72,
                "min_interaction_pae": 4.5,
                "rmsd": 1.6,
                "neg_lattice_rmsd_refolded": -1.6,
            },
        ]
    ).to_csv(csv_path, index=False)


def test_zero_survivors_does_not_truncate_metrics_csv(tmp_path):
    """No counter-screen survivors must not delete the run's own results."""
    design_dir = tmp_path / "design"
    screen_dir = tmp_path / "screens"
    design_dir.mkdir(parents=True)
    screen_dir.mkdir(parents=True)

    # Every design was culled before counter-screening, so the mapping is empty.
    (screen_dir / "counter_screen_mapping.json").write_text(json.dumps({}))

    csv_path = design_dir / "aggregate_metrics_analyze.csv"
    _write_holo_csv(csv_path)

    MergeCounterScreenMetrics(str(design_dir), str(screen_dir)).run()

    df = pd.read_csv(csv_path)
    assert len(df) == 2, "metrics CSV was truncated; the run's results were destroyed"
    assert set(df["id"]) == {"candidate_01", "candidate_02"}


def test_partial_survivors_still_filters_to_screened_rows(tmp_path, monkeypatch):
    """When some designs do survive, the non-screened ones are still dropped."""
    design_dir = tmp_path / "design"
    screen_dir = tmp_path / "screens"
    design_dir.mkdir(parents=True)
    screen_dir.mkdir(parents=True)

    (screen_dir / "counter_screen_mapping.json").write_text(
        json.dumps({"candidate_01": {"apo": "candidate_01_apo"}})
    )
    np.savez_compressed(
        screen_dir / "candidate_01_apo.npz",
        complex_plddt=np.asarray([45.0]),
        protein_iptm=np.asarray([0.20]),
        design_iptm=np.asarray([0.18]),
        min_interaction_pae=np.asarray([18.0]),
    )
    monkeypatch.setattr(
        "boltzgen.task.analyze.merge_counter_screen_metrics._compute_cif_backbone_rmsd",
        lambda refold, design, *args, **kwargs: 5.0,
    )

    csv_path = design_dir / "aggregate_metrics_analyze.csv"
    _write_holo_csv(csv_path)

    MergeCounterScreenMetrics(str(design_dir), str(screen_dir)).run()

    df = pd.read_csv(csv_path)
    assert list(df["id"]) == ["candidate_01"]
    culled = pd.read_csv(design_dir / "culled_target_metrics_analyze.csv")
    assert list(culled["id"]) == ["candidate_02"]


def _bare_filter(design_dir):
    """A Filter with just enough state for ``load_dataframe``."""
    from boltzgen.task.filter.filter import Filter

    task = Filter.__new__(Filter)
    task.design_dir = design_dir
    task.from_inverse_folded = True
    task.use_affinity = False
    task.filter_bindingsite = False
    task.ligand_counter_screen = False
    task.drop_template_rmsd_filters = None
    task.refolding_rmsd_threshold = 2.5
    task.global_rmsd_threshold = 2.5
    task._explicit_global_rmsd_threshold = False
    task._metrics_override_given = False
    task.metrics = {"neg_local_rmsd": 1, "neg_global_rmsd": 2}
    task.filters = [
        {"feature": "local_rmsd", "lower_is_better": True, "threshold": 2.5},
        {"feature": "global_rmsd", "lower_is_better": True, "threshold": 2.5},
    ]
    return task


def test_filter_keeps_global_and_local_rmsd_distinct(tmp_path):
    """``global_rmsd`` and ``local_rmsd`` must not collapse onto one column.

    ``bb_rmsd`` is the strict chain-identity-preserving backbone RMSD;
    ``lattice_rmsd_refolded`` is the chain-order-independent one. Analysis used
    to overwrite the former with the latter, so Filter derived both of its RMSD
    columns from the same number: one quantity filtered twice and weighted
    three times during ranking.
    """
    design_dir = tmp_path / "design"
    design_dir.mkdir()
    pd.DataFrame(
        [
            {"id": "d1", "bb_rmsd": 9.0, "lattice_rmsd_refolded": 2.0,
             "neg_lattice_rmsd_refolded": -2.0},
            {"id": "d2", "bb_rmsd": 11.0, "lattice_rmsd_refolded": 3.0,
             "neg_lattice_rmsd_refolded": -3.0},
        ]
    ).to_csv(design_dir / "aggregate_metrics_analyze.csv", index=False)

    task = _bare_filter(design_dir)
    task.load_dataframe()
    df = task.df

    assert not np.allclose(
        df["global_rmsd"].values, df["local_rmsd"].values
    ), "global_rmsd and local_rmsd resolved to the same quantity"
    assert np.allclose(df["global_rmsd"].values, [9.0, 11.0])
    assert np.allclose(df["local_rmsd"].values, [2.0, 3.0])


def test_analyze_records_lattice_rmsd_under_its_own_key():
    """The chain-order-independent RMSD gets its own column, not ``bb_rmsd``."""
    import inspect

    from boltzgen.task.analyze import analyze

    src = inspect.getsource(analyze)
    assert 'metrics["bb_rmsd_chain_order_independent"] = rmsd' in src
    assert 'metrics["bb_rmsd"] = rmsd' not in src


def _ideal_strand_pair():
    """Two short backbones placed so their termini abut along +z.

    Chain ends are deliberately adjacent so that concatenating them lets pydssp
    infer hydrogen bonds across the junction.
    """
    rng = np.random.default_rng(0)
    coords = []
    for chain in range(2):
        for i in range(10):
            base = np.array([0.0, 3.5 * chain, 3.3 * i])
            res = np.stack(
                [
                    base + np.array([-1.2, 0.0, -0.5]),
                    base,
                    base + np.array([1.2, 0.0, 0.5]),
                    base + np.array([1.4, 0.0, 1.7]),
                ]
            )
            coords.append(res + rng.normal(scale=0.01, size=(4, 3)))
    return torch.tensor(np.array(coords), dtype=torch.float32)


def test_refolded_dssp_runs_per_chain():
    """Chain ids must partition the DSSP assignment."""
    from boltzgen.task.analyze.analyze_utils import _assign_dssp_per_chain

    bb = _ideal_strand_pair()
    chain_ids = torch.tensor([0] * 10 + [1] * 10)

    per_chain = _assign_dssp_per_chain(bb, chain_ids)
    assert per_chain.shape == (20,)

    # Assigning each chain alone must reproduce the per-chain result exactly.
    import pydssp

    for c in (0, 1):
        mask = chain_ids == c
        alone = torch.as_tensor(
            pydssp.assign(bb[mask], out_type="index"), dtype=torch.long
        )
        assert torch.equal(per_chain[mask], alone)


def test_refolded_dssp_falls_back_without_chain_ids():
    """Missing or mismatched chain ids fall back to a single assignment."""
    import pydssp

    from boltzgen.task.analyze.analyze_utils import _assign_dssp_per_chain

    bb = _ideal_strand_pair()
    expected = torch.as_tensor(pydssp.assign(bb, out_type="index"), dtype=torch.long)

    assert torch.equal(_assign_dssp_per_chain(bb, None), expected)
    # Wrong length is ignored rather than raising.
    assert torch.equal(
        _assign_dssp_per_chain(bb, torch.tensor([0, 1, 2])), expected
    )
    # A single chain is the same as no split.
    assert torch.equal(_assign_dssp_per_chain(bb, torch.zeros(20)), expected)


def test_compute_refolded_ss_metrics_accepts_chain_ids():
    from boltzgen.task.analyze.analyze_utils import compute_refolded_ss_metrics

    bb = _ideal_strand_pair()
    chain_ids = torch.tensor([0] * 10 + [1] * 10)
    out = compute_refolded_ss_metrics(bb, None, chain_ids=chain_ids)
    for key in ("loop_refolded", "helix_refolded", "sheet_refolded"):
        assert key in out
        assert 0.0 <= out[key] <= 1.0
    assert out["loop_refolded"] + out["helix_refolded"] + out["sheet_refolded"] == pytest.approx(1.0)
