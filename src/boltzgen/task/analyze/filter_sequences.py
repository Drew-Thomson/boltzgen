"""Reject implausible designed sequences before anything is folded.

The pipeline folds ``num_designs x seqs_per_backbone`` complexes and only then
applies a structural gate. For a six-chain, 20-residue assembly that is the
dominant GPU cost of a run, and it is spent partly on sequences that could have
been rejected for free: short peptides rich in glycine, proline, beta-branched
and aromatic residues do not hold the helix they were conditioned to form.

This task runs between inverse folding and folding. It reads each designed
structure, scores its sequence with :mod:`boltzgen.task.analyze.peptide_metrics`,
and moves the failures into a subdirectory so the folding dataset -- which
enumerates its inputs with a non-recursive ``iterdir()`` -- no longer sees them.
Nothing is deleted, and every design and its metrics are written to a CSV so a
rejection can always be audited or undone.

Every threshold defaults to ``None`` (disabled), so the step is inert until a
cutoff is actually requested.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import pandas as pd

from boltzgen.task.analyze.peptide_metrics import compute_peptide_metrics
from boltzgen.task.task import Task

logger = logging.getLogger(__name__)

REPORT_FILENAME = "sequence_screen.csv"


def read_design_sequences(path: Path) -> dict[str, str]:
    """One-letter sequence per polymer chain in a generated structure."""
    import gemmi

    structure = gemmi.read_structure(str(path))
    structure.setup_entities()
    sequences: dict[str, str] = {}
    for chain in structure[0]:
        seq = gemmi.one_letter_code([r.name for r in chain])
        # Ligand and metal chains come back as 'X' runs; keep polymers only.
        letters = [c for c in seq.upper() if c.isalpha() and c != "X"]
        if len(letters) >= 2:
            sequences[chain.name] = "".join(letters)
    return sequences


class FilterSequences(Task):
    """Screen designed sequences on peptide-likeness before folding.

    Parameters
    ----------
    design_dir : str
        Directory of inverse-folded structures, scanned non-recursively.
    max_helix_propensity_cost : float, optional
        Reject above this mean Pace & Scholtz cost (kcal/mol per residue), for
        chains conditioned as helix. A canonical designed helical peptide is
        near 0.25; measured designs from this pipeline average 0.45.
    max_interior_proline, max_helix_breakers : int, optional
        Caps on prolines away from the termini, and on Gly+Pro overall.
    min_hydrophobic_moment : float, optional
        Minimum Eisenberg amphipathicity at helical periodicity. A bundle needs
        a hydrophobic face; a uniformly greasy or polar sequence scores near 0.
    max_aromatic_fraction, max_gravy : float, optional
        Caps on aromatic content and overall hydropathy.
    rejected_subdir : str
        Where failures are moved, relative to ``design_dir``.
    """

    def __init__(
        self,
        design_dir: str,
        max_helix_propensity_cost: Optional[float] = None,
        max_interior_proline: Optional[int] = None,
        max_helix_breakers: Optional[int] = None,
        min_hydrophobic_moment: Optional[float] = None,
        max_aromatic_fraction: Optional[float] = None,
        max_gravy: Optional[float] = None,
        rejected_subdir: str = "rejected_sequences",
        min_surviving: int = 1,
    ) -> None:
        self.design_dir = Path(design_dir)
        self.max_helix_propensity_cost = max_helix_propensity_cost
        self.max_interior_proline = max_interior_proline
        self.max_helix_breakers = max_helix_breakers
        self.min_hydrophobic_moment = min_hydrophobic_moment
        self.max_aromatic_fraction = max_aromatic_fraction
        self.max_gravy = max_gravy
        self.rejected_subdir = rejected_subdir
        self.min_surviving = min_surviving

    @property
    def _active_thresholds(self) -> dict[str, float]:
        candidates = {
            "max_helix_propensity_cost": self.max_helix_propensity_cost,
            "max_interior_proline": self.max_interior_proline,
            "max_helix_breakers": self.max_helix_breakers,
            "min_hydrophobic_moment": self.min_hydrophobic_moment,
            "max_aromatic_fraction": self.max_aromatic_fraction,
            "max_gravy": self.max_gravy,
        }
        return {k: v for k, v in candidates.items() if v is not None}

    def _evaluate(self, metrics: dict[str, float]) -> list[str]:
        """Names of the thresholds this design violates."""
        failures: list[str] = []
        checks = (
            ("max_helix_propensity_cost", "helix_propensity_cost", "above"),
            ("max_interior_proline", "interior_proline_count", "above"),
            ("max_helix_breakers", "helix_breaker_count", "above"),
            ("min_hydrophobic_moment", "hydrophobic_moment", "below"),
            ("max_aromatic_fraction", "aromatic_fraction", "above"),
            ("max_gravy", "gravy", "above"),
        )
        for name, column, direction in checks:
            limit = getattr(self, name)
            if limit is None:
                continue
            value = metrics.get(column)
            if value is None or math.isnan(value):
                # A metric we could not compute must never reject a design.
                continue
            if direction == "above" and value > limit:
                failures.append(name)
            elif direction == "below" and value < limit:
                failures.append(name)
        return failures

    def run(self, config=None) -> None:  # noqa: ANN001, ARG002
        thresholds = self._active_thresholds
        if not thresholds:
            print(
                "Sequence screen: no thresholds configured; passing all designs through."
            )
            return

        paths = sorted(
            p
            for p in self.design_dir.iterdir()
            if p.suffix in {".cif", ".pdb"}
            and "_native.cif" not in p.name
            and "_metadata.npz" not in p.name
        )
        if not paths:
            print(
                f"Sequence screen: no designs found in {self.design_dir}; "
                "nothing to do."
            )
            return

        rows = []
        for path in paths:
            try:
                sequences = read_design_sequences(path)
            except Exception as err:  # noqa: BLE001
                print(
                    f"Sequence screen: could not read {path.name} ({err}); keeping it."
                )
                sequences = {}
            if not sequences:
                # Anything we cannot score is kept, never silently dropped.
                rows.append(
                    {
                        "id": path.stem,
                        "file": path.name,
                        "sequence": "",
                        "failed": "",
                        "passed": True,
                    }
                )
                continue
            # Chains of a symmetric assembly share a sequence; score one chain,
            # since every metric is an intensive per-residue quantity.
            seq = max(sequences.values(), key=len)
            metrics = compute_peptide_metrics(seq)
            failures = self._evaluate(metrics)
            rows.append(
                {
                    "id": path.stem,
                    "file": path.name,
                    "sequence": seq,
                    **metrics,
                    "failed": ";".join(failures),
                    "passed": not failures,
                }
            )

        report = pd.DataFrame(rows)
        n_pass = int(report["passed"].sum())

        counts = {
            name: int(report["failed"].str.contains(name, regex=False).sum())
            for name in thresholds
        }
        summary = ", ".join(f"{k}: {v}" for k, v in counts.items())
        print(
            f"Sequence screen: {n_pass}/{len(report)} designs passed "
            f"({summary} rejected; thresholds {thresholds})"
        )

        if n_pass < self.min_surviving:
            # Refusing to fold nothing is less useful than folding a weak set:
            # an empty folding step cascades into an empty run.
            print(
                f"WARNING: only {n_pass} designs passed the sequence screen "
                f"(minimum {self.min_surviving}); keeping all designs instead. "
                "Relax the thresholds, or inspect "
                f"{self.design_dir / REPORT_FILENAME}."
            )
            report["passed"] = True
            report["failed"] = ""
        else:
            rejected_dir = self.design_dir / self.rejected_subdir
            rejected_dir.mkdir(parents=True, exist_ok=True)
            for row in report.loc[~report["passed"]].itertuples():
                source = self.design_dir / row.file
                if source.exists():
                    source.rename(rejected_dir / row.file)
                # Keep companion files with their design.
                for suffix in ("_native.cif", "_metadata.npz"):
                    companion = self.design_dir / f"{row.id}{suffix}"
                    if companion.exists():
                        companion.rename(rejected_dir / companion.name)

        report.to_csv(
            self.design_dir / REPORT_FILENAME, index=False, float_format="%.5f"
        )
        logger.info(
            "Sequence screen kept %d/%d designs; report at %s",
            n_pass,
            len(report),
            self.design_dir / REPORT_FILENAME,
        )
