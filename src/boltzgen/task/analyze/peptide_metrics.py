"""Sequence-level metrics for short designed peptides.

The analysis step inherited its sequence metrics from a protein-binder
pipeline: an RP-HPLC retention score, per-residue composition fractions and a
therapeutic-antibody liability regex set. None of those say whether a designed
20-mer is likely to *be* what it was asked to be.

These metrics are pure functions of the sequence, so they cost nothing to
compute and can be used to triage designs before paying for a structure
prediction.
"""

from __future__ import annotations

import math

__all__ = [
    "HELIX_PROPENSITY_COST",
    "compute_peptide_metrics",
    "gravy",
    "helix_propensity_cost",
    "hydrophobic_moment",
    "net_charge",
]

#: Pace & Scholtz (1998) experimental helix propensities, kcal/mol, relative to
#: alanine. Higher is a worse helix former.
HELIX_PROPENSITY_COST: dict[str, float] = {
    "A": 0.00, "L": 0.21, "R": 0.21, "M": 0.24, "K": 0.26,
    "Q": 0.39, "E": 0.40, "I": 0.41, "W": 0.49, "S": 0.50,
    "Y": 0.53, "F": 0.54, "H": 0.61, "V": 0.61, "N": 0.65,
    "T": 0.66, "C": 0.68, "D": 0.69, "G": 1.00, "P": 3.16,
}

#: Kyte & Doolittle hydropathy, used for GRAVY.
KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

#: Eisenberg consensus hydrophobicity, the conventional scale for the
#: hydrophobic moment.
EISENBERG: dict[str, float] = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}

AROMATIC = frozenset("FWYH")
BETA_BRANCHED = frozenset("IVT")
HELIX_BREAKERS = frozenset("GP")

#: Ideal alpha-helix rotation per residue, in degrees.
HELIX_PERIOD_DEG = 100.0


def _clean(seq: str) -> str:
    return "".join(c for c in (seq or "").strip().upper() if c in HELIX_PROPENSITY_COST)


def helix_propensity_cost(seq: str) -> float:
    """Mean Pace & Scholtz helix propensity cost, kcal/mol per residue.

    Lower is more helix-forming. A canonical de novo coiled-coil peptide scores
    around 0.25; a value near 0.45 indicates a sequence that is unlikely to hold
    a helix on its own.
    """
    s = _clean(seq)
    if not s:
        return float("nan")
    return sum(HELIX_PROPENSITY_COST[a] for a in s) / len(s)


def gravy(seq: str) -> float:
    """Grand average of hydropathy (Kyte & Doolittle). Higher is more greasy."""
    s = _clean(seq)
    if not s:
        return float("nan")
    return sum(KYTE_DOOLITTLE[a] for a in s) / len(s)


def net_charge(seq: str, ph: float = 7.0) -> float:
    """Net charge at ``ph``, from the Henderson-Hasselbalch sidechain terms.

    Termini are included, which matters at 20 residues where they are 10% of
    the ionisable groups.
    """
    s = _clean(seq)
    if not s:
        return float("nan")
    # Sidechain pKa values (Nozaki & Tanford / Thurlkill consensus).
    positive = {"K": 10.5, "R": 12.5, "H": 6.0}
    negative = {"D": 3.9, "E": 4.3, "C": 8.3, "Y": 10.1}
    charge = 0.0
    for aa in s:
        if aa in positive:
            charge += 1.0 / (1.0 + 10.0 ** (ph - positive[aa]))
        elif aa in negative:
            charge -= 1.0 / (1.0 + 10.0 ** (negative[aa] - ph))
    # N-terminal amine (pKa 9.0) and C-terminal carboxyl (pKa 2.3).
    charge += 1.0 / (1.0 + 10.0 ** (ph - 9.0))
    charge -= 1.0 / (1.0 + 10.0 ** (2.3 - ph))
    return charge


def hydrophobic_moment(seq: str, period_deg: float = HELIX_PERIOD_DEG) -> float:
    """Eisenberg hydrophobic moment per residue.

    Measures amphipathicity: how strongly hydrophobic residues segregate to one
    face when the sequence is wound at ``period_deg`` per residue. A designed
    amphipathic helix, which is what a helical bundle needs, scores high; a
    uniformly greasy or uniformly polar sequence scores near zero.
    """
    s = _clean(seq)
    if not s:
        return float("nan")
    delta = math.radians(period_deg)
    re_sum = sum(EISENBERG[a] * math.cos(delta * i) for i, a in enumerate(s))
    im_sum = sum(EISENBERG[a] * math.sin(delta * i) for i, a in enumerate(s))
    return math.hypot(re_sum, im_sum) / len(s)


def _fraction(seq: str, members: frozenset[str]) -> float:
    s = _clean(seq)
    if not s:
        return float("nan")
    return sum(1 for a in s if a in members) / len(s)


def compute_peptide_metrics(seq: str, prefix: str = "") -> dict[str, float]:
    """All sequence-level peptide metrics for one chain.

    Parameters
    ----------
    seq : str
        Single-chain one-letter sequence. Pass one chain, not a concatenation
        of an assembly: every metric here is an intensive per-residue quantity
        and the counts are only interpretable per chain.
    prefix : str, default=""
        Prepended to each key.
    """
    s = _clean(seq)
    n = len(s)
    out = {
        "helix_propensity_cost": helix_propensity_cost(s),
        "gravy": gravy(s),
        "net_charge": net_charge(s),
        "hydrophobic_moment": hydrophobic_moment(s),
        "aromatic_fraction": _fraction(s, AROMATIC),
        "beta_branched_fraction": _fraction(s, BETA_BRANCHED),
        "helix_breaker_count": float(sum(1 for a in s if a in HELIX_BREAKERS)),
        "proline_count": float(s.count("P")),
        "glycine_count": float(s.count("G")),
        "sequence_length": float(n),
    }
    # An interior proline is far more destructive to a helix than one at a
    # terminus, where it is common and often stabilising.
    out["interior_proline_count"] = float(s[1:-1].count("P")) if n > 2 else 0.0
    return {f"{prefix}{k}": v for k, v in out.items()}
