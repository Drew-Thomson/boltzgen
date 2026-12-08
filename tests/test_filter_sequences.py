"""Tests for pre-folding sequence triage."""

# ruff: noqa: INP001, PLR2004

import pandas as pd
import pytest

from boltzgen.task.analyze.filter_sequences import REPORT_FILENAME, FilterSequences

_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def _write_cif(path, sequence, n_chains=1):
    """Write a CA-only mmCIF, the way the pipeline's own outputs are shaped."""
    import gemmi

    structure = gemmi.Structure()
    structure.name = path.stem
    model = gemmi.Model("1")
    for c in range(n_chains):
        chain = gemmi.Chain(chr(ord("A") + c))
        for i, aa in enumerate(sequence, start=1):
            residue = gemmi.Residue()
            residue.name = _THREE[aa]
            residue.seqid = gemmi.SeqId(i, " ")
            atom = gemmi.Atom()
            atom.name = "CA"
            atom.element = gemmi.Element("C")
            atom.pos = gemmi.Position(i * 1.5, 3.0 * c, 0.0)
            atom.occ = 1.0
            atom.b_iso = 50.0
            residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    path.write_text(structure.make_mmcif_document().as_string())


# A clean designed helix and a sequence stuffed with helix breakers.
GOOD = "AEELLKKAEELLKKAEELLK"
BAD = "GPGPGPGGPPGGPPGGPPGG"


def _design_dir(tmp_path, sequences):
    d = tmp_path / "designs"
    d.mkdir()
    for name, seq in sequences.items():
        _write_cif(d / f"{name}.cif", seq)
    return d


def test_screen_is_inert_without_thresholds(tmp_path):
    d = _design_dir(tmp_path, {"good": GOOD, "bad": BAD})
    FilterSequences(design_dir=str(d)).run()
    assert len(list(d.glob("*.cif"))) == 2
    assert not (d / REPORT_FILENAME).exists()


def test_rejects_on_helix_propensity(tmp_path):
    d = _design_dir(tmp_path, {"good": GOOD, "bad": BAD})
    FilterSequences(design_dir=str(d), max_helix_propensity_cost=0.40).run()

    remaining = {p.stem for p in d.glob("*.cif")}
    assert remaining == {"good"}
    moved = {p.stem for p in (d / "rejected_sequences").glob("*.cif")}
    assert moved == {"bad"}


def test_rejected_designs_are_moved_not_deleted(tmp_path):
    d = _design_dir(tmp_path, {"good": GOOD, "bad": BAD})
    FilterSequences(design_dir=str(d), max_helix_propensity_cost=0.40).run()
    assert (d / "rejected_sequences" / "bad.cif").exists()


def test_report_records_every_design_and_reason(tmp_path):
    d = _design_dir(tmp_path, {"good": GOOD, "bad": BAD})
    FilterSequences(design_dir=str(d), max_helix_propensity_cost=0.40).run()

    report = pd.read_csv(d / REPORT_FILENAME)
    assert set(report["id"]) == {"good", "bad"}
    bad = report[report["id"] == "bad"].iloc[0]
    assert bad["passed"] is False or bad["passed"] == False  # noqa: E712
    assert "max_helix_propensity_cost" in bad["failed"]
    good = report[report["id"] == "good"].iloc[0]
    assert good["passed"]
    assert good["sequence"] == GOOD


def test_min_surviving_prevents_emptying_the_run(tmp_path):
    """An over-strict threshold must not leave folding with nothing to do."""
    d = _design_dir(tmp_path, {"a": BAD, "b": BAD})
    FilterSequences(design_dir=str(d), max_helix_propensity_cost=0.01).run()

    # Everything failed, so everything is kept.
    assert len(list(d.glob("*.cif"))) == 2
    assert not (d / "rejected_sequences").exists()
    report = pd.read_csv(d / REPORT_FILENAME)
    assert report["passed"].all()


def test_interior_proline_threshold(tmp_path):
    d = _design_dir(
        tmp_path,
        {
            "terminal": "PAAAAAAAAAAAAAAAAAAP",
            "interior": "AAAAAAAAAPPAAAAAAAAA",
        },
    )
    FilterSequences(design_dir=str(d), max_interior_proline=0).run()
    assert {p.stem for p in d.glob("*.cif")} == {"terminal"}


def test_hydrophobic_moment_threshold_is_a_minimum(tmp_path):
    d = _design_dir(
        tmp_path,
        {"amphipathic": "LKKLLKLLKKLLKLLKKLAA", "uniform": "LLLLLLLLLLLLLLLLLLLL"},
    )
    FilterSequences(design_dir=str(d), min_hydrophobic_moment=0.3).run()
    assert {p.stem for p in d.glob("*.cif")} == {"amphipathic"}


def test_unreadable_file_is_kept(tmp_path):
    d = tmp_path / "designs"
    d.mkdir()
    _write_cif(d / "good.cif", GOOD)
    (d / "broken.cif").write_text("this is not a cif")
    FilterSequences(design_dir=str(d), max_helix_propensity_cost=0.40).run()
    # A file we cannot score must never be silently dropped.
    assert (d / "broken.cif").exists()


def test_empty_directory_is_not_an_error(tmp_path):
    d = tmp_path / "designs"
    d.mkdir()
    FilterSequences(design_dir=str(d), max_helix_propensity_cost=0.40).run()
