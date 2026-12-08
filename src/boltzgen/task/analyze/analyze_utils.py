import io
import math
import warnings
from pathlib import Path
import random
from typing import List
import subprocess
import re
import biotite
import hydride
from sklearn.cluster import DBSCAN
from Bio import PDB
from biotite import structure
from Bio.Seq import Seq


from matplotlib import pyplot as plt
import matplotlib as mpl

mpl.rcParams["figure.max_open_warning"] = 100

from Bio import Align

from boltzgen.data.rmsd_computation import get_true_coordinates
from boltzgen.model.loss.diffusion import weighted_rigid_align
from boltzgen.task.predict.data_from_generated import collate

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from boltzgen.data import const
from boltzgen.data.data import Structure, biotite_array_from_feat
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.model.loss.validation import factored_lddt_loss, compute_subset_rmsd

from biotite.structure.sasa import sasa
from biotite.structure.info import vdw_radius_single, vdw_radius_protor
import biotite.structure.io.pdbx as pdbx
import biotite.structure.io.pdb as pdbio

TARGET_ID_RE = re.compile(
    r"^(?:(?:sample\d+_|batch\d+_|rank\d+_)+)?([^_]+)(?:_[^_]+)*?(?:_(?:gen))*$"
)


def _load_stack(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        cif_file = pdbx.CIFFile.read(str(path))
        stack = pdbx.get_structure(cif_file, use_author_fields=False)
    elif suffix in {".pdb", ".ent"}:
        pdb_file = pdbio.PDBFile.read(str(path))
        stack = pdbio.get_structure(pdb_file, model=None)
    else:
        raise ValueError(f"Unsupported structure file extension: {suffix}")

    return stack


def compute_rmsd(atom_coords: torch.Tensor, pred_atom_coords: torch.Tensor):
    rmsd, _ = compute_subset_rmsd(
        atom_coords,
        pred_atom_coords,
        atom_mask=torch.ones_like(atom_coords[..., 0]),
        align_weights=torch.ones_like(atom_coords[..., 0]),
        subset_mask=torch.ones_like(atom_coords[..., 0]),
        multiplicity=1,
    )
    return rmsd


def make_histogram(
    df,
    column_name: str,
):
    data = df[column_name].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(data, bins=50, alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.axvline(data.mean(), color="red", linestyle="dashed", linewidth=1)

    ax.set_title(
        f"{column_name.replace('_', ' ').capitalize()} Distribution", fontsize=12
    )
    ax.set_xlabel(column_name.replace("_", " "), fontsize=10)
    ax.set_ylabel("Count", fontsize=10)

    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.tick_params(axis="both", which="major", labelsize=8)

    plt.tight_layout()
    return fig


def get_best_folding_sample(folded):
    """Select the best fold sample using confidence keys available in the archive.

    Prediction archives may come from different Boltz-2/BoltzGen versions and
    can expose ``design_iptm``/``ptm`` instead of the older
    ``design_to_target_iptm``/``design_ptm`` pair.
    """
    n_samples = len(folded["coords"])

    def sample_metric(candidates):
        fallback = None
        for key in candidates:
            if key not in folded:
                continue
            values = np.asarray(folded[key], dtype=float)
            if values.ndim == 0:
                vec = np.full(n_samples, float(values))
            elif values.shape[0] == n_samples:
                if values.ndim > 1:
                    values = values.reshape(n_samples, -1).mean(axis=1)
                vec = values
            else:
                continue
            finite = vec[np.isfinite(vec)]
            if finite.size > 0 and float(np.max(np.abs(finite))) > 1e-6:
                return vec
            if fallback is None:
                fallback = vec
        return fallback

    interface_confidence = sample_metric(
        ("design_to_target_iptm", "design_iptm", "protein_iptm", "iptm")
    )
    fold_confidence = sample_metric(("design_ptm", "ptm", "target_ptm"))
    if interface_confidence is None and fold_confidence is None:
        confidence = np.zeros(n_samples, dtype=float)
    elif interface_confidence is None:
        confidence = fold_confidence
    elif fold_confidence is None:
        confidence = interface_confidence
    else:
        confidence = 0.8 * interface_confidence + 0.2 * fold_confidence
    confidence = np.where(np.isfinite(confidence), confidence, -np.inf)
    best_idx = int(np.argmax(confidence))

    best_sample = {}
    for k in const.eval_keys_confidence:
        if k in folded:
            val = np.asarray(folded[k])
            best_sample[k] = val.item() if val.ndim == 0 else folded[k][best_idx]
    best_sample["coords"] = folded["coords"][best_idx]
    return best_sample


def get_fold_metrics(
    feat,
    folded,
    compute_lddts=True,
    prefix="",
):
    batch = collate([feat])
    diffusion_samples = batch["coords"].shape[0]
    best_sample = get_best_folding_sample(folded)

    # Compute RMSDs
    rmsd_out = get_true_coordinates(
        batch=batch,
        out={"sample_atom_coords": torch.from_numpy(best_sample["coords"])},
        diffusion_samples=1,
        symmetry_correction=False,
        protein_lig_rmsd=True,
    )
    true_coords_resolved_mask = rmsd_out["true_coords_resolved_mask"]

    # Add to metrics dictionary
    metrics = {}
    metrics["rmsd"] = rmsd_out.get("rmsd").item()
    metrics["rmsd_design"] = rmsd_out.get("rmsd_design").item()
    metrics["rmsd_target"] = rmsd_out.get("rmsd_target").item()
    metrics["rmsd_design_target"] = rmsd_out.get("rmsd_design_target").item()
    metrics["target_aligned_rmsd_design"] = rmsd_out.get(
        "target_aligned_rmsd_design"
    ).item()
    metrics["rmsd<2.5"] = bool(metrics["rmsd"] <= 2.5)
    metrics["target_aligned<2.5"] = bool(metrics["target_aligned_rmsd_design"] <= 2.5)
    metrics["designability_rmsd_2"] = bool(metrics["rmsd_design"] <= 2.0)
    metrics["designability_rmsd_4"] = bool(metrics["rmsd_design"] <= 4.0)

    # Comput LDDTs
    if compute_lddts:
        all_lddt_dict, _ = factored_lddt_loss(
            feats=batch,
            atom_mask=true_coords_resolved_mask,
            true_atom_coords=batch["coords"],
            pred_atom_coords=torch.from_numpy(best_sample["coords"]),
            multiplicity=diffusion_samples,
            exclude_ions=False,
        )
        metrics.update({f"lddt_{k}": v.max().item() for k, v in all_lddt_dict.items()})
        metrics["designability_lddt_60"] = bool(metrics["lddt_intra_design"] >= 0.6)
        metrics["designability_lddt_65"] = bool(metrics["lddt_intra_design"] >= 0.65)
        metrics["designability_lddt_70"] = bool(metrics["lddt_intra_design"] >= 0.7)
        metrics["designability_lddt_75"] = bool(metrics["lddt_intra_design"] >= 0.75)
        metrics["designability_lddt_80"] = bool(metrics["lddt_intra_design"] >= 0.8)
        metrics["designability_lddt_85"] = bool(metrics["lddt_intra_design"] >= 0.85)
        metrics["designability_lddt_90"] = bool(metrics["lddt_intra_design"] >= 0.9)

    # metrics without prefix (backbone only is the same as all atom)
    # TODO: remove the "if k in best_sample"
    confs = {k: best_sample[k] for k in const.eval_keys_confidence if k in best_sample}
    if "min_interaction_pae" in confs:
        for threshold in (1.5, 2, 2.5, 3, 4, 5):
            confs[f"min_interaction_pae<{threshold:g}"] = bool(
                confs["min_interaction_pae"] <= threshold
            )
    if "design_ptm" in confs:
        for threshold in (0.8, 0.75):
            confs[f"design_ptm>{int(threshold * 100)}"] = bool(
                confs["design_ptm"] >= threshold
            )
    if "design_iptm" in confs:
        for threshold in (0.8, 0.7, 0.6, 0.5):
            confs[f"design_iptm>{int(threshold * 100)}"] = bool(
                confs["design_iptm"] >= threshold
            )

    prefixed_metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
    prefixed_metrics.update(confs)
    return prefixed_metrics


def heteromer_counter_screen_contrasts(
    heteromer_metrics: dict[str, float],
    homomer_a_metrics: dict[str, float],
    homomer_b_metrics: dict[str, float],
) -> dict[str, float]:
    """Return higher-is-better heteromer advantages over the stronger homomer."""
    metric_names = ("complex_plddt", "design_iptm", "protein_iptm")
    result: dict[str, float] = {}
    for name in metric_names:
        values = (
            heteromer_metrics.get(name),
            homomer_a_metrics.get(name),
            homomer_b_metrics.get(name),
        )
        if any(value is None for value in values):
            continue
        heteromer, homomer_a, homomer_b = (float(value) for value in values)
        result[f"heteromer_{name}"] = heteromer
        result[f"homomer_a_{name}"] = homomer_a
        result[f"homomer_b_{name}"] = homomer_b
        result[f"delta_{name}_vs_homomer_max"] = heteromer - max(
            homomer_a, homomer_b
        )

    for prefix, values in (
        ("heteromer", heteromer_metrics),
        ("homomer_a", homomer_a_metrics),
        ("homomer_b", homomer_b_metrics),
    ):
        if values.get("min_interaction_pae") is not None:
            result[f"{prefix}_min_interaction_pae"] = float(
                values["min_interaction_pae"]
            )
    if all(
        values.get("min_interaction_pae") is not None
        for values in (heteromer_metrics, homomer_a_metrics, homomer_b_metrics)
    ):
        # Negative sign makes a reduction in PAE a positive (better) advantage.
        result["delta_neg_min_interaction_pae_vs_homomer_max"] = min(
            float(homomer_a_metrics["min_interaction_pae"]),
            float(homomer_b_metrics["min_interaction_pae"]),
        ) - float(heteromer_metrics["min_interaction_pae"])
    return result


def count_noncovalents(feat):
    metrics = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        biotite_array = biotite_array_from_feat(feat)
        biotite_array, _ = hydride.add_hydrogen(biotite_array)
        hbond = biotite.structure.hbond(biotite_array)
    donor_idxs, acceptor_idxs = hbond[:, 0], hbond[:, 2]
    donor_design_hbonds = int(
        (
            biotite_array.is_design[donor_idxs]
            & ~biotite_array.is_chain_design[acceptor_idxs]
        ).sum()
    )
    acceptor_design_hbonds = int(
        (
            ~biotite_array.is_chain_design[donor_idxs]
            & biotite_array.is_design[acceptor_idxs]
        ).sum()
    )
    metrics["plip_hbonds"] = donor_design_hbonds + acceptor_design_hbonds

    # saltbridges
    pos_atoms = biotite_array[biotite_array.charge > 0]
    neg_atoms = biotite_array[biotite_array.charge < 0]
    if len(neg_atoms) > 0 and len(pos_atoms) > 0:
        pos_neg_distances = torch.cdist(
            torch.as_tensor(pos_atoms.coord), torch.as_tensor(neg_atoms.coord)
        )
        pos_idxs, neg_idxs = torch.where(
            (pos_neg_distances > 0.5) & (pos_neg_distances < 5.5)
        )
        # only keep the ones between design and non design
        pos_design_sb = int(
            (pos_atoms.is_design[pos_idxs] & ~neg_atoms.is_chain_design[neg_idxs]).sum()
        )
        neg_design_sb = int(
            (~pos_atoms.is_chain_design[pos_idxs] & neg_atoms.is_design[neg_idxs]).sum()
        )
        metrics["plip_saltbridge"] = pos_design_sb + neg_design_sb
    else:
        metrics["plip_saltbridge"] = 0
    return metrics


def tm_score(coords1, coords2):
    num_atoms1 = coords1.shape[0]
    num_atoms2 = coords2.shape[0]

    atom_array1 = structure.AtomArray(num_atoms1)
    atom_array1.coord = coords1.numpy()
    atom_array1.element = np.array(["C"] * num_atoms1)
    atom_array1.atom_name = np.array(["CA"] * num_atoms1)
    atom_array1.res_name = np.array(["ALA"] * num_atoms1)
    atom_array1.chain_id = np.array(["A"] * num_atoms1)
    atom_array1.res_id = np.arange(1, num_atoms1 + 1)

    atom_array2 = structure.AtomArray(num_atoms2)
    atom_array2.coord = coords2.numpy()
    atom_array2.element = np.array(["C"] * num_atoms2)
    atom_array2.atom_name = np.array(["CA"] * num_atoms2)
    atom_array2.res_name = np.array(["ALA"] * num_atoms2)
    atom_array2.chain_id = np.array(["A"] * num_atoms2)
    atom_array2.res_id = np.arange(1, num_atoms2 + 1)

    try:
        # This fails with a value error if the structures are too dissimilar. In that event, we return 0 as the TM-Score
        aligned, transform, fixed_indices, mobile_indices = (
            structure.superimpose_structural_homologs(
                atom_array1, atom_array2, max_iterations=25
            )
        )
        tm_align_fixed = structure.tm_score(
            atom_array1,
            aligned,
            fixed_indices,
            mobile_indices,
        )
    except:
        tm_align_fixed = 0

    tm_score_rmsd_aligned = 0
    if num_atoms1 == num_atoms2:
        coords1 = weighted_rigid_align(
            coords1.float()[None],
            coords2.float()[None],
            weights=torch.ones(len(coords1)).float()[None],
            mask=torch.ones(len(coords2))[None],
        ).squeeze()

        atom_array1 = structure.AtomArray(num_atoms1)
        atom_array1.coord = coords1.numpy()
        atom_array1.element = np.array(["C"] * num_atoms1)
        atom_array1.atom_name = np.array(["CA"] * num_atoms1)
        atom_array1.res_name = np.array(["ALA"] * num_atoms1)
        atom_array1.chain_id = np.array(["A"] * num_atoms1)
        atom_array1.res_id = np.arange(1, num_atoms1 + 1)

        atom_array2 = structure.AtomArray(num_atoms2)
        atom_array2.coord = coords2.numpy()
        atom_array2.element = np.array(["C"] * num_atoms2)
        atom_array2.atom_name = np.array(["CA"] * num_atoms2)
        atom_array2.res_name = np.array(["ALA"] * num_atoms2)
        atom_array2.chain_id = np.array(["A"] * num_atoms2)
        atom_array2.res_id = np.arange(1, num_atoms2 + 1)
        try:
            _, _, fixed_indices, mobile_indices = (
                structure.superimpose_structural_homologs(
                    atom_array1, atom_array2, max_iterations=25
                )
            )
            tm_score_rmsd_aligned = structure.tm_score(
                atom_array1,
                atom_array2,
                fixed_indices,
                mobile_indices,
            )
        except:
            pass

    return tm_score_rmsd_aligned, tm_align_fixed


def vendi_from_sim(mat):
    mat = mat + mat.T
    np.fill_diagonal(mat, 1.0)
    eigvals, _ = np.linalg.eigh(mat / len(mat))
    eigvals = np.clip(eigvals, 0.0, None)
    return np.exp(np.nansum(-(eigvals * np.log(eigvals))))


def vendi_scores(
    all_ca_coords: List[np.ndarray],
    all_metrics: list = None,
    fold_metrics: bool = False,
    diversity_subset: int = None,
    compute_lddts: bool = True,
    compute_iptms: bool = True,
    compute_min_int_paes: bool = True,
    backbone_fold_metrics: bool = False,
    allatom_fold_metrics: bool = True,
) -> float:
    if fold_metrics or diversity_subset is not None:
        assert all_metrics is not None
    if all_metrics is not None:
        assert len(all_ca_coords) == len(all_metrics)
    if diversity_subset is not None and diversity_subset < len(all_ca_coords):
        indices = random.sample(range(len(all_ca_coords)), diversity_subset)
        all_metrics = [all_metrics[i] for i in indices]
        all_ca_coords = [all_ca_coords[i] for i in indices]
    N = len(all_ca_coords)
    tm = np.zeros((N, N), dtype=np.float32)
    tm_fixed = np.zeros((N, N), dtype=np.float32)

    for i in tqdm(range(N), desc="Computing structure diversity."):
        for j in range(i + 1, N):
            tm_score_rmsd_aligned, tm_fixeds = tm_score(
                all_ca_coords[i], all_ca_coords[j]
            )
            tm[i, j] = tm_score_rmsd_aligned
            tm_fixed[i, j] = tm_fixeds

    scores = {
        "vendi_tm_fixed": vendi_from_sim(tm_fixed),
        "vendi_tm_align": vendi_from_sim(tm),
    }
    prefixes = []
    if allatom_fold_metrics:
        prefixes.append("")
    if backbone_fold_metrics:
        prefixes.append("bb_")
    for prefix in prefixes:
        mask_2 = np.array([m[f"{prefix}designability_rmsd_2"] for m in all_metrics])
        mask_4 = np.array([m[f"{prefix}designability_rmsd_4"] for m in all_metrics])
        mask_25 = np.array([m[f"{prefix}rmsd<2.5"] for m in all_metrics])
        mask_target_25 = np.array(
            [m[f"{prefix}target_aligned<2.5"] for m in all_metrics]
        )
        scores.update(
            {
                f"vendi_tm_{prefix}rmsd<2.5": vendi_from_sim(
                    tm_fixed[mask_25][:, mask_25]
                )
                if np.sum(mask_25) > 0
                else 0.0,
                f"vendi_tm_{prefix}rmsd_2": vendi_from_sim(tm_fixed[mask_2][:, mask_2])
                if np.sum(mask_2) > 0
                else 0.0,
                f"vendi_tm_{prefix}rmsd_4": vendi_from_sim(tm_fixed[mask_4][:, mask_4])
                if np.sum(mask_4) > 0
                else 0.0,
                f"vendi_tm_{prefix}target_aligned_rmsd<2.5": vendi_from_sim(
                    tm_fixed[mask_target_25][:, mask_target_25]
                )
                if np.sum(mask_target_25) > 0
                else 0.0,
            }
        )

        if compute_lddts:
            mask_60 = np.array(
                [m[f"{prefix}designability_lddt_60"] for m in all_metrics]
            )
            mask_65 = np.array(
                [m[f"{prefix}designability_lddt_65"] for m in all_metrics]
            )
            mask_70 = np.array(
                [m[f"{prefix}designability_lddt_70"] for m in all_metrics]
            )
            mask_75 = np.array(
                [m[f"{prefix}designability_lddt_75"] for m in all_metrics]
            )
            mask_80 = np.array(
                [m[f"{prefix}designability_lddt_80"] for m in all_metrics]
            )
            mask_85 = np.array(
                [m[f"{prefix}designability_lddt_85"] for m in all_metrics]
            )
            mask_90 = np.array(
                [m[f"{prefix}designability_lddt_90"] for m in all_metrics]
            )
            scores.update(
                {
                    f"vendi_tm_{prefix}lddt_60": vendi_from_sim(
                        tm_fixed[mask_60][:, mask_60]
                    )
                    if np.sum(mask_60) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}lddt_65": vendi_from_sim(
                        tm_fixed[mask_65][:, mask_65]
                    )
                    if np.sum(mask_65) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}lddt_70": vendi_from_sim(
                        tm_fixed[mask_70][:, mask_70]
                    )
                    if np.sum(mask_70) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}lddt_75": vendi_from_sim(
                        tm_fixed[mask_75][:, mask_75]
                    )
                    if np.sum(mask_75) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}lddt_80": vendi_from_sim(
                        tm_fixed[mask_80][:, mask_80]
                    )
                    if np.sum(mask_80) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}lddt_85": vendi_from_sim(
                        tm_fixed[mask_85][:, mask_85]
                    )
                    if np.sum(mask_85) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}lddt_90": vendi_from_sim(
                        tm_fixed[mask_90][:, mask_90]
                    )
                    if np.sum(mask_90) > 0
                    else 0.0,
                }
            )
        if compute_iptms:
            mask_80 = np.array([m[f"design_iptm>80"] for m in all_metrics])
            mask_70 = np.array([m[f"design_iptm>70"] for m in all_metrics])
            mask_60 = np.array([m[f"design_iptm>60"] for m in all_metrics])
            mask_50 = np.array([m[f"design_iptm>50"] for m in all_metrics])
            scores.update(
                {
                    f"vendi_tm_{prefix}design_iptm_80": vendi_from_sim(
                        tm_fixed[mask_80][:, mask_80]
                    )
                    if np.sum(mask_80) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}design_iptm_70": vendi_from_sim(
                        tm_fixed[mask_70][:, mask_70]
                    )
                    if np.sum(mask_70) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}design_iptm_60": vendi_from_sim(
                        tm_fixed[mask_60][:, mask_60]
                    )
                    if np.sum(mask_60) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}design_iptm_50": vendi_from_sim(
                        tm_fixed[mask_50][:, mask_50]
                    )
                    if np.sum(mask_50) > 0
                    else 0.0,
                }
            )
        if compute_min_int_paes:
            mask_15 = np.array([m[f"min_interaction_pae<1.5"] for m in all_metrics])
            mask_2 = np.array([m[f"min_interaction_pae<2"] for m in all_metrics])
            mask_25 = np.array([m[f"min_interaction_pae<2.5"] for m in all_metrics])
            mask_3 = np.array([m[f"min_interaction_pae<3"] for m in all_metrics])
            mask_4 = np.array([m[f"min_interaction_pae<4"] for m in all_metrics])
            mask_5 = np.array([m[f"min_interaction_pae<5"] for m in all_metrics])
            scores.update(
                {
                    f"vendi_tm_{prefix}min_interaction_pae_1.5": vendi_from_sim(
                        tm_fixed[mask_15][:, mask_15]
                    )
                    if np.sum(mask_15) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}min_interaction_pae_2": vendi_from_sim(
                        tm_fixed[mask_2][:, mask_2]
                    )
                    if np.sum(mask_2) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}min_interaction_pae_2.5": vendi_from_sim(
                        tm_fixed[mask_25][:, mask_25]
                    )
                    if np.sum(mask_25) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}min_interaction_pae_3": vendi_from_sim(
                        tm_fixed[mask_3][:, mask_3]
                    )
                    if np.sum(mask_3) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}min_interaction_pae_4": vendi_from_sim(
                        tm_fixed[mask_4][:, mask_4]
                    )
                    if np.sum(mask_4) > 0
                    else 0.0,
                    f"vendi_tm_{prefix}min_interaction_pae_5": vendi_from_sim(
                        tm_fixed[mask_5][:, mask_5]
                    )
                    if np.sum(mask_5) > 0
                    else 0.0,
                }
            )

    return scores


def vendi_sequences(all_seqs: List[np.ndarray], diversity_subset: int = None) -> float:
    if diversity_subset is not None and diversity_subset < len(all_seqs):
        all_seqs = random.sample(all_seqs, diversity_subset)

    N = len(all_seqs)
    sims = np.zeros((N, N), dtype=np.float32)
    aligner = Align.PairwiseAligner()
    for i in tqdm(range(N), desc="Computing sequence diversity."):
        for j in range(i + 1, N):
            seq1 = Seq(all_seqs[i])
            seq2 = Seq(all_seqs[j])
            alignments = aligner.align(seq1, seq2)

            similarity = alignments[0].score / max(len(seq1), len(seq2))
            sims[i, j] = similarity

    return {
        "vendi_seq_sim": vendi_from_sim(sims),
    }


def compute_novelty_foldseek(
    indir: Path,
    outdir: Path,
    reference_db: Path,
    files: List[str],
    foldseek_binary: str = "/data/rbg/users/hstark/foldseek/bin/foldseek",
) -> pd.DataFrame:
    if len(files) == 0:
        return np.nan

    aln_tsv = outdir / "aln.tsv"
    tmp_dir = outdir / "tmp"

    cmd = [
        foldseek_binary,
        "easy-search",
        str(indir),
        str(reference_db),
        str(aln_tsv),
        str(tmp_dir),
        "--format-output",
        "query,target,alntmscore,qtmscore,ttmscore",
        "--alignment-type",
        "1",
        "--exhaustive-search",
        "1",
    ]

    subprocess.run(cmd, check=True)

    df = pd.read_csv(
        aln_tsv,
        sep="\t",
        names=["query", "target", "alntmscore", "qtmscore", "ttmscore"],
    )
    df["tmscore"] = (df["qtmscore"] + df["ttmscore"]) / 2
    df = df.groupby("query").max().reset_index()
    queries = [Path(f).stem for f in files]
    df = df.set_index("query").reindex(queries, fill_value=0.0).reset_index()
    df_novelty = df[["query", "tmscore"]].rename(columns={"tmscore": "novelty"})
    return df_novelty


def _radius(res_name: str, atom_name: str, element: str) -> float:
    """
    ProtOr radius with element fallback.
    """
    try:
        r = vdw_radius_protor(res_name, atom_name)
        if r is not None:
            return r
    except KeyError:
        pass
    r = vdw_radius_single(element)
    return r if r is not None else 1.8


def compute_sasa(structure_path):
    HYDROPHOBIC_RESIDUES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "PRO", "TRP"}
    atoms = _load_stack(structure_path)[0]
    res_names = [
        bytes(r).decode() if isinstance(r, bytes) else str(r) for r in atoms.res_name
    ]
    atom_names = [
        bytes(a).decode() if isinstance(a, bytes) else str(a) for a in atoms.atom_name
    ]
    elements = [
        bytes(e).decode() if isinstance(e, bytes) else str(e) for e in atoms.element
    ]

    radii = np.array(
        [
            _radius(rn.strip(), an.strip(), el)
            for rn, an, el in zip(res_names, atom_names, elements)
        ],
        dtype=float,
    )
    atom_sasa = sasa(atoms, probe_radius=1.4, point_number=960, vdw_radii=radii, ignore_ions=False)
    mask = (
        np.array([rn.strip() in HYDROPHOBIC_RESIDUES for rn in res_names])
        & np.char.startswith(atom_names, "C")
        & (atom_sasa > 0)
    )

    return atoms.coord[mask], atom_sasa[mask]


def largest_hydrophobic_patch_area(cif_path, distance_cutoff=6.0):
    result = compute_sasa(cif_path)
    if result is None or result[0].size == 0:
        return np.nan

    coords, sasa_vals = result
    if len(coords) == 0:
        return 0.0
    clustering = DBSCAN(eps=distance_cutoff, min_samples=1).fit(coords)
    labels = clustering.labels_

    max_patch_area = 0.0
    for label in np.unique(labels):
        area = sasa_vals[labels == label].sum()
        max_patch_area = max(max_patch_area, area)

    return max_patch_area


def get_delta_sasa(
    path,
    atom_target_mask,                
    atom_design_mask,           
):
    if not atom_target_mask.any():
        return 0.0, 0.0, 0.0, 0

    stack = _load_stack(path)
    atoms = stack[0]

    res = [
        r.decode().strip() if isinstance(r, bytes) else str(r).strip()
        for r in atoms.res_name
    ]
    atm = [
        a.decode().strip() if isinstance(a, bytes) else str(a).strip()
        for a in atoms.atom_name
    ]
    elem = [e.decode() if isinstance(e, bytes) else str(e) for e in atoms.element]

    radii = np.array(
        [_radius(rn, an, el) for rn, an, el in zip(res, atm, elem)], dtype=float
    )

    
    bound_mask = atom_design_mask | atom_target_mask
    atoms_bound = atoms[bound_mask]
    radii_bound = radii[bound_mask]

    area_bound = sasa(
        atoms_bound,
        probe_radius=1.4,
        point_number=960,
        vdw_radii=radii_bound,
        ignore_ions=False
    )
    
    target_in_bound = atom_target_mask[bound_mask]
    target_bound    = area_bound[target_in_bound].sum()
    
    

    target_atoms = atoms[atom_target_mask]
    target_res = [r for r, m in zip(res, atom_target_mask) if m]
    target_atm = [a for a, m in zip(atm, atom_target_mask) if m]
    target_elem = [e for e, m in zip(elem, atom_target_mask) if m]

    radii_lig = np.array(
        [_radius(rn, an, el) for rn, an, el in zip(target_res, target_atm, target_elem)],
        dtype=float,
    )
    target_area = sasa(
        target_atoms,
        probe_radius=1.4,
        point_number=960,
        vdw_radii=radii_lig,
        ignore_ions=False
    )
    delta = target_area.sum() - target_bound
    
    # Compute ligand coordination contacts
    target_coords = atoms.coord[atom_target_mask]
    design_coords = atoms.coord[atom_design_mask]
    design_elems = [e for e, m in zip(elem, atom_design_mask) if m]
    contacts = 0
    if len(target_coords) > 0 and len(design_coords) > 0:
        import scipy.spatial
        dist = scipy.spatial.distance.cdist(target_coords, design_coords)
        close_mask = dist <= 3.0
        for j in range(len(design_elems)):
            if close_mask[:, j].any() and design_elems[j].upper() in ["O", "N", "S"]:
                contacts += 1
    
    return delta, target_area.sum(), target_bound, contacts


_STANDARD_AMINO_ACIDS: set[str] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "SEC", "PYL",
}


def compute_ligand_metrics(
    cif_path: Path | str,
    coord_shell_radius: float = 2.8,
    clash_threshold: float = 3.5,
) -> dict[str, float]:
    r"""Compute ligand geometry, clash, and coordination confidence metrics.

    Evaluates:
    - Minimum distance across distinct ligand molecules/ions:
      $$d_{\min} = \min_{i, j:\, \text{res}_i \ne \text{res}_j}
      \|\mathbf{x}_i - \mathbf{x}_j\|_2$$
    - Inter-ligand clashes:
      $$N_{\text{clash}} = \sum_{i < j:\, \text{res}_i \ne \text{res}_j}
      \mathbb{I}[\|\mathbf{x}_i - \mathbf{x}_j\|_2 < d_{\text{clash}}]$$
    - Coordination to protein heteroatoms (N, O, S):
      $$C_i = \sum_{j \in \text{prot},\, e_j \in \{N, O, S\}}
      \mathbb{I}[\|\mathbf{x}_i^{\text{lig}} -
      \mathbf{x}_j^{\text{prot}}\|_2 \le r_{\text{coord}}]$$

    Parameters
    ----------
    cif_path : Path | str
        Path to refolded MMCIF structure.
    coord_shell_radius : float, default=2.8
        Maximum distance in Angstroms to consider a protein N, O, or S atom
        coordinated to a ligand/metal center.
    clash_threshold : float, default=3.5
        Distance cutoff in Angstroms below which two distinct ligand
        molecules/ions are considered colliding/clashing.

    Returns
    -------
    dict[str, float]
        Dictionary containing:
        - ``min_ligand_distance``: Minimum inter-residue ligand distance in
          Angstroms (NaN if <= 1 ligand).
        - ``num_ligand_clashes``: Count of ligand-ligand pairs with
          distance < clash_threshold.
        - ``neg_num_ligand_clashes``: Negated count of ligand clashes.
        - ``ligand_clash_penalty``: Penalty score max(0, clash_threshold - min_dist).
        - ``mean_ligand_plddt``: Mean pLDDT (b-factor) across all ligand atoms.
        - ``min_ligand_plddt``: Minimum pLDDT across all ligand atoms.
        - ``mean_ligand_coordination``: Average count of coordinating N/O/S
          atoms within coord_shell_radius.
        - ``min_ligand_coordination``: Minimum coordination count across all
          ligand atoms.
    """
    path = Path(cif_path)
    if not path.exists():
        return {}

    try:
        import gemmi

        st = gemmi.read_structure(str(path))
    except (OSError, RuntimeError, ValueError) as exc:
        warnings.warn(
            f"Failed to read MMCIF structure at {path} for ligand metrics: {exc}",
            stacklevel=2,
        )
        return {}

    lig_coords_list: list[list[float]] = []
    lig_plddts_list: list[float] = []
    lig_res_keys_list: list[str] = []
    prot_coords_list: list[list[float]] = []
    prot_elems_list: list[str] = []

    for model in st:
        for chain in model:
            for res in chain:
                res_name = res.name.strip().upper()
                if res_name in _STANDARD_AMINO_ACIDS:
                    for atom in res:
                        prot_coords_list.append([atom.pos.x, atom.pos.y, atom.pos.z])
                        prot_elems_list.append(atom.element.name.strip().upper())
                else:
                    # Non-polymer / ligand residue
                    res_key = f"{chain.name}_{res.seqid.num}_{res_name}"
                    for atom in res:
                        lig_coords_list.append([atom.pos.x, atom.pos.y, atom.pos.z])
                        lig_plddts_list.append(atom.b_iso)
                        lig_res_keys_list.append(res_key)
        break  # Evaluate first model only

    num_lig = len(lig_coords_list)
    if num_lig == 0:
        return {}

    lig_coords = np.array(lig_coords_list, dtype=np.float32)
    lig_plddts = np.array(lig_plddts_list, dtype=np.float32)
    lig_res_keys = np.array(lig_res_keys_list)
    if prot_coords_list:
        prot_coords = np.array(prot_coords_list, dtype=np.float32)
    else:
        prot_coords = np.empty((0, 3), dtype=np.float32)

    # 1. Inter-ligand distance and clash detection
    if num_lig > 1:
        dists = np.linalg.norm(
            lig_coords[:, None, :] - lig_coords[None, :, :], axis=-1
        )
        diff_res_mask = lig_res_keys[:, None] != lig_res_keys[None, :]
        if diff_res_mask.any():
            inter_dists = dists[diff_res_mask]
            min_dist = float(inter_dists.min())
            clashes = int((inter_dists < clash_threshold).sum() // 2)
            clash_pen = float(max(0.0, clash_threshold - min_dist))
        else:
            min_dist = float("nan")
            clashes = 0
            clash_pen = 0.0
    else:
        min_dist = float("nan")
        clashes = 0
        clash_pen = 0.0

    # 2. Ligand coordination contacts to protein heteroatoms (N, O, S)
    coord_counts: list[int] = []
    if len(prot_coords) > 0 and num_lig > 0:
        prot_dists = np.linalg.norm(
            lig_coords[:, None, :] - prot_coords[None, :, :], axis=-1
        )
        coord_atoms_mask = np.isin(prot_elems_list, ("N", "O", "S"))
        for i in range(num_lig):
            within_shell = (prot_dists[i] <= coord_shell_radius) & coord_atoms_mask
            coord_counts.append(int(within_shell.sum()))
    else:
        coord_counts = [0] * num_lig

    return {
        "min_ligand_distance": min_dist,
        "num_ligand_clashes": float(clashes),
        "neg_num_ligand_clashes": float(-clashes),
        "ligand_clash_penalty": clash_pen,
        "mean_ligand_plddt": float(np.mean(lig_plddts)),
        "min_ligand_plddt": float(np.min(lig_plddts)),
        "mean_ligand_coordination": float(np.mean(coord_counts)),
        "min_ligand_coordination": float(np.min(coord_counts)),
    }


def _unit(v: list[float] | np.ndarray) -> np.ndarray:
    """Return ``v / ||v||`` for a vector of shape ``(3,)``."""
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _ring(n: int, z: float = 0.0, phase_deg: float = 0.0) -> list[np.ndarray]:
    """Unit-normalised vertices of an ``n``-gon at height ``z`` (each shape ``(3,)``)."""
    phis = np.deg2rad(phase_deg) + 2.0 * np.pi * np.arange(n) / n
    return [_unit([np.cos(p), np.sin(p), z]) for p in phis]


def _build_ideal_polyhedra() -> dict[int, list[np.ndarray]]:
    """Ideal coordination polyhedra keyed by coordination number.

    Returns
    -------
    dict[int, list[np.ndarray]]
        For each coordination number ``k`` (2-10), a list of sorted pairwise
        vertex-angle vectors (degrees, shape ``(k*(k-1)/2,)``). Besides the
        complete polyhedra, every single-vertex-deleted variant of the
        ``k+1`` polyhedra is included (seesaw, square pyramid, ...).
    """
    z = np.array([0.0, 0.0, 1.0])
    full: list[list[np.ndarray]] = [
        [np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])],  # linear
        _ring(3),  # trigonal planar
        [_unit(v) for v in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])],  # tetra
        _ring(4),  # square planar
        [z, -z, *_ring(3)],  # trigonal bipyramid
        [z, *_ring(4, z=np.cos(np.deg2rad(104)) / np.sin(np.deg2rad(104)))],  # sq. pyramid
        [z, -z, *_ring(4)],  # octahedron
        _ring(3, 0.7) + _ring(3, -0.7),  # trigonal prism
        [z, -z, *_ring(5)],  # pentagonal bipyramid
        _ring(4, 0.6) + _ring(4, -0.6, 45.0),  # square antiprism
        _ring(3, 0.7) + _ring(3, -0.7) + _ring(3, 0.0, 60.0),  # tricapped trig. prism
    ]
    candidates: dict[int, list[np.ndarray]] = {}

    def add(vectors: list[np.ndarray]) -> None:
        arr = np.stack(vectors)
        cos = np.clip(arr @ arr.T, -1.0, 1.0)
        iu = np.triu_indices(len(arr), k=1)
        candidates.setdefault(len(arr), []).append(
            np.sort(np.degrees(np.arccos(cos[iu])))
        )

    for polyhedron in full:
        add(polyhedron)
        if len(polyhedron) > 2:
            for drop in range(len(polyhedron)):
                add([v for i, v in enumerate(polyhedron) if i != drop])
    return candidates


_IDEAL_POLYHEDRA_ANGLES = _build_ideal_polyhedra()
_GEOM_DEV_FALLBACK_DEG = 90.0


def coordination_geometry_deviation(donor_vectors: np.ndarray) -> float:
    r"""Geometry-agnostic deviation of a donor shell from the nearest ideal polyhedron.

    .. math::
        \delta = \min_{P \in \mathcal{P}_k} \sqrt{\frac{1}{M}\sum_{m=1}^{M}
        (\theta^{\text{obs}}_{(m)} - \theta^{P}_{(m)})^2}

    where :math:`\theta_{(m)}` are the sorted donor-metal-donor angles
    (:math:`M = k(k-1)/2`) and :math:`\mathcal{P}_k` the ideal polyhedra
    (including vacancy variants) with ``k`` vertices. No particular geometry
    is preferred.

    Parameters
    ----------
    donor_vectors : np.ndarray
        Metal-to-donor vectors, shape ``(k, 3)``.

    Returns
    -------
    float
        RMS angle deviation in degrees; ``90.0`` if ``k < 2`` or no ideal
        polyhedron exists for ``k``.
    """
    k = len(donor_vectors)
    if k < 2 or k not in _IDEAL_POLYHEDRA_ANGLES:
        return _GEOM_DEV_FALLBACK_DEG
    norms = np.linalg.norm(donor_vectors, axis=1, keepdims=True)
    unit = donor_vectors / np.maximum(norms, 1e-9)
    cos = np.clip(unit @ unit.T, -1.0, 1.0)
    obs = np.sort(np.degrees(np.arccos(cos[np.triu_indices(k, k=1)])))
    return float(
        min(
            np.sqrt(np.mean((obs - ideal) ** 2))
            for ideal in _IDEAL_POLYHEDRA_ANGLES[k]
        )
    )


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about unit ``axis`` (shape ``(3,)``); returns ``(3, 3)``."""
    ux, uy, uz = axis
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]])
    return np.cos(angle) * np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.outer(axis, axis)


def _matched_rms(rotated: np.ndarray, target: np.ndarray) -> float:
    """RMS distance after optimal one-to-one assignment; both ``(M, 3)``."""
    from scipy.optimize import linear_sum_assignment

    d = np.linalg.norm(rotated[:, None, :] - target[None, :, :], axis=-1)
    r, c = linear_sum_assignment(d)
    return float(np.sqrt(np.mean(d[r, c] ** 2)))


def _best_equatorial_c2_rotation(
    chain_ca: list[np.ndarray],
    origin: np.ndarray,
    axis: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    order: np.ndarray,
) -> tuple[np.ndarray, float]:
    r"""Find exact optimal equatorial $C_2$ flip $R_{C_2}(\theta) = 2\hat{u}(\theta)\hat{u}(\theta)^T - I$ for an antiparallel ring.

    For each opposite-polarity pairing $p = \text{order}[r] \leftrightarrow q = \text{order}[(2t + 1 - r) \bmod N]$,
    maximizes $\sum (R_{C_2}(\theta)\mathbf{x}) \cdot \mathbf{y}$ in closed form:
    $$A = \sum (x_1 y_1 - x_2 y_2),\quad B = \sum (x_1 y_2 + x_2 y_1),\quad 2\theta^* = \operatorname{atan2}(B, A)$$

    Parameters
    ----------
    chain_ca : list[np.ndarray]
        Per-chain Cα coordinates, each shape ``(L_c, 3)``.
    origin : np.ndarray
        Ring center, shape ``(3,)``.
    axis : np.ndarray
        Unit ring symmetry axis, shape ``(3,)``.
    e1 : np.ndarray
        First orthonormal equatorial basis vector, shape ``(3,)``.
    e2 : np.ndarray
        Second orthonormal equatorial basis vector, shape ``(3,)``.
    order : np.ndarray
        Azimuth-sorted chain indices, shape ``(N,)``.

    Returns
    -------
    tuple[np.ndarray, float]
        Best $3 \times 3$ proper rotation $R_{C_2}$ and corresponding chain Cα RMSD (Å).
    """
    n = len(chain_ca)
    basis = np.stack([e1, e2, axis], axis=1)  # (3, 3): columns are e1, e2, axis
    local_ca = [(c - origin) @ basis for c in chain_ca]

    best_rmsd = float("inf")
    best_r = 2.0 * np.outer(e1, e1) - np.eye(3)

    for t in range(n // 2):
        a_sum = 0.0
        b_sum = 0.0
        valid_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for r_idx in range(n):
            p = int(order[r_idx])
            q = int(order[(2 * t + 1 - r_idx) % n])
            if len(local_ca[p]) != len(local_ca[q]):
                valid_pairs = []
                break
            x = local_ca[p]
            y = local_ca[q]
            valid_pairs.append((x, y))
            a_sum += float(np.sum(x[:, 0] * y[:, 0] - x[:, 1] * y[:, 1]))
            b_sum += float(np.sum(x[:, 0] * y[:, 1] + x[:, 1] * y[:, 0]))
        if not valid_pairs:
            continue
        theta = 0.5 * math.atan2(b_sum, a_sum)
        u = math.cos(theta) * e1 + math.sin(theta) * e2
        r_c2 = 2.0 * np.outer(u, u) - np.eye(3)

        sq_err_sum = 0.0
        n_pts = 0
        for r_idx in range(n):
            p = int(order[r_idx])
            q = int(order[(2 * t + 1 - r_idx) % n])
            rot_p = (chain_ca[p] - origin) @ r_c2.T
            diff = rot_p - (chain_ca[q] - origin)
            sq_err_sum += float(np.sum(diff**2))
            n_pts += len(rot_p)
        rmsd = math.sqrt(sq_err_sum / max(n_pts, 1))
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_r = r_c2

    if math.isinf(best_rmsd):
        best_rmsd = 1e3
    return best_r, float(best_rmsd)


def _compute_cyclic_symmetry_with_frame(
    chain_ca: list[np.ndarray],
    ligand_centers: np.ndarray,
    expected_antiparallel: bool | None = None,
) -> tuple[dict[str, float], np.ndarray | None, np.ndarray | None]:
    """Compute cyclic/dihedral symmetry metrics and optionally return ``(origin, R_c2)``."""
    n = len(chain_ca)
    if n < 3:
        return {}, None, None
    centroids = np.stack([c.mean(axis=0) for c in chain_ca])
    origin = centroids.mean(axis=0)
    axis = _unit(np.linalg.svd(centroids - origin)[2][-1])

    # chain axial directions, ordered by azimuth around the axis
    rel_c = centroids - origin
    perp_c = rel_c - np.outer(rel_c @ axis, axis)
    perp_norms = np.linalg.norm(perp_c, axis=1)
    best_ref = int(np.argmax(perp_norms))
    if perp_norms[best_ref] > 1e-6:
        e1 = perp_c[best_ref] / perp_norms[best_ref]
    else:
        trial = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = _unit(trial - np.dot(trial, axis) * axis)
    e2 = np.cross(axis, e1)
    azimuth = np.arctan2(rel_c @ e2, rel_c @ e1)
    order = np.argsort(azimuth)
    signs = []
    for idx in order:
        ca = chain_ca[idx]
        q = max(1, len(ca) // 4)
        signs.append(np.sign(np.dot(ca[-q:].mean(axis=0) - ca[:q].mean(axis=0), axis)))
    signs_arr = np.array(signs)
    alternating = (
        n % 2 == 0 and n >= 4 and bool(np.all(signs_arr * np.roll(signs_arr, -1) < 0))
    )
    all_parallel = bool(np.all(signs_arr != 0) and np.all(signs_arr == signs_arr[0]))
    if expected_antiparallel is None:
        k = n // 2 if alternating else n
    elif expected_antiparallel and n % 2 == 0 and n >= 4:
        k = n // 2
    else:
        k = n
    R = _rotation_matrix(axis, 2.0 * np.pi / k)

    # chain RMSD with assignment (unequal lengths -> prohibitive cost)
    from scipy.optimize import linear_sum_assignment

    cost = np.full((n, n), 1e3)
    for i in range(n):
        rot = (chain_ca[i] - origin) @ R.T
        for j in range(n):
            if len(chain_ca[j]) == len(rot):
                cost[i, j] = np.sqrt(np.mean(np.sum((rot - (chain_ca[j] - origin)) ** 2, axis=1)))
    r, c = linear_sum_assignment(cost)
    chain_rmsd = float(np.sqrt(np.mean(cost[r, c] ** 2)))

    out: dict[str, float] = {
        "sym_order": float(k),
        "sym_chain_rmsd": chain_rmsd,
        "neg_sym_chain_rmsd": -chain_rmsd,
        "sym_is_antiparallel": 1.0 if alternating else 0.0,
    }
    if expected_antiparallel is not None:
        matched_orientation = alternating if expected_antiparallel else all_parallel
        out["sym_orientation_match"] = 1.0 if matched_orientation else 0.0

    r_c2: np.ndarray | None = None
    d3_chain_rmsd: float | None = None
    if alternating:
        r_c2, d3_chain_rmsd = _best_equatorial_c2_rotation(
            chain_ca, origin, axis, e1, e2, order
        )
        out["sym_d3_chain_rmsd"] = d3_chain_rmsd
        out["neg_sym_d3_chain_rmsd"] = -d3_chain_rmsd

    m = len(ligand_centers)
    if m >= 1:
        rel = ligand_centers - origin
        axial_z = rel @ axis
        axial_centroid = float(abs(np.mean(axial_z)))
        sum_abs_z = float(np.sum(np.abs(axial_z)))
        axial_asymmetry = float(abs(np.sum(axial_z)) / (sum_abs_z + 1e-8))
        out["sym_ligand_axial_centroid"] = axial_centroid
        out["sym_ligand_axial_asymmetry"] = axial_asymmetry

        off_axis = np.linalg.norm(rel - np.outer(axial_z, axis), axis=1)
        # Consistent 3.0 A axial envelope (matches max_sym_ligand_rmsd=3.0) instead of
        # a hard 1.0 A cliff that drops near-axial 2-metal bundles into the ring branch.
        if m == 1 or np.all(off_axis < 3.0):
            lig_rmsd = float(np.sqrt(np.mean(off_axis**2)))
            orbit_ok = 1.0 if np.all(off_axis <= 3.0) else 0.0
        else:
            # ligands may occupy a sub-orbit (e.g. 3 metals on a C6 ring -> C3)
            orbit_ok = 1.0 if (m % k == 0 or k % m == 0) else 0.0
            k_lig = math.gcd(k, m) if orbit_ok else k
            R_lig = _rotation_matrix(axis, 2.0 * np.pi / k_lig)
            lig_rmsd = _matched_rms(rel @ R_lig.T, rel)
        out["sym_ligand_rmsd"] = lig_rmsd
        out["neg_sym_ligand_rmsd"] = -lig_rmsd
        out["sym_ligand_orbit_ok"] = orbit_ok

        if r_c2 is not None and d3_chain_rmsd is not None:
            d3_lig_rmsd = _matched_rms(rel @ r_c2.T, rel)
            out["sym_d3_ligand_rmsd"] = d3_lig_rmsd
            out["neg_sym_d3_ligand_rmsd"] = -d3_lig_rmsd
            # Flag D_k symmetry broken by polar clustering of ligands at one end of the bundle
            # (e.g. 3 C3-symmetric Zn ions all displaced to +z, leaving 3 vacant C2-mate pockets at -z).
            broken_polar = (
                lig_rmsd <= 3.0
                and axial_asymmetry >= 0.85
                and axial_centroid >= 2.5
                and d3_lig_rmsd >= 4.0
            )
            out["sym_d3_broken_polar_ligands"] = 1.0 if broken_polar else 0.0
            out["sym_suggest_double_ligands"] = (
                1.0 if (broken_polar and d3_chain_rmsd <= 3.0) else 0.0
            )
        else:
            out["sym_d3_broken_polar_ligands"] = 0.0
            out["sym_suggest_double_ligands"] = 0.0

    return out, origin, r_c2


def compute_cyclic_symmetry_metrics(
    chain_ca: list[np.ndarray],
    ligand_centers: np.ndarray,
    expected_antiparallel: bool | None = None,
) -> dict[str, float]:
    r"""Symmetry of a refolded ring assembly relative to its own fitted axis.

    The axis is the normal of the best-fit plane through the chain Cα
    centroids (smallest right singular vector), passing through their mean.
    The rotation order is :math:`k=N` for chains with uniform axial direction
    and :math:`k=N/2` when chain directions strictly alternate
    (antiparallel ring). When ``expected_antiparallel`` is supplied, the
    requested polarity determines :math:`k` and sets ``sym_orientation_match``.
    Each object set :math:`X` is rotated by
    :math:`2\pi/k` about the axis and compared with itself:

    .. math::
        \text{RMSD}_{\text{sym}} = \min_{\pi}\sqrt{\frac{1}{M}\sum_i
        \|R_{2\pi/k}\,x_i - x_{\pi(i)}\|^2}

    For antiparallel rings, also evaluates perpendicular equatorial $C_2$ ($D_k$)
    symmetry and flags polar single-end ligand clustering (``sym_d3_broken_polar_ligands``,
    ``sym_suggest_double_ligands``) where doubling the metal stoichiometry restores $D_k$.

    Parameters
    ----------
    chain_ca : list[np.ndarray]
        Per-chain Cα coordinates, each ``(L_c, 3)``.
    ligand_centers : np.ndarray
        Ligand residue centroids, shape ``(n_lig, 3)``.
    expected_antiparallel : bool | None, default=None
        If provided, enforce parallel (``False``) or alternating antiparallel
        (``True``) ring polarity via ``sym_orientation_match``.

    Returns
    -------
    dict[str, float]
        Cyclic and dihedral symmetry metrics; empty if fewer than 3 chains.
    """
    out, _, _ = _compute_cyclic_symmetry_with_frame(
        chain_ca, ligand_centers, expected_antiparallel=expected_antiparallel
    )
    return out


def compute_ligand_symmetry_metrics(
    cif_path: Path | str,
    coord_tolerance: float = 0.85,
    expected_antiparallel: bool | None = None,
) -> dict[str, float]:
    r"""Metal coordination-sphere and ring-symmetry metrics of a refolded structure.

    Coordination: every metal ligand atom is paired with protein N/O/S atoms
    (any residue, incl. backbone amides/carbonyls, Tyr-OH, ...) closer than
    :math:`r_{\text{cov}}(M) + r_{\text{cov}}(D) + \text{tol}`. Element-agnostic
    so unusual metals (e.g. lanthanides) are handled.

    Per metal: coordination number :math:`k`, sidechain-only coordination number,
    distinct coordinating residues, contributing chains, bond deviation
    :math:`\frac{1}{k}\sum_j |d_j - r_{\text{cov}}(M) - r_{\text{cov}}(D_j)|`,
    and geometry deviation (see :func:`coordination_geometry_deviation`).
    For antiparallel rings, also inspects $C_2$-reflected vacant pockets to confirm
    whether doubling metal stoichiometry recovers $D_k$ symmetry.

    Parameters
    ----------
    cif_path : Path | str
        Refolded MMCIF.
    coord_tolerance : float, default=0.85
        Added to the covalent-radius sum (Å) for the coordination cutoff.
    expected_antiparallel : bool | None, default=None
        If provided, enforce parallel (``False``) or alternating antiparallel
        (``True``) ring polarity via ``sym_orientation_match``.

    Returns
    -------
    dict[str, float]
        Coordination and symmetry metrics. Empty if no ligands or the file is unreadable.
    """
    path = Path(cif_path)
    if not path.exists():
        return {}
    try:
        import gemmi

        st = gemmi.read_structure(str(path))
    except (OSError, RuntimeError, ValueError) as exc:
        warnings.warn(f"Failed to read {path} for symmetry metrics: {exc}", stacklevel=2)
        return {}

    backbone_atom_names = {"N", "CA", "C", "O", "OXT"}
    chain_ca: list[np.ndarray] = []
    # (xyz, cov_radius, chain_idx, res_key, is_sidechain)
    donors: list[tuple[np.ndarray, float, int, tuple[int, int, str], bool]] = []
    metals: list[tuple[np.ndarray, float]] = []
    lig_centers: list[np.ndarray] = []
    for chain in st[0]:
        ca: list[list[float]] = []
        chain_idx = len(chain_ca)
        for res in chain:
            if res.name.strip().upper() in _STANDARD_AMINO_ACIDS:
                res_key = (chain_idx, int(res.seqid.num), str(res.seqid.icode))
                for atom in res:
                    el = atom.element
                    aname = atom.name.strip()
                    if el.name.upper() in ("N", "O", "S"):
                        donors.append(
                            (
                                np.array(atom.pos.tolist()),
                                el.covalent_r,
                                chain_idx,
                                res_key,
                                aname not in backbone_atom_names,
                            )
                        )
                    if aname == "CA":
                        ca.append(atom.pos.tolist())
            else:
                xyz = np.array([a.pos.tolist() for a in res])
                if len(xyz):
                    lig_centers.append(xyz.mean(axis=0))
                for atom in res:
                    if atom.element.is_metal:
                        metals.append((np.array(atom.pos.tolist()), atom.element.covalent_r))
        if ca:
            chain_ca.append(np.array(ca))
    if not lig_centers:
        return {}

    out: dict[str, float] = {}
    d_xyz = np.stack([d[0] for d in donors]) if donors else np.empty((0, 3))
    d_r = np.array([d[1] for d in donors]) if donors else np.empty((0,))
    d_chain = np.array([d[2] for d in donors]) if donors else np.empty((0,), dtype=int)
    d_res = [d[3] for d in donors]
    d_is_sc = np.array([d[4] for d in donors], dtype=bool) if donors else np.empty((0,), dtype=bool)

    if metals and donors:
        cn, sc_cn, n_res, bond_dev, geom_dev, n_ch = [], [], [], [], [], []
        for m_xyz, m_r in metals:
            dist = np.linalg.norm(d_xyz - m_xyz, axis=1)
            ref = m_r + d_r
            sel = dist <= ref + coord_tolerance
            sel_sc = sel & d_is_sc
            cn.append(int(sel.sum()))
            sc_cn.append(int(sel_sc.sum()))
            bond_dev.append(float(np.mean(np.abs(dist[sel] - ref[sel]))) if sel.any() else 2.0)
            geom_dev.append(coordination_geometry_deviation(d_xyz[sel] - m_xyz))
            n_ch.append(len(set(d_chain[sel].tolist())))
            n_res.append(len({d_res[idx] for idx in np.flatnonzero(sel)}))
        cn_arr = np.array(cn, dtype=float)
        sc_cn_arr = np.array(sc_cn, dtype=float)
        n_ch_arr = np.array(n_ch, dtype=float)
        n_res_arr = np.array(n_res, dtype=float)
        out.update(
            {
                "ligand_min_coord_number": float(cn_arr.min()),
                "ligand_mean_coord_number": float(cn_arr.mean()),
                "ligand_min_sidechain_coord_number": float(sc_cn_arr.min()),
                "ligand_mean_sidechain_coord_number": float(sc_cn_arr.mean()),
                "ligand_min_coord_residues": float(n_res_arr.min()),
                "ligand_coord_bond_dev": float(np.mean(bond_dev)),
                "ligand_coord_geom_dev": float(np.mean(geom_dev)),
                "ligand_coord_n_chains": float(n_ch_arr.mean()),
                "ligand_min_coord_n_chains": float(n_ch_arr.min()),
                "ligand_coord_cn_std": float(cn_arr.std()),
                "ligand_coord_geom_dev_std": float(np.std(geom_dev)),
            }
        )
        for key in ("bond_dev", "geom_dev", "cn_std", "geom_dev_std"):
            out[f"neg_ligand_coord_{key}"] = -out[f"ligand_coord_{key}"]
    elif metals:
        out.update(
            {
                "ligand_min_coord_number": 0.0,
                "ligand_mean_coord_number": 0.0,
                "ligand_min_sidechain_coord_number": 0.0,
                "ligand_mean_sidechain_coord_number": 0.0,
                "ligand_min_coord_residues": 0.0,
                "ligand_coord_bond_dev": 2.0,
                "neg_ligand_coord_bond_dev": -2.0,
                "ligand_coord_geom_dev": _GEOM_DEV_FALLBACK_DEG,
                "neg_ligand_coord_geom_dev": -_GEOM_DEV_FALLBACK_DEG,
                "ligand_coord_n_chains": 0.0,
                "ligand_min_coord_n_chains": 0.0,
                "ligand_coord_cn_std": 0.0,
                "ligand_coord_geom_dev_std": 0.0,
                "neg_ligand_coord_cn_std": 0.0,
                "neg_ligand_coord_geom_dev_std": 0.0,
            }
        )

    sym_metrics, origin, r_c2 = _compute_cyclic_symmetry_with_frame(
        chain_ca,
        np.stack(lig_centers),
        expected_antiparallel=expected_antiparallel,
    )
    out.update(sym_metrics)

    # Check C2-reflected image sites on antiparallel rings for vacant coordinating pockets
    if origin is not None and r_c2 is not None and metals:
        metal_xyz_arr = np.stack([m[0] for m in metals])
        vacant_donor_counts: list[int] = []
        for m_xyz, m_r in metals:
            reflected = origin + (m_xyz - origin) @ r_c2.T
            dist_to_existing = np.linalg.norm(metal_xyz_arr - reflected, axis=1)
            if float(dist_to_existing.min()) >= 3.5:
                if len(d_xyz) > 0 and d_is_sc.any():
                    sc_xyz = d_xyz[d_is_sc]
                    sc_r = d_r[d_is_sc]
                    dist_sc = np.linalg.norm(sc_xyz - reflected, axis=1)
                    vacant_donor_counts.append(
                        int(np.sum(dist_sc <= (m_r + sc_r + coord_tolerance)))
                    )
                else:
                    vacant_donor_counts.append(0)
        out["sym_d3_vacant_site_count"] = float(len(vacant_donor_counts))
        out["sym_d3_vacant_site_min_donors"] = (
            float(min(vacant_donor_counts)) if vacant_donor_counts else 0.0
        )

    return out


def compute_ss_metrics(dssp_pred, ss_conditioning_metricsed):
    ss_metrics = {}
    conditioned_mask = ss_conditioning_metricsed != 0
    if conditioned_mask.sum() == 0:
        return {
            "precision_loop": float("nan"),
            "recall_loop": float("nan"),
            "accuracy_loop": float("nan"),
            "precision_helix": float("nan"),
            "recall_helix": float("nan"),
            "accuracy_helix": float("nan"),
            "precision_sheet": float("nan"),
            "recall_sheet": float("nan"),
            "accuracy_sheet": float("nan"),
            "accuracy_overall": float("nan"),
        }
    types = {1: "loop", 2: "helix", 3: "sheet"}
    TP_total, total_conditioned = 0, conditioned_mask.sum().item()
    for i, name in types.items():
        TP = ((dssp_pred == i) & (ss_conditioning_metricsed == i)).sum().item()
        FP = (
            ((dssp_pred == i) & (ss_conditioning_metricsed != i) & conditioned_mask)
            .sum()
            .item()
        )
        FN = ((dssp_pred != i) & (ss_conditioning_metricsed == i)).sum().item()
        precision = TP / (TP + FP) if (TP + FP) > 0 else float("nan")
        recall = TP / (TP + FN) if (TP + FN) > 0 else float("nan")
        accuracy = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else float("nan")
        ss_metrics[f"precision_{name}"] = precision
        ss_metrics[f"recall_{name}"] = recall
        ss_metrics[f"accuracy_{name}"] = accuracy
        TP_total += TP

    accuracy_overall = (
        TP_total / total_conditioned if total_conditioned > 0 else float("nan")
    )
    ss_metrics["accuracy_overall"] = accuracy_overall
    return ss_metrics


def _assign_dssp_per_chain(
    bb_out: torch.Tensor,
    chain_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assign DSSP indices, running pydssp separately on each chain.

    pydssp has no concept of chain breaks, so passing a concatenated
    multi-chain backbone makes it infer hydrogen bonds between the C-terminus
    of one chain and the N-terminus of the next. Measured on real six-chain
    refolded outputs from this pipeline, concatenation changed 108 of 120
    residue assignments for sheet-like assemblies.

    Falls back to a single whole-array assignment when chain ids are absent,
    mismatched in length, or describe a single chain.
    """
    import pydssp

    if (
        chain_ids is None
        or len(chain_ids) != bb_out.shape[0]
    ):
        return pydssp.assign(bb_out, out_type="index")

    unique_chains = torch.as_tensor(chain_ids).unique(sorted=True)
    if len(unique_chains) < 2:
        return pydssp.assign(bb_out, out_type="index")

    dssp = torch.zeros(bb_out.shape[0], dtype=torch.long)
    for c_id in unique_chains:
        c_mask = torch.as_tensor(chain_ids) == c_id
        bb_c = bb_out[c_mask]
        if bb_c.shape[0] >= 4:
            dssp[c_mask] = torch.as_tensor(
                pydssp.assign(bb_c, out_type="index"), dtype=torch.long
            )
    return dssp


def compute_refolded_ss_metrics(
    bb_out: torch.Tensor,
    ss_type: torch.Tensor | None = None,
    chain_ids: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute DSSP secondary-structure fractions and conditioning match on refolded backbone.

    Parameters
    ----------
    bb_out : torch.Tensor
        Refolded N/CA/C/O backbone coordinates with shape ``(L, 4, 3)``.
    ss_type : torch.Tensor | None, default=None
        Per-residue conditioning labels of shape ``(L,)`` (0=unspecified,
        1=loop, 2=helix, 3=sheet).
    chain_ids : torch.Tensor | None, default=None
        Per-residue chain identifier of shape ``(L,)``. When given and more
        than one chain is present, DSSP is assigned independently per chain.
        Concatenating chains into a single pseudo-chain makes pydssp treat the
        C-terminus of one chain as covalently continuous with the N-terminus of
        the next, which fabricates hydrogen bonds across every chain junction.

    Returns
    -------
    dict[str, float]
        ``loop_refolded``, ``helix_refolded``, ``sheet_refolded``, and (when
        ``ss_type`` contains conditioned residues) ``ss_accuracy_refolded`` plus
        ``*_refolded`` conditioning metrics.
    """
    if bb_out.ndim != 3 or bb_out.shape[1:] != (4, 3):
        raise ValueError("bb_out must have shape (L, 4, 3)")
    if len(bb_out) <= 5:
        return {
            "loop_refolded": float("nan"),
            "helix_refolded": float("nan"),
            "sheet_refolded": float("nan"),
        }
    import pydssp

    dssp_refolded = _assign_dssp_per_chain(bb_out, chain_ids)
    out: dict[str, float] = {
        "loop_refolded": (dssp_refolded == 0).float().mean().item(),
        "helix_refolded": (dssp_refolded == 1).float().mean().item(),
        "sheet_refolded": (dssp_refolded == 2).float().mean().item(),
    }
    if ss_type is not None and (ss_type != 0).any() and len(dssp_refolded) == len(ss_type):
        ss_metrics_ref = compute_ss_metrics(dssp_refolded + 1, ss_type)
        for k_ss, v_ss in ss_metrics_ref.items():
            out[f"{k_ss}_refolded"] = v_ss
        out["ss_accuracy_refolded"] = ss_metrics_ref["accuracy_overall"]
    return out


def filter_resolved_atoms(structure: Structure) -> Structure:
    resolved_atom_indices = np.where(structure.atoms["is_present"])[0]
    return Structure.extract_atoms(structure, resolved_atom_indices)


def save_design_only_structure_to_cif(atom_design_mask, structure, output_path: Path):
    design_atom_indices = torch.where(atom_design_mask)[0].cpu().numpy()
    design_only_str = Structure.extract_atoms(
        structure, design_atom_indices, res_reindex=True
    )
    cif_text = to_mmcif(design_only_str)
    output_path.write_text(cif_text)
    return cif_text


def save_design_only_structure_to_pdb(atom_design_mask, structure, output_path: Path):
    cif_path = output_path.with_suffix(".cif")
    cif_text = save_design_only_structure_to_cif(atom_design_mask, structure, cif_path)

    cif_io = io.StringIO(cif_text)
    mmcif_parser = PDB.MMCIFParser()
    pdb_writer = PDB.PDBIO()
    parsed_structure = mmcif_parser.get_structure("des_only", cif_io)
    pdb_writer.set_structure(parsed_structure)
    pdb_writer.save(str(output_path))


########################################################################################################
# Hydrophobycity computation functions. From Jeremie Alexander.
########################################################################################################


def calc_base_h(seq: str) -> float:
    s = seq.upper()
    n = len(s)
    if n == 0:
        return 0.0
    H = 0.0

    # position-specific coefficients
    for i, aa in enumerate(s):
        if aa not in const.hydrophobicity_info:
            raise ValueError(f"Unknown residue '{aa}' in '{seq}'")
        if i == 0:
            key = "Rc1"
        elif i == 1:
            key = "Rc2"
        elif i == n - 1:
            key = "Rn"
        elif i == n - 2:
            key = "Rn1"
        else:
            key = "Rc"
        H += const.hydrophobicity_info[aa][key]

    # nearest-neighbor penalties around H/R/K
    for i, aa in enumerate(s):
        if aa in ("H", "R", "K"):
            for j in (i - 1, i + 1):
                if 0 <= j < n and s[j] in const.nn_penalty:
                    H -= const.nn_penalty[s[j]]

    # proline run penalties
    i = 0
    while i < n:
        if s[i] == "P":
            j = i
            while j < n and s[j] == "P":
                j += 1
            run = j - i
            if run >= 4:
                H -= 5.0
            elif run == 3:
                H -= 3.5
            elif run == 2:
                H -= 1.2
            i = j
        else:
            i += 1
    return H


def apply_length_weight(H: float, n: int) -> float:
    if n < 8:
        KL = 1.0 - 0.055 * (8 - n)
    elif n > 20:
        KL = 1.0 / (1.0 + 0.027 * (n - 20))
    else:
        KL = 1.0
    return H * KL


def overall_penalty(H: float) -> float:
    if H <= 20:
        return H
    if H <= 30:
        return H - 0.27 * (H - 18.0)
    if H <= 40:
        return H - 0.33 * (H - 18.0)
    if H <= 50:
        return H - 0.38 * (H - 18.0)
    return H - 0.447 * (H - 18.0)


def calc_hydrophobicity(seq: str) -> float:
    s = (seq or "").strip().upper()
    if not s or "X" in s:
        return float("nan")
    base = calc_base_h(s)
    base = apply_length_weight(base, len(s))
    return round(overall_penalty(base), 4)


########################################################################################################
# Liability computation functions
########################################################################################################


def get_motif_set(modality="antibody", peptide_type="linear"):
    """
    Returns a dict of motif_name -> compiled regex for the given modality.
    modality: 'antibody' or 'peptide'
    peptide_type: 'linear' or 'cyclic' (only for peptide modality)


    """
    if modality == "antibody":
        return {
            "DeAmdH": re.compile(r"N[GS]"),  # High-risk deamidation
            "DeAmdM": re.compile(r"N[AHNT]"),  # Medium-risk deamidation
            "DeAmdL": re.compile(r"[STK]N"),  # Low-risk deamidation
            "Ngly": re.compile(r"N[^P][ST]"),  # N-glycosylation sites
            "Isom": re.compile(r"D[DG HST]".replace(" ", "")),  # Isomerization
            "Isomer": re.compile(r"DG|DS|DD"),  # Isomerization variants
            "FragH": re.compile(r"DP"),  # High fragmentation risk
            "FragM": re.compile(r"TS"),  # Medium fragmentation risk
            "TrpOx": re.compile(r"W"),  # Tryptophan oxidation
            "MetOx": re.compile(r"M"),  # Methionine oxidation
            "Hydro": re.compile(r"NP"),  # Hydrolysis prone
            "IntBind": re.compile(r"GPR|RGD|RYD|LDV|DGE|KGD|NGR"),  # Integrin binding
            "Polyreactive": re.compile(
                r"GGG|GG|RR|VG|VVV|WWW|YY|WxW"
            ),  # Polyreactivity
            "AggPatch": re.compile(r"FHW"),  # Aggregation patches
            "ViscPatch": re.compile(r"HYF|HWH"),  # Viscosity patches
            "DeAmdH": re.compile(r"N[GS]"),
            "DeAmdM": re.compile(r"N[AHNT]"),
            "DeAmdL": re.compile(r"[STK]N"),
            "Ngly": re.compile(r"N[^P][ST]"),
            "Isom": re.compile(r"D[DG HST]".replace(" ", "")),
            "Isomer": re.compile(r"DG|DS|DD"),
            "FragH": re.compile(r"DP"),
            "FragM": re.compile(r"TS"),
            "TrpOx": re.compile(r"W"),
            "MetOx": re.compile(r"M"),
            "Hydro": re.compile(r"NP"),
            "IntBind": re.compile(r"GPR|RGD|RYD|LDV|DGE|KGD|NGR"),
            "Polyreactive": re.compile(r"GGG|GG|RR|VG|VVV|WWW|YY|WxW"),
            "AggPatch": re.compile(r"FHW"),
            "ViscPatch": re.compile(r"HYF|HWH"),
        }
    elif modality == "peptide":
        motifs = {
            "AspBridge": re.compile(r"N[GSQA]"),  # Deamidation hotspots
            "AspCleave": re.compile(r"D[PGS]"),  # Acidic cleavage sites
            "NTCycl": re.compile(r"^[QN]"),  # N-terminal cyclization
            "ProtTryp": re.compile(r"[KR](?=.)"),  # Trypsin cleavage sites
            "DPP4": re.compile(r"^[PX]?[AP]"),  # DPP4 cleavage sites
            "MetOx": re.compile(r"M"),  # Methionine oxidation
            "TrpOx": re.compile(r"W"),  # Tryptophan oxidation
            "HydroPatch": re.compile(r"[FILVWY]{3,}"),  # Hydrophobic patches
        }
        if peptide_type == "cyclic":
            # remove N-term liabilities for cyclic peptides
            motifs.pop("NTCycl", None)
            motifs.pop("DPP4", None)
        elif peptide_type == "linear":
            # For linear peptides, we handle cysteine pairing separately
            # so we don't include CysOx in the motif set
            pass
        return motifs
    else:
        raise ValueError(f"Unknown modality: {modality}")


def severity_score(name):
    return const.liability_severity.get(name, const.default_severity)


def compute_liability_scores(sequences, modality="antibody", peptide_type="linear"):
    """
    Compute liability scores for given sequences.
    modality: 'antibody' or 'peptide'; peptide_type: 'linear' or 'cyclic'.
    For cyclic peptides, terminal CysOx flags are skipped.

    Returns:
        dict: sequence -> {'score': int, 'violations': list of dicts}
    """
    motifs = get_motif_set(modality, peptide_type)
    results = {}
    for seq in sequences:
        violations = []
        total_score = 0
        length = len(seq)
        # motif scanning
        for name, pat in motifs.items():
            for m in pat.finditer(seq):
                pos = m.start() + 1
                # skip terminal cysteines for cyclic peptides
                if (
                    modality == "peptide"
                    and peptide_type == "cyclic"
                    and name == "CysOx"
                    and pos in (1, length)
                ):
                    continue
                sev = severity_score(name)
                violations.append(
                    {"motif": name, "pos": pos, "len": len(m.group()), "severity": sev}
                )
                total_score += sev
        # antibody-specific extras
        if modality == "antibody":
            # unpaired cysteines
            cpos = [i for i, aa in enumerate(seq) if aa == "C"]
            paired = set()
            for i in range(len(cpos) - 1):
                if abs(cpos[i + 1] - cpos[i]) in (1, 2):
                    paired.update({cpos[i], cpos[i + 1]})
            for i in cpos:
                if i not in paired:
                    sev = severity_score("UnpairedCys")
                    violations.append(
                        {
                            "motif": "UnpairedCys",
                            "pos": i + 1,
                            "len": 1,
                            "severity": sev,
                        }
                    )
                    total_score += sev
            # net charge
            charge = seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")
            if charge > 1:
                sev = const.default_severity
                violations.append(
                    {"motif": "HighNetCharge", "pos": None, "len": 0, "severity": sev}
                )
                total_score += sev
        # peptide-specific extras
        elif modality == "peptide":
            # For linear peptides, only flag unpaired cysteines (odd number of cysteines)
            # For cyclic peptides, terminal cysteines are expected, so only flag internal unpaired cysteines
            cpos = [i for i, aa in enumerate(seq) if aa == "C"]
            if peptide_type == "linear":
                # For linear peptides, if there's an odd number of cysteines, flag all cysteines as potential liabilities
                # since we don't know which one is unpaired
                if len(cpos) % 2 == 1:
                    sev = severity_score("UnpairedCys")
                    for cys_pos in cpos:
                        violations.append(
                            {
                                "motif": "UnpairedCys",
                                "pos": cys_pos + 1,
                                "len": 1,
                                "severity": sev,
                            }
                        )
                        total_score += sev
            elif peptide_type == "cyclic":
                # For cyclic peptides, terminal cysteines are expected for cyclization
                # Only flag internal unpaired cysteines
                internal_cpos = [
                    i for i in cpos if i != 0 and i != len(seq) - 1
                ]  # exclude terminal positions
                if len(internal_cpos) % 2 == 1:
                    # Flag all internal cysteines as potential liabilities
                    sev = severity_score("UnpairedCys")
                    for cys_pos in internal_cpos:
                        violations.append(
                            {
                                "motif": "UnpairedCys",
                                "pos": cys_pos + 1,
                                "len": 1,
                                "severity": sev,
                            }
                        )
                        total_score += sev

                # Additional liability checks for cyclic peptides
                # 1. Check for low hydrophilic content (< 40%)
                hydrophilic_residues = (
                    seq.count("D")
                    + seq.count("E")
                    + seq.count("K")
                    + seq.count("R")
                    + seq.count("H")
                    + seq.count("N")
                    + seq.count("Q")
                    + seq.count("S")
                    + seq.count("T")
                )
                hydrophilic_percentage = (hydrophilic_residues / len(seq)) * 100
                if hydrophilic_percentage < 40:
                    sev = severity_score("LowHydrophilic")
                    violations.append(
                        {
                            "motif": "LowHydrophilic",
                            "pos": None,
                            "len": 0,
                            "severity": sev,
                            "details": f"{hydrophilic_percentage:.1f}% hydrophilic",
                        }
                    )
                    total_score += sev

                # 2. Check for consecutive identical residues
                max_consec_identical = 1
                current_consec = 1
                for i in range(1, len(seq)):
                    if seq[i] == seq[i - 1]:
                        current_consec += 1
                        max_consec_identical = max(max_consec_identical, current_consec)
                    else:
                        current_consec = 1

                if max_consec_identical > 1:
                    sev = severity_score("ConsecIdentical")
                    violations.append(
                        {
                            "motif": "ConsecIdentical",
                            "pos": None,
                            "len": 0,
                            "severity": sev,
                            "details": f"{max_consec_identical} consecutive identical",
                        }
                    )
                    total_score += sev

                # 3. Check for more than 4 consecutive hydrophobic residues
                max_consec_hydrophobic = 0
                current_consec = 0
                for aa in seq:
                    if aa in "FILVWY":
                        current_consec += 1
                        max_consec_hydrophobic = max(
                            max_consec_hydrophobic, current_consec
                        )
                    else:
                        current_consec = 0

                if max_consec_hydrophobic > 4:
                    sev = severity_score("LongHydrophobic")
                    violations.append(
                        {
                            "motif": "LongHydrophobic",
                            "pos": None,
                            "len": 0,
                            "severity": sev,
                            "details": f"{max_consec_hydrophobic} consecutive hydrophobic",
                        }
                    )
                    total_score += sev
        results[seq] = {"score": total_score, "violations": violations}
    return results


def compute_liability_metrics(sequence, liability_modality, liability_peptide_type):
    metrics = {}
    # check if sequence is valid
    if not sequence or len(sequence) == 0:
        raise ValueError(f"Sequence is empty: '{sequence}'")

    liability_results = compute_liability_scores(
        [sequence],
        modality=liability_modality,
        peptide_type=liability_peptide_type,
    )
    liability_data = liability_results[sequence]

    # Store liability metrics
    metrics["liability_score"] = liability_data["score"]
    metrics["liability_num_violations"] = len(liability_data["violations"])

    # Count violations by severity
    high_severity_violations = [
        v for v in liability_data["violations"] if v["severity"] >= 10
    ]
    medium_severity_violations = [
        v for v in liability_data["violations"] if 5 <= v["severity"] < 10
    ]
    low_severity_violations = [
        v for v in liability_data["violations"] if v["severity"] < 5
    ]

    metrics["liability_high_severity_violations"] = len(high_severity_violations)
    metrics["liability_medium_severity_violations"] = len(medium_severity_violations)
    metrics["liability_low_severity_violations"] = len(low_severity_violations)

    # Count violations by type
    violation_counts = {}
    for v in liability_data["violations"]:
        motif = v["motif"]
        violation_counts[motif] = violation_counts.get(motif, 0) + 1

    # Store individual violation type counts as metrics
    for motif, count in violation_counts.items():
        metrics[f"liability_{motif}_count"] = count

    # Add detailed violation information
    # Group violations by type for intelligent reporting
    violations_by_type = {}
    for v in liability_data["violations"]:
        motif = v["motif"]
        if motif not in violations_by_type:
            violations_by_type[motif] = []
        violations_by_type[motif].append(v)

    # Initialize default values for all motifs to ensure consistent dataframe columns
    # Use the full motif set for the configured modality/peptide_type so columns are consistent
    all_motifs = set(
        get_motif_set(
            modality=liability_modality,
            peptide_type=liability_peptide_type,
        ).keys()
    )
    for motif in all_motifs:
        # Initialize all possible fields with default values
        metrics[f"liability_{motif}_count"] = 0
        metrics[
            f"liability_{motif}_position"
        ] = -1  # use -1 for no position (keeps int dtype)
        metrics[f"liability_{motif}_length"] = 0
        metrics[f"liability_{motif}_severity"] = 0
        metrics[f"liability_{motif}_details"] = ""
        metrics[f"liability_{motif}_positions"] = ""
        metrics[f"liability_{motif}_num_positions"] = 0
        metrics[f"liability_{motif}_global_details"] = ""
        metrics[f"liability_{motif}_avg_severity"] = 0.0

    # Store detailed violation information
    for motif, motif_violations in violations_by_type.items():
        if len(motif_violations) == 1:
            # Single violation - store all details
            v = motif_violations[0]
            # Ensure position is an integer; use -1 for non-positional violations
            metrics[f"liability_{motif}_position"] = (
                int(v["pos"]) if v["pos"] is not None else -1
            )
            metrics[f"liability_{motif}_length"] = v["len"]
            metrics[f"liability_{motif}_severity"] = v["severity"]
            if "details" in v:
                metrics[f"liability_{motif}_details"] = v["details"]
            else:
                metrics[f"liability_{motif}_details"] = ""
        else:
            # Multiple violations - store summary information
            positions = [v["pos"] for v in motif_violations if v["pos"] is not None]
            global_violations = [v for v in motif_violations if v["pos"] is None]

            if positions:
                # Store position range for positional violations
                metrics[f"liability_{motif}_positions"] = (
                    f"{min(positions)}-{max(positions)}"
                )
                metrics[f"liability_{motif}_num_positions"] = len(positions)
            else:
                metrics[f"liability_{motif}_positions"] = ""
                metrics[f"liability_{motif}_num_positions"] = 0

            if global_violations:
                # Store details for global violations
                details = [
                    v.get("details", "") for v in global_violations if v.get("details")
                ]
                if details:
                    metrics[f"liability_{motif}_global_details"] = "; ".join(details)
                else:
                    metrics[f"liability_{motif}_global_details"] = ""
            else:
                metrics[f"liability_{motif}_global_details"] = ""

            # Store average severity
            avg_severity = sum(v["severity"] for v in motif_violations) / len(
                motif_violations
            )
            metrics[f"liability_{motif}_avg_severity"] = round(avg_severity, 1)

    # Add a comprehensive violation summary for easy interpretation
    violation_summary = []
    for motif, motif_violations in violations_by_type.items():
        count = len(motif_violations)
        if count == 1:
            v = motif_violations[0]
            if v["pos"] is not None:
                violation_summary.append(f"{motif}(pos{v['pos']},sev{v['severity']})")
            else:
                details = v.get("details", "")
                violation_summary.append(
                    f"{motif}({details},sev{v['severity']})"
                    if details
                    else f"{motif}(sev{v['severity']})"
                )
        else:
            positions = [v["pos"] for v in motif_violations if v["pos"] is not None]
            if positions:
                violation_summary.append(
                    f"{motif}x{count}(pos{min(positions)}-{max(positions)},sev{motif_violations[0]['severity']})"
                )
            else:
                violation_summary.append(
                    f"{motif}x{count}(sev{motif_violations[0]['severity']})"
                )

    metrics["liability_violations_summary"] = (
        "; ".join(violation_summary) if violation_summary else ""
    )
    return metrics

def compute_chi_outward(ca_coords, design_seq, classification):
    """
    Calculate the proportion of alternating outward aromatic/cation-pi contacts.
    Only counts Trp/Tyr aromatic pairs (homo- or hetero-) and Lys/Arg cation-pi contacts.
    Excludes Phe entirely.
    Returns a value in [0, 1] where 1 indicates perfect alternation.
    """
    import itertools
    import torch

    def is_valid_interaction(type_i, type_j):
        aromatic = {"W", "Y"}
        cationic = {"K", "R"}
        if type_i in aromatic and type_j in aromatic:
            return True
        if (type_i in aromatic and type_j in cationic) or (type_j in aromatic and type_i in cationic):
            return True
        return False

    outward_indices = [i for i, c in enumerate(classification) if c == "outward"]
    if len(outward_indices) < 2:
        return 0.0

    ca_outward = ca_coords[outward_indices]
    dist_matrix = torch.cdist(ca_outward, ca_outward)

    contacts = []
    for idx_i in range(len(outward_indices)):
        for idx_j in range(idx_i + 1, len(outward_indices)):
            if dist_matrix[idx_i, idx_j] < 8.0:
                i = outward_indices[idx_i]
                j = outward_indices[idx_j]
                if is_valid_interaction(design_seq[i], design_seq[j]):
                    contacts.append((i, j))

    if not contacts:
        return 0.0

    alternation = sum(1 for (i, j) in contacts if (j - i) % 2 == 1) / len(contacts)
    return float(alternation)
