#!/usr/bin/env python3
"""
This script orchestrates work. It sets up an output directory with yaml files of pipeline steps that need to be run, and launches processes that run the pipeline steps.

Mainly it:
1) **Writes to yaml files** when `configure_command(...)` is executed
   - For each `PipelineStep`, the resolved Hydra config is written to
     `OUTPUT/config/<step>.yaml`.
   - A manifest `OUTPUT/steps.yaml` is also written, listing the enabled steps
     and their config files in execution order.

2) **Executes from YAML** when `execute_command(...)` is executed
   - Each step is launched **as a subprocess** (`python main.py <config.yaml>`)
     unless `--no_subprocess` is set (not the default).
   - If `--no_subprocess` is specified, the config is instantiated in-process
     and the `Task.run(...)` method is called directly.

The actual code that is exectued in each pipeline step is found in `main.py` which a wrapper for running the .run() function of our `Task` class.
If you run the pipeline (for example via `boltzgen run design_spec.yaml ...`) then this function reads the yaml files of the individual pipeline steps and executes the pipeline steps.

The possible tasks (and code files you want to inspect to understand what they are running):
    - Predict src/boltzgen/task/predict/predict.py (GPU: Running BoltzGen diffusion, inverse folding, refolding, designfolding, or affinity prediction)
    - Analyze src/boltzgen/task/analyze/analyze.py (CPU: Compute CPU Metrics and aggregate metrics from GPU steps)
    - Filter src/boltzgen/task/filter/filter.py (CPU: Very fast (20s) computes ranking and writes final output files)
"""

from boltzgen.utils.quiet import quiet_startup

quiet_startup()

import collections
import json
import huggingface_hub
import argparse
from dataclasses import dataclass
import shlex
import subprocess
import os
import time
import math
import re
import shutil
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml
import hydra
import omegaconf
import torch

from boltzgen.data import const
from boltzgen.data.mol import load_canonicals
from boltzgen.data.parse.schema import YamlDesignParser
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.task.task import Task
from importlib.metadata import PackageNotFoundError, version as pkg_version

### Paths and constants ####
# Get the path to the project root (where main.py and configs/ are located)
# Since we're now in src/boltzgen/, we need to go up 3 levels
path_to_script = Path(__file__)
project_root = (
    path_to_script.parent.parent
)  # Go up from src/boltzgen/cli to project root
config_dir = project_root / "resources/config"
main_script = project_root / "resources/main.py"

step_names = [
    "design",
    "inverse_folding",
    "filter_sequences",
    "filter_identity_pairs",
    "design_folding",
    "folding",
    "affinity",
    "analysis",
    "filter_target_candidates",
    "prepare_counter_screens",
    "counter_screen_folding",
    "merge_counter_screen_metrics",
    "filtering",
]

### Protocol-specific configuration overrides (which can be overridden by user) ####
protocol_configs = {
    "protein-anything": {},  # base config corresponds to protein-anything
    "peptide-anything": {
        # Note that in inverse folding step we also avoid cysteines by default; this is implemented elsewhere.
        "analysis": ["largest_hydrophobic=false", "largest_hydrophobic_refolded=false"],
        "filtering": [
            "alpha=0.01",
            "refolding_rmsd_threshold=2",
        ],
    },
    "protein-small_molecule": {
        "analysis": ["affinity_metrics=true"],
        "filtering": ["use_affinity=true"],
    },
    "nanobody-anything": {
        "analysis": ["largest_hydrophobic=false", "largest_hydrophobic_refolded=false"],
        "filtering": [],
    },
    "antibody-anything": {
        "analysis": ["largest_hydrophobic=false", "largest_hydrophobic_refolded=false"],
        "filtering": [],
    },
    "protein-redesign": {
        # For redesigning/optimizing existing proteins (e.g., symmetric dimers)
        # where all chains may have designed residues. Skips design_folding and
        # uses design_mask (not chain_design_mask) for target/template definition.
        "folding": ["data.design_mask_templates=true"],
        "analysis": ["use_design_mask_for_target=true"],
        "filtering": [
            "metrics_override={design_to_target_iptm: null, neg_min_design_to_target_pae: null, design_ptm: null, plip_hbonds_refolded: null, plip_saltbridge_refolded: null, delta_sasa_refolded: null, plip_hbonds: null, plip_saltbridge: null, delta_sasa_original: null, design_residue_iptm: 1, iptm: 2, ptm: 3, neg_filter_rmsd_design: 4}",
        ],
    },
}
assert all(
    step_name in step_names for cfg in protocol_configs.values() for step_name in cfg
)


### Model checkpoints and other artifacts ####
ARTIFACTS: dict[str, tuple[str, str]] = {
    "design-diverse": (
        "huggingface:boltzgen/boltzgen-1:boltzgen1_diverse.ckpt",
        "model",
    ),
    "design-adherence": (
        "huggingface:boltzgen/boltzgen-1:boltzgen1_adherence.ckpt",
        "model",
    ),
    "inverse-fold": (
        "huggingface:boltzgen/boltzgen-1:boltzgen1_ifold.ckpt",
        "model",
    ),
    "folding": (
        "huggingface:boltzgen/boltzgen-1:boltz2_conf_final.ckpt",
        "model",
    ),
    "affinity": ("huggingface:boltzgen/boltzgen-1:boltz2_aff.ckpt", "model"),
    "moldir": ("huggingface:boltzgen/inference-data:mols.zip", "dataset"),
}


### CLI arguments ###
def add_configure_arguments(
    parser: argparse.ArgumentParser, *, output_required: bool = False
) -> None:
    # General configuration options
    p = parser.add_argument_group("general configuration")
    p.add_argument(
        "--protocol",
        type=str,
        choices=list(protocol_configs.keys()),
        default="protein-anything",
        help="Protocol to use for the design. This determines default settings and in some cases what steps "
        "are run. Default: %(default)s",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=output_required,
        help="Output directory for pipeline results",
    )
    p.add_argument(
        "--config",
        nargs="+",
        action="append",
        help="Override pipeline step configuration, in format <step_name> <arg1>=<value1> <arg2>=<value2> ..."
        "(example: '--config folding num_workers=4 trainer.devices=4'). Can be used multiple times.",
    )
    p.add_argument(
        "--devices",
        type=int,
        help="Number of devices to use. Default is all devices available.",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        help="Number of DataLoader worker processes.",
        default=1,
    )
    p.add_argument(
        "--config_dir",
        type=Path,
        help=f"Path to the directory of default config files. Default: %(default)s",
        default=config_dir,
    )
    p.add_argument(
        "--use_kernels",
        help="Whether to use kernels. One of 'auto', 'true', or 'false'. Default: %(default)s. "
        "If 'auto', will use kernels if the device capability is >= 8.",
        choices=["auto", "true", "false"],
        default="auto",
    )
    p.add_argument(
        "--moldir",
        type=str,
        help="Path to the moldir. Default: %(default)s",
        default=ARTIFACTS["moldir"][0],
    )
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse existing results across all steps. Generate only as many new designs are "
        "needed to achieve the specified total number of designs.",
    )
    p.add_argument(
        "--heteromer_counter_screen",
        "--heteromer-counter-screen",
        action="store_true",
        help="Run A-only and B-only homomer counter-screen folds for a two-chain heteromer design",
    )
    p.add_argument(
        "--ligand_counter_screen",
        "--ligand-counter-screen",
        "--apo_counter_screen",
        "--apo-counter-screen",
        action="store_true",
        help="Run ligand-free (apo) counter-screen folds for ligand-bearing assemblies to discover ligand-dependent complexes",
    )
    p.add_argument(
        "--piezo_counter_screen",
        "--piezo-counter-screen",
        action="store_true",
        help="Run tri-state tensile and compressive deformation counter-screens for piezoelectric evaluation",
    )
    p.add_argument(
        "--axial_strain",
        "--axial-strain",
        type=float,
        default=0.10,
        help=(
            "Strain amplitude for tension (+eps) and compression (-eps) "
            "in piezo screening (default: 0.10)"
        ),
    )
    p.add_argument(
        "--piezo_mode",
        "--piezo-mode",
        type=str,
        default="rigid_centroid",
        choices=["rigid_centroid", "affine"],
        help=(
            "Piezo deformation mode: 'rigid_centroid' (preserves helices) "
            "or 'affine' (1D scaling; default: rigid_centroid)"
        ),
    )
    p.add_argument(
        "--piezo_poisson_ratio",
        "--piezo-poisson-ratio",
        type=float,
        default=0.35,
        help=(
            "Effective Poisson ratio for transverse strain in piezo screening "
            "(default: 0.35)"
        ),
    )
    p.add_argument(
        "--max_partner_identity",
        "--max-partner-identity",
        type=float,
        default=0.5,
        help="Maximum allowed sequence identity between partners A and B before counter-screening (default: 0.5)",
    )
    p.add_argument(
        "--max_surviving_designs",
        "--max-surviving-designs",
        type=int,
        default=None,
        help="Maximum number of designs to keep after identity filtering to prevent expensive downstream counter-screening (default: keep all that pass)",
    )
    p.add_argument(
        "--target_max_rmsd",
        "--target-max-rmsd",
        type=float,
        default=None,
        help="Optional maximum local RMSD for target models before counter-screening (default: use the filtering RMSD threshold)",
    )
    p.add_argument(
        "--target_min_plddt",
        "--target-min-plddt",
        type=float,
        default=0.0,
        help="Minimum allowed average target pLDDT for target models before discarding without running counter-screens (default: 0.0)",
    )
    p.add_argument(
        "--max_target_candidates",
        "--max-target-candidates",
        type=int,
        default=None,
        help="Maximum number of ranked initial-screen candidates to advance to ligand counter-screen folding (default: keep all passing)",
    )
    p.add_argument(
        "--min_ligand_distance",
        "--min-ligand-distance",
        type=float,
        default=None,
        help="Minimum allowed pairwise distance in Angstroms between distinct ligand centers before counter-screening (default: None; recommended 3.5 for metalloproteins)",
    )

    p.add_argument(
        "--anti_correlation_strength",
        "--anti-correlation-strength",
        type=float,
        default=0.0,
        help="Strength of cross-partner anti-correlation applied during inverse folding (raw logit scale, default: 0.0, recommended: 20.0-50.0 when active)",
    )
    p.add_argument(
        "--anti_correlation_mode",
        "--anti-correlation-mode",
        type=str,
        default="exact",
        choices=["exact", "blosum62"],
        help="Mode for cross-partner anti-correlation penalty ('exact' for identity ban, 'blosum62' for similarity-weighted penalty)",
    )
    p.add_argument(
        "--anti_correlation_surface_only",
        "--anti-correlation-surface-only",
        action="store_true",
        default=False,
        help="Apply cross-partner anti-correlation only to surface (outward-facing) residues, leaving core residues unpenalized",
    )
    p.add_argument(
        "--partner_orientation",
        "--partner-orientation",
        type=str,
        default="auto",
        choices=["auto", "parallel", "antiparallel"],
        help="Partner strand orientation for identity filtering ('auto', 'parallel', 'antiparallel')",
    )
    p.add_argument(
        "--identity_filter_weight_core",
        "--identity-filter-weight-core",
        type=float,
        default=0.0,
        help="Weight for core residue identity in zoned partner identity filtering (default: 0.0)",
    )
    p.add_argument(
        "--identity_filter_weight_surface",
        "--identity-filter-weight-surface",
        type=float,
        default=1.0,
        help="Weight for surface residue identity in zoned partner identity filtering (default: 1.0)",
    )
    p.add_argument(
        "--identity_filter_zoned",
        "--identity-filter-zoned",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force enable or disable zoned identity filtering (default: auto for tape/sheet topologies)",
    )
    p.add_argument(
        "--double_tape_core_bias",
        "--double-tape-core-bias",
        type=float,
        default=0.0,
        help="Strength of inward core bias (boosts A,V,I,L,M,F,W; penalizes polar/charged) for double_tape (default: 0.0)",
    )
    p.add_argument(
        "--double_tape_aromatic_bias",
        "--double-tape-aromatic-bias",
        type=float,
        default=0.0,
        help="Strength of outward boost for Y, W on double_tape exterior (default: 0.0)",
    )
    p.add_argument(
        "--double_tape_polar_bias",
        "--double-tape-polar-bias",
        type=float,
        default=0.0,
        help="Strength of outward boost for R, K, D, E, N, Q, H, T, S on double_tape exterior (default: 0.0)",
    )
    p.add_argument(
        "--backbone_noise",
        "--backbone-noise",
        type=float,
        default=0.0,
        help="Std (A) of Gaussian noise added to all backbone atoms (N, CA, C, O) during inverse folding inference (default: 0.0; ProteinMPNN uses ~0.1-0.2)",
    )
    p.add_argument(
        "--background_unbias_strength",
        "--background-unbias-strength",
        type=float,
        default=0.0,
        help="Strength of removal of the natural amino acid background prior from inverse folding logits (default: 0.0; try 0.5-1.0)",
    )
    p.add_argument(
        "--top_p",
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling threshold for inverse folding (default: 1.0 = disabled)",
    )
    p.add_argument(
        "--max_helix_propensity_cost",
        "--max-helix-propensity-cost",
        type=float,
        default=None,
        help="Reject designs whose mean Pace & Scholtz helix propensity cost "
        "(kcal/mol per residue) exceeds this, before folding. A canonical "
        "designed helical peptide is near 0.25. Cheap triage: rejecting a "
        "sequence costs nothing, folding one costs a GPU-minute.",
    )
    p.add_argument(
        "--max_interior_proline",
        "--max-interior-proline",
        type=int,
        default=None,
        help="Reject designs with more than this many prolines away from the "
        "termini, before folding.",
    )
    p.add_argument(
        "--min_hydrophobic_moment",
        "--min-hydrophobic-moment",
        type=float,
        default=None,
        help="Reject designs whose Eisenberg hydrophobic moment at helical "
        "periodicity falls below this, before folding. A helical bundle needs "
        "an amphipathic face.",
    )
    p.add_argument(
        "--helix_propensity_bias",
        "--helix-propensity-bias",
        type=float,
        default=0.0,
        help="Bias inverse folding toward helix-forming residues at positions "
        "conditioned as helix (secondary_structure: H). Scales the Pace & Scholtz "
        "experimental helix propensity cost, in logit units: at 1.0 proline is "
        "penalised by 3.16 and glycine by 1.0 logits relative to alanine. "
        "0 disables (default). Measured dose-response on a C6 Zn hexamer "
        "(48 sequences per arm, identical backbones): mean helix cost "
        "0.331 / 0.307 / 0.293 / 0.267 at bias 0 / 1.5 / 4 / 8. Useful range "
        "is roughly 1.5-4: alanine has zero propensity cost, so a large bias "
        "collapses sequences toward poly-alanine, and above 4 the hydrophobic "
        "moment degrades (0.376 -> 0.340 from bias 0 to 8) -- a better helix "
        "but a worse amphipathic bundle. Pair it with "
        "--min_hydrophobic_moment, which rejects exactly that failure.",
    )
    p.add_argument(
        "--helix_bias_exempt",
        "--helix-bias-exempt",
        type=str,
        default=None,
        help="One-letter amino acids exempted from --helix_propensity_bias "
        "(e.g. 'HCDEM'). Metal-coordinating residues are poor helix formers, so "
        "exempting them keeps the helix bias from suppressing coordination sites. "
        "Defaults to the metal-coordinating set when the design contains a metal "
        "ligand.",
    )
    p.add_argument(
        "--repetition_penalty",
        "--repetition-penalty",
        type=float,
        default=0.0,
        help="Logit penalty per prior occurrence of an amino acid within the same chain during inverse folding (default: 0.0)",
    )

    # Design configuration options
    p = parser.add_argument_group("design")
    p.add_argument(
        "--num_designs",
        type=int,
        help="Number of total designs to generate. This commonly would be something like 10,000"
        "After generating 10,000 designs we then filter down to --budget many designs in the filter step",
        default=10000,
    )
    p.add_argument(
        "--diffusion_batch_size",
        type=int,
        default=1,
        help="Number of diffusion samples to generate per trunk run. Default: %(default)s. "
        "Each trunk run produces independent length and structural conditioning.",
    )
    p.add_argument(
        "--design_checkpoints",
        type=str,
        nargs="+",
        help="Path to the boltzgen checkpoint(s). One or more checkpoints are supported. Just specifying an individual path here will work."
        "Each will be used for an equal fraction of the designs. By default, two checkpoints are used. "
        "Default: %(default)s",
        default=[
            ARTIFACTS["design-diverse"][0],
            ARTIFACTS["design-adherence"][0],
        ],
    )
    p.add_argument(
        "--step_scale",
        type=str,
        help="Fixed step scale to use (e.g. 1.8). Default is to use a schedule",
        default=None,
    )
    p.add_argument(
        "--noise_scale",
        type=str,
        help="Fixed noise scale to use (e.g. 0.98). Default is to use a schedule",
        default=None,
    )
    p.add_argument(
        "--save_traj",
        action="store_true",
        help="Save diffusion coordinate trajectories (coords_traj) during design.",
    )
    p.add_argument(
        "--save_x0_traj",
        action="store_true",
        help="Save denoised coordinate trajectories (x0_coords_traj) during design.",
    )
    p.add_argument(
        "--traj_stride",
        type=int,
        default=1,
        help="Stride for subsampling trajectory frames saved to disk (default: 1).",
    )
    p.add_argument(
        "--traj_align",
        type=str,
        default=None,
        choices=["prev", "none"],
        help="Alignment mode for saved trajectories ('prev' or 'none', default: 'prev').",
    )
    p.add_argument(
        "--save_traj_npz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to save diffusion trajectories in compressed .npz format (default: True).",
    )

    # Inverse folding configuration options
    p = parser.add_argument_group("inverse folding")
    p.add_argument(
        "--skip_inverse_folding",
        action="store_true",
        help="Skip inverse folding step",
    )
    p.add_argument(
        "--inverse_fold_num_sequences",
        type=int,
        help="Number of sequences per backbone to generate in the inverse fold step. Default: %(default)s",
        default=1,
    )
    p.add_argument(
        "--inverse_fold_checkpoint",
        type=str,
        help="Path or huggingface repo and filename for the inverse fold checkpoint. Default: %(default)s",
        default=ARTIFACTS["inverse-fold"][0],
    )
    p.add_argument(
        "--inverse_fold_avoid",
        type=str,
        default=None,
        help="Disallowed residues as a string of one letter amino acid codes, e.g. 'KEC'. "
        "This is implemented at the inverse fold step, so it only affects results if inverse folding is "
        "enabled. Default: none for protein design, 'C' for peptide and antibody/nanobody design. Pass an empty list if you want Cysteins to be generated if you are using antibody/nanobody/peptide protocol",
    )
    p.add_argument(
        "--only_inverse_fold",
        action="store_true",
        help="Skip design step and only run inverse folding. Requires a fully specified structure.",
    )

    # Folding and affinity prediction configuration options
    p = parser.add_argument_group("folding and affinity prediction")
    p.add_argument(
        "--folding_checkpoint",
        type=str,
        help="Path to the folding checkpoint. Default: %(default)s",
        default=ARTIFACTS["folding"][0],
    )
    p.add_argument(
        "--affinity_checkpoint",
        type=str,
        help="Path to the affinity predictor checkpoint. Default: %(default)s",
        default=ARTIFACTS["affinity"][0],
    )

    # Filtering configuration options
    p = parser.add_argument_group("filtering")
    p.add_argument(
        "--budget",
        type=int,
        help="How many designs should be in the final diversity optimized set. This is used in the filtering step.",
        default=30,
    )
    p.add_argument(
        "--alpha",
        type=float,
        help="Trade-off for sequence diversity selection: 0.0=quality-only, 1.0=diversity-only. Default is "
        "0.01 (peptide-anything protocol) or 0.001 (other protocols).",
        default=None,
    )
    p.add_argument(
        "--filter_biased",
        choices=["true", "false"],
        help="Remove amino-acid composition outliers (deprecated). Default: %(default)s.",
        default="false",
    )
    p.add_argument(
        "--metrics_override",
        nargs="+",
        help="Per-metric inverse-importance weights for ranking. "
        "Format: metric_name=weight (e.g., plip_hbonds_refolded=4 delta_sasa_refolded=2). "
        "A larger value down-weights that metric's rank. Use 'metric_name=none' to remove a metric.",
        default=None,
    )
    p.add_argument(
        "--additional_filters",
        nargs="+",
        help="Extra hard filters. Format: feature>threshold or feature<threshold "
        "(e.g., 'design_ALA>0.3' 'design_GLY<0.2'). Use '>' if higher is better, '<' if lower is better. "
        "Make sure to single-quote the strings so your shell doesn't get confused by < and > characters.",
        default=None,
    )
    p.add_argument(
        "--size_buckets",
        nargs="+",
        help="Optional constraint for maximum number of designs in size ranges. "
        "Format: min-max:count (e.g., 10-20:5 20-30:10 30-40:5).",
        default=None,
    )
    p.add_argument(
        "--refolding_rmsd_threshold",
        "--refolding-rmsd-threshold",
        type=float,
        help="Threshold used for RMSD-based filters (lower is better).",
        default=None,
    )


def add_models_download_options(p: argparse.ArgumentParser) -> None:
    p = p.add_argument_group("model and data download options")
    p.add_argument(
        "--force_download",
        help="Force a (re)-download of models and data.",
        action="store_true",
        default=False,
    )
    p.add_argument(
        "--models_token",
        type=str,
        help="Secret token to use for our models hosting service (Hugging Face). Default: %(default)s",
        default=os.environ.get("HF_TOKEN"),
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Directory where downloaded models will be stored. Default: ~/.cache",
        default=None,
    )


def add_execute_core_arguments(p: argparse.ArgumentParser) -> None:
    p = p.add_argument_group("execution options")
    p.add_argument(
        "--no_subprocess",
        dest="subprocess",
        action="store_false",
        help="Run each step in the main process. Will cause issues when devices >1.",
        default=True,
    )
    p.add_argument(
        "--steps",
        nargs="+",
        choices=step_names,
        help="Run only the specified pipeline steps (default: run all steps)",
    )


def build_run_parser(subparsers) -> argparse.ArgumentParser:
    run_parser = subparsers.add_parser(
        "run",
        description="Boltzgen binder design pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="Run the binder design pipeline",
        epilog=__doc__,
    )
    group = run_parser.add_argument_group("design specification")
    group.add_argument(
        "design_spec",
        nargs="+",
        type=Path,
        help="Path(s) to design specification YAML file(s), or a directory containing prepared configs",
    )
    add_configure_arguments(run_parser, output_required=False)
    add_execute_core_arguments(run_parser)
    add_models_download_options(run_parser)
    return run_parser


def build_execute_parser(subparsers) -> argparse.ArgumentParser:
    execute_parser = subparsers.add_parser(
        "execute",
        description="Execute a pre-configured pipeline from a directory of config files",
        help="Run pipeline from pre-generated configuration files",
    )
    execute_parser.add_argument(
        "output",
        type=Path,
        help="Directory containing pre-configured pipeline files (generated by 'configure' command)",
    )
    add_execute_core_arguments(execute_parser)
    return execute_parser


def build_configure_parser(subparsers) -> argparse.ArgumentParser:
    configure_parser = subparsers.add_parser(
        "configure",
        description="Generate resolved pipeline configuration files without executing steps",
        help="Create configuration files for later execution",
    )
    group = configure_parser.add_argument_group("design specification")
    group.add_argument(
        "design_spec",
        nargs="+",
        type=Path,
        help="Path(s) to design specification YAML file(s)",
    )

    group = configure_parser.add_argument_group("steps to configure")
    group.add_argument(
        "--steps",
        nargs="+",
        choices=step_names,
        help="Configure only the specified pipeline steps (default: all steps)",
    )

    add_configure_arguments(configure_parser, output_required=True)
    add_models_download_options(configure_parser)

    configure_parser.set_defaults(subprocess=False)

    return configure_parser


def build_download_parser(subparsers) -> argparse.ArgumentParser:
    download_parser = subparsers.add_parser(
        "download",
        help="Download boltzgen model weights and supporting assets",
    )
    group = download_parser.add_argument_group(
        "artifacts to download (positional argument)"
    )
    group.add_argument(
        "artifacts",
        nargs="+",
        default=[],
        choices=sorted(ARTIFACTS.keys()) + ["all"],
        help="Subset of artifacts to download, or 'all' to download all artifacts.",
    )
    add_models_download_options(download_parser)
    return download_parser


def build_check_parser(subparsers) -> argparse.ArgumentParser:
    check_parser = subparsers.add_parser(
        "check",
        description="Check design specification files for validity and optionally output mmCIF",
        help="Validate design specification files",
    )
    check_parser.add_argument(
        "design_spec",
        nargs="+",
        type=Path,
        help="Path(s) to design specification YAML file(s)",
    )
    check_parser.add_argument(
        "--output",
        type=Path,
        help="Output directory to write mmCIF files (optional)",
    )
    check_parser.add_argument(
        "--moldir",
        type=str,
        help="Path to the moldir. Default: %(default)s",
        default=ARTIFACTS["moldir"][0],
    )

    add_models_download_options(check_parser)
    return check_parser


def build_merge_parser(subparsers) -> argparse.ArgumentParser:
    merge_parser = subparsers.add_parser(
        "merge",
        description="Merge multiple BoltzGen output directories so filtering can be rerun on the combined set.",
        help="Combine finished pipeline outputs into a single directory",
    )
    merge_parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="Paths to completed BoltzGen output directories (results of 'run' or 'execute')",
    )
    merge_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination directory for the merged outputs",
    )
    merge_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignored: kept temporarily for backwards compatibility. In all cases, the destination data is overwritten.",
    )
    return merge_parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="boltzgen",
        description="Boltzgen command line interface",
    )
    # Support: boltzgen -v / --version
    def get_package_version() -> str:
        try:
            return pkg_version("boltzgen")
        except PackageNotFoundError:
            return "unknown"
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"boltzgen {get_package_version()}",
        help="Print version and exit",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_run_parser(subparsers)
    build_configure_parser(subparsers)
    build_execute_parser(subparsers)
    build_download_parser(subparsers)
    build_check_parser(subparsers)
    build_merge_parser(subparsers)
    return parser


#### Commands ####
def run_command(args: argparse.Namespace) -> None:
    """
    Run the **complete binder design pipeline** end-to-end by running:
        1. `configure_command(args)` – generates the per-step YAML configurations.
        2. `execute_command(args)` – launches each pipeline step based on those YAMLs.

    Typical CLI usage:
        $ boltzgen run path/to/design.yaml --output out_dir --protocol protein-anything
    """
    # Validate required arguments for running from design specs
    if not args.output:
        print("No output directory specified. Exiting.")
        return

    print("\n=== Configuring pipeline ===")
    configure_command(args)

    print("\n=== Executing pipeline ===")
    execute_command(args)


def download_command(args: argparse.Namespace) -> list[Path]:
    """
    Download **BoltzGen model checkpoints and the molecules directory** (hosted on HuggingFace).

    Parameters
    ----------
    args.artifacts : list[str]
        List of artifact keys to download, or `["all"]` to fetch all available assets.
    args.models_token : str
        Optional authentication token for private model access (default: env var `HF_TOKEN`).
    args.cache : Path
        Cache directory for storing downloaded artifacts.

    Returns
    -------
    list[Path]
        Local file paths of successfully downloaded artifacts.

    Usually this is executed by `boltzgen run ...` but it can be used like:
        $ boltzgen download all
        $ boltzgen download design-diverse inverse-fold
    """
    selections = sorted(set(args.artifacts))
    if "all" in selections:
        selections = list(ARTIFACTS.keys())

    download_paths: list[Path] = []
    for name in selections:
        artifact, repo_type = ARTIFACTS[name]
        resolved_path = get_artifact_path(args, artifact, repo_type=repo_type)
        print(f"Downloading {name} to {resolved_path}")
        download_paths.append(resolved_path)

    return download_paths


def configure_command(args: argparse.Namespace) -> None:
    """
    Generate **resolved per-step YAML configuration files** for the binder-design pipeline.

    This command constructs a `BinderDesignPipeline` from user and protocol parameters,
    validates design specifications, and writes out all configuration files required for running the pipeline. It does NOT run the pipeline.

    Outputs
    -------
    * `<output_dir>/config/<step>.yaml` — fully resolved config for each pipeline step.
    * `<output_dir>/steps.yaml` — manifest of steps and config file paths.

    This stage does **not execute** any model code; it only prepares the YAMLs used by
    `execute_command(...)`.

    Usually this is executed by `boltzgen run ...` but it can be used like:
        $ boltzgen configure path/to/design.yaml --output out_dir --protocol peptide-anything
    """
    moldir = get_artifact_path(args, args.moldir, repo_type="dataset")
    mols = load_canonicals(moldir=moldir)

    # Setup output directory
    output_dir = args.output
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {output_dir}")
    else:
        print(f"Creating output directory: {output_dir}")
        output_dir.mkdir(parents=True)

    check_design_specs(args, moldir, mols)

    pipeline = BinderDesignPipeline(args, moldir)
    if args.steps is not None:
        pipeline.filter_steps(args.steps)

    pipeline.pretty_print()

    # Check that tasks can be instantiated
    for step in pipeline.steps:
        step.check()

    # Make the config subdir in output
    config_dir = output_dir / "config"
    if config_dir.exists():
        # Rename it to be previous-config-XXX
        counter = 1
        while config_dir.with_name(f"previous-config-{counter}").exists():
            counter += 1
        prev_config_dir = config_dir.with_name(f"previous-config-{counter}")
        print(f"Renaming existing config directory to {prev_config_dir}")
        config_dir.rename(prev_config_dir)
    config_dir.mkdir(parents=True)

    # Prepare step configurations and collect step info
    steps_info = []
    for step in pipeline.steps:
        config = step.get_config()
        config_filename = f"{step.name}.yaml"
        config_path = config_dir / config_filename
        with open(config_path, "w") as f:
            omegaconf.OmegaConf.save(config, f)

        # Add step info for steps.yaml (use relative path from output directory)
        steps_info.append(
            {"name": step.name, "config_file": str(config_path.relative_to(output_dir))}
        )

    # Write steps.yaml file
    steps_yaml_path = output_dir / "steps.yaml"
    steps_data = {"steps": steps_info}

    with open(steps_yaml_path, "w") as f:
        yaml.dump(steps_data, f, default_flow_style=False, sort_keys=False)

    print(f"Configuration complete. Configs written to {config_dir}")
    print(f"Steps manifest written to {steps_yaml_path}")


def check_command(args: argparse.Namespace) -> None:
    """
    Validate **design specification YAML files** and write cif file for visualization.

    This command parses input design specs using `YamlDesignParser`, verifies structure
    integrity, highlights unresolved residues, and  outputs colored mmCIF visualizations.

    Parameters
    ----------
    args.design_spec : list[Path]
        Input YAML file(s) describing the binder design.
    args.output : Path, optional
        Directory to write mmCIF outputs (optional).
    args.moldir : str
        Path or Hugging Face reference to the molecule dataset.

    Typical CLI usage:
        $ boltzgen check path/to/design.yaml --output checked/

    This function does **not** execute the pipeline — it only validates inputs.
    """
    moldir = get_artifact_path(args, args.moldir, repo_type="dataset")
    mols = load_canonicals(moldir=moldir)

    if args.output:
        output_dir = args.output
        if output_dir.exists():
            if not output_dir.is_dir():
                raise ValueError(
                    f"Output path exists and is not a directory: {output_dir}"
                )
        else:
            print(f"Creating output directory: {output_dir}")
            output_dir.mkdir(parents=True)

    check_design_specs(args, moldir, mols)


def execute_command(args: argparse.Namespace) -> None:
    """
    Execute a **pre-configured binder design pipeline** from a directory of YAML files.

    Reads the `steps.yaml` manifest written by `configure_command(...)` and executes
    each step sequentially, either in subprocesses or directly in-process.

    Options
    --------
    * `--no_subprocess` : Run in the main process instead of spawning Python subprocesses.
    * `--steps` : Restrict to specific pipeline steps.
    * `--reuse` : Skip recomputation for existing results.

    Expected directory structure (produced by `configure_command(...)`):
        output_dir/
            ├── config/
            │     ├── design.yaml
            │     ├── folding.yaml
            │     └── ...
            └── steps.yaml

    Usually this is executed by `boltzgen run ...` but it can be used like:
        $ boltzgen execute --output out_dir
    """
    config_dir = args.output

    if not config_dir.exists() or not config_dir.is_dir():
        raise FileNotFoundError(f"Configuration directory not found: {config_dir}")

    # Look for steps.yaml file
    steps_yaml_path = config_dir / "steps.yaml"
    if not steps_yaml_path.exists():
        raise FileNotFoundError(
            f"Steps manifest not found: {steps_yaml_path}. Run 'boltzgen configure' first."
        )

    # Load steps from steps.yaml
    with open(steps_yaml_path, "r") as f:
        steps_data = yaml.safe_load(f)

    if not isinstance(steps_data, dict) or "steps" not in steps_data:
        raise ValueError(f"Invalid steps.yaml format in {steps_yaml_path}")

    # Filter steps if specific steps are requested
    enabled_steps = set(args.steps) if args.steps else None
    has_existing_inverse_fold = (
        (config_dir / "intermediate_designs_inverse_folded").is_dir()
        and any((config_dir / "intermediate_designs_inverse_folded").glob("*.cif"))
    )
    has_existing_cs_inputs = any(
        (config_dir / d).is_dir() and any((config_dir / d).glob("*.cif"))
        for d in ("heteromer_counter_screens", "ligand_counter_screens")
    )
    has_existing_cs_folds = any(
        (config_dir / d / const.folding_dirname).is_dir()
        and any((config_dir / d / const.folding_dirname).glob("*.npz"))
        for d in ("heteromer_counter_screens", "ligand_counter_screens")
    )
    has_existing_analysis = (
        (config_dir / "intermediate_designs_inverse_folded").is_dir()
        and any(
            (config_dir / "intermediate_designs_inverse_folded").glob(
                "aggregate_metrics_*.csv"
            )
        )
    )
    if enabled_steps and "counter_screen_folding" in enabled_steps:
        required: set[str] = set()
        if not has_existing_cs_inputs:
            required.add("prepare_counter_screens")
            if not has_existing_inverse_fold:
                required.add("inverse_folding")
        missing = required - enabled_steps
        if missing:
            raise ValueError(
                "counter_screen_folding requires the pipeline steps: "
                + ", ".join(sorted(missing))
            )
    if (
        enabled_steps
        and "prepare_counter_screens" in enabled_steps
        and "inverse_folding" not in enabled_steps
        and not has_existing_inverse_fold
    ):
        raise ValueError("prepare_counter_screens requires inverse_folding")
    if (
        enabled_steps
        and "filter_identity_pairs" in enabled_steps
        and "inverse_folding" not in enabled_steps
        and not has_existing_inverse_fold
    ):
        raise ValueError("filter_identity_pairs requires inverse_folding")
    if enabled_steps and "merge_counter_screen_metrics" in enabled_steps:
        required_merge: set[str] = set()
        if not has_existing_analysis:
            required_merge.add("analysis")
        if not has_existing_cs_folds:
            required_merge.add("counter_screen_folding")
            if not has_existing_cs_inputs:
                required_merge.add("prepare_counter_screens")
        missing = required_merge - enabled_steps
        if missing:
            raise ValueError(
                "merge_counter_screen_metrics requires the pipeline steps: "
                + ", ".join(sorted(missing))
            )
    resolved_steps: List[Tuple[str, Path]] = []

    for step_info in steps_data["steps"]:
        step_name = step_info["name"]
        config_filename = step_info["config_file"]

        # Skip if this step is not in the enabled steps list
        if enabled_steps is not None and step_name not in enabled_steps:
            continue

        # Build full path to config file
        config_path = config_dir / config_filename
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        resolved_steps.append((step_name, config_path))

    if not resolved_steps:
        if enabled_steps:
            print(f"No matching steps found for: {', '.join(enabled_steps)}")
        else:
            print(f"No steps found in {steps_yaml_path}")
        return

    total_steps = len(resolved_steps)
    for index, (step_name, config_path) in enumerate(resolved_steps, start=1):
        print("**************************************************")
        print(f"Pipeline step {index} of {total_steps}: {step_name}")

        os.environ["BOLTZGEN_PIPELINE_PROGRESS"] = f"Step {index}/{total_steps}"
        os.environ["BOLTZGEN_PIPELINE_STEP"] = step_name

        if step_name == "counter_screen_folding":
            cs_dirs = [
                d
                for d in (
                    Path(args.output) / "ligand_counter_screens",
                    Path(args.output) / "heteromer_counter_screens",
                )
                if d.is_dir()
            ]
            if cs_dirs and not any(any(d.glob("*.cif")) for d in cs_dirs):
                print(
                    "No candidate designs passed the quality filter for counter-screening; "
                    "skipping counter_screen_folding."
                )
                continue

        start = time.time()
        if args.subprocess:
            command = [
                sys.executable,
                str(main_script),
                str(config_path),
            ]
            print(f"Running command: {shlex.join(command)}")
            subprocess.check_call(command)
        else:
            config = omegaconf.OmegaConf.load(config_path)
            task = hydra.utils.instantiate(config)
            if not isinstance(task, Task):
                raise TypeError("Config must be an instance of Task.")
            task.run(config)

        elapsed = time.time() - start
        print(f"✓ Step {step_name} completed successfully in {elapsed:.1f}s")

    if "BOLTZGEN_PIPELINE_PROGRESS" in os.environ:
        del os.environ["BOLTZGEN_PIPELINE_PROGRESS"]
    if "BOLTZGEN_PIPELINE_STEP" in os.environ:
        del os.environ["BOLTZGEN_PIPELINE_STEP"]


#### Pipeline implementation ####
@dataclass
class PipelineStep:
    name: str
    config_path: str
    args: List[str]

    def check(self):
        if self.name not in step_names:
            raise ValueError(
                f"Invalid step name: {self.name}. Available steps: {step_names}"
            )
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

    def get_config(self) -> omegaconf.DictConfig:
        config = omegaconf.OmegaConf.create({})
        config_file = omegaconf.OmegaConf.load(self.config_path)
        config = omegaconf.OmegaConf.merge(config, config_file)
        args_cfg = omegaconf.OmegaConf.from_dotlist(self.args)
        config = omegaconf.OmegaConf.merge(config, args_cfg)
        return config


class BinderDesignPipeline:
    """
    The class itself does **not** execute work or write files; instead it builds a
    structured list of `PipelineStep` objects (name + config path + dot-list args)
    corresponding to the selected protocol and user flags. Those steps are then:

    1) **Writtent to yaml files** when `configure_command(...)` is executed
       - For each `PipelineStep`, the resolved Hydra config is written to
         `OUTPUT/config/<step>.yaml`.
       - A manifest `OUTPUT/steps.yaml` is also written, listing the enabled steps
         and their config files in execution order.

    2) **Executed from YAML** when `execute_command(...)` is executed
       - Each step is launched **as a subprocess** (`python main.py <config.yaml>`)
         unless `--no_subprocess` is set (not the default).
       - If `--no_subprocess` is specified, the config is instantiated in-process
         and the `Task.run(...)` method is called directly.

    The actual code that is exectued in each pipeline step is found in `main.py` which a wrapper for running the .run() function of our `Task` class.
    If you run the pipeline (for example via `boltzgen run design_spec.yaml ...`) then this function reads the yaml files of the individual pipeline steps and executes the pipeline steps.

    The possible tasks are:
        - Predict src/boltzgen/task/predict/predict.py (GPU: Running BoltzGen diffusion, inverse folding, refolding, designfolding, or affinity prediction)
        - Analyze src/boltzgen/task/analyze/analyze.py (CPU: Compute CPU Metrics and aggregate metrics from GPU steps)
        - Filter src/boltzgen/task/filter/filter.py (CPU: Very fast (20s) computes ranking and writes final output files)

    Usage
    -----
    The class is constructed inside `configure_command(...)` and `run_command(...)`,
    not usually called directly by end users.

    Attributes
    ----------
    steps : list[PipelineStep]
        The ordered list of configured steps. Each entry carries the
        `name`, a `config_path` (base template under `--config_dir`), and a
        list of Hydra **dot-list** overrides that will be merged and written to YAML
        by `configure_command(...)`.

    Methods
    -------
    filter_steps(enabled_steps: list[str]) -> None
        Restrict the pipeline to a subset of steps (used by `--steps ...`).

    Notes
    -----
    * Subprocess execution sets environment variables
      `BOLTZGEN_PIPELINE_PROGRESS` and `BOLTZGEN_PIPELINE_STEP` for downstream
      logging/UX.
    * The pipeline distinguishes *where* configurations are **written** (in
      `configure_command`) from **how** they are **executed** (in `execute_command`).
      This separation makes it easy to tweak or re-run any step by editing the
      generated YAMLs.
    """

    def __init__(self, args: argparse.Namespace, moldir: Path):
        protocol = args.protocol
        if protocol not in protocol_configs:
            raise ValueError(
                f"Invalid protocol: {protocol}. Valid protocols: {list(protocol_configs.keys())}"
            )

        # Handle use_kernels argument
        cuda_available = torch.cuda.is_available()
        device_capability = (
            torch.cuda.get_device_capability() if cuda_available else (0, 0)
        )
        use_kernels = None
        if args.use_kernels == "auto":
            use_kernels = device_capability[0] >= 8
        elif args.use_kernels == "true":
            use_kernels = True
        elif args.use_kernels == "false":
            use_kernels = False
        else:
            raise ValueError(f"Invalid use_kernels value: {args.use_kernels}")
        print(f"Using kernels: {use_kernels} [device capability: {device_capability}]")

        protocol_config = protocol_configs[protocol]
        print(f"Config overrides for protocol {protocol}: {protocol_config}")

        # Separate protocol defaults from explicit user --config overrides so CLI
        # options (e.g. --refolding_rmsd_threshold, --alpha, --metrics_override)
        # take precedence over protocol defaults while explicit --config wins last.
        protocol_args_by_step = parse_config_args(protocol_config, None, step_names)
        user_config_args_by_step = parse_config_args({}, args.config, step_names)
        config_args_by_step = parse_config_args(
            protocol_config, args.config, step_names
        )

        if getattr(args, "piezo_counter_screen", False):
            raise ValueError(
                "--piezo_counter_screen is currently shelved/quarantined pending "
                "strained-template conditioning and real dipole extraction fixes."
            )
        if args.heteromer_counter_screen and getattr(args, "ligand_counter_screen", False):
            raise ValueError(
                "Cannot combine --heteromer_counter_screen and --ligand_counter_screen in one run."
            )

        topology = _resolve_material_topology(args)
        # Resolve material_layout.json once (if present next to design_spec[0] or via env)
        material_layout_path: Path | None = None
        if getattr(args, "design_spec", None):
            cand = args.design_spec[0].resolve().parent / "material_layout.json"
            if cand.exists():
                material_layout_path = cand
        if material_layout_path is None and os.environ.get("MAT_LAYOUT_FILE"):
            env_cand = Path(os.environ["MAT_LAYOUT_FILE"])
            if env_cand.exists():
                material_layout_path = env_cand

        # Counter-screen candidate culling uses the same effective local RMSD cutoff
        # as final filtering unless the caller explicitly sets --target_max_rmsd.
        target_max_rmsd = args.target_max_rmsd
        if target_max_rmsd is None:
            target_max_rmsd = _effective_refolding_rmsd_threshold(
                user_config_args_by_step.get("filtering", []),
                args.refolding_rmsd_threshold,
                topology=topology,
                protocol_filtering_args=protocol_args_by_step.get("filtering", []),
            )

        devices = (
            args.devices
            if args.devices is not None
            else (torch.cuda.device_count() if cuda_available else 1)
        )
        print(f"Using {devices} devices")

        self.steps = []
        if (
            (args.heteromer_counter_screen or getattr(args, "ligand_counter_screen", False))
            and args.skip_inverse_folding
        ):
            raise ValueError(
                "counter-screening requires inverse folding and cannot be combined with --skip_inverse_folding"
            )

        # Design generation
        output_dir = args.output / "intermediate_designs"
        print(f"Raw designs will be saved to: {output_dir}")
        effective_min_ligand_distance = getattr(args, "min_ligand_distance", None)
        if effective_min_ligand_distance is None and material_layout_path is not None:
            try:
                layout_data = json.loads(material_layout_path.read_text())
                ligand_entries = list(layout_data.get("ligands", [])) + [
                    c for c in layout_data.get("chains", []) if c.get("role") == "ligand"
                ]
                for lig in ligand_entries:
                    val = lig.get("min_ligand_distance", lig.get("min_distance"))
                    if val is not None:
                        effective_min_ligand_distance = float(val)
                        break
            except Exception:
                pass
        diffusion_batch_size = args.diffusion_batch_size
        if diffusion_batch_size is None:
            diffusion_batch_size = 1
        num_batches = math.ceil(args.num_designs / diffusion_batch_size)
        print(f"Using diffusion batch size: {diffusion_batch_size}")
        print(f"Number of diffusion batches: {num_batches}")

        # Configure design checkpoint arguments.
        checkpoint_args = []
        # First checkpoint is specified differently than others.
        first_checkpoint_path = get_artifact_path(args, args.design_checkpoints[0])
        checkpoint_args.append(f"checkpoint={first_checkpoint_path}")
        if len(args.design_checkpoints) > 1:
            fraction_per_checkpoint = 1.0 / len(args.design_checkpoints)
            checkpoint_args.append(
                f"override.checkpoints.first_checkpoint_num_samples={fraction_per_checkpoint}"
            )
            checkpoint_args.append(
                f"override.checkpoints.checkpoint_list=["
                + ",".join(
                    f"{{'checkpoint': {{'num_samples': {fraction_per_checkpoint}, 'path': '{get_artifact_path(args, checkpoint)}'}}}}"
                    for checkpoint in args.design_checkpoints[1:]
                )
                + "]"
            )
        design_step_and_noise_scale_args = []
        if args.step_scale is not None:
            design_step_and_noise_scale_args.append(
                f"override.diffusion_process_args.step_scale={args.step_scale}"
            )
            # Also disable the schedule when applying a fixed step scale
            design_step_and_noise_scale_args.append(
                f"override.step_scale_schedule=null"
            )
        if args.noise_scale is not None:
            design_step_and_noise_scale_args.append(
                f"override.diffusion_process_args.noise_scale={args.noise_scale}"
            )
            design_step_and_noise_scale_args.append(
                f"override.noise_scale_schedule=null"
            )

        if args.only_inverse_fold:
            exclude_residues = []
            if args.inverse_fold_avoid is None:
                inverse_fold_avoid = (
                    "C"
                    if protocol
                    in ["peptide-anything", "nanobody-anything", "antibody-anything"]
                    else ""
                )
            else:
                inverse_fold_avoid = args.inverse_fold_avoid

            for one_letter_code in inverse_fold_avoid:
                exclude_residues.append(const.prot_letter_to_token[one_letter_code])

            if len(exclude_residues) > 0:
                print(
                    f"Inverse fold will avoid the following residues: {exclude_residues}"
                )
            print(f"Inverse-folded designs will be saved to: {output_dir}")
            # Designs from inverse folding
            inverse_fold_args = [
                f"output={output_dir}",
                f"data.cfg.yaml_path=[{', '.join(str(s) for s in args.design_spec)}]",
                f"trainer.devices={devices}",
                f"data.cfg.multiplicity={getattr(args, 'inverse_fold_num_sequences', 1)}",
                f"data.cfg.skip_existing={args.reuse}",
                f"data.cfg.output_dir={output_dir}",
                f"override.use_kernels={use_kernels}",
                f"checkpoint={get_artifact_path(args, args.inverse_fold_checkpoint)}",
                f"data.cfg.moldir={moldir}",
                f"override.inverse_fold_args.inverse_fold_restriction=[{', '.join(exclude_residues)}]",
            ]
            inverse_fold_args.extend(_inverse_fold_bias_args(args, topology=topology))
            inverse_fold_args.extend(_inverse_fold_diversity_args(args))

            self.steps.append(
                PipelineStep(
                    name="inverse_folding",
                    config_path=args.config_dir / "inverse_fold_only.yaml",
                    args=inverse_fold_args + config_args_by_step.get("inverse_folding", []),
                )
            )
        else:
            # Designs from diffusion model
            design_traj_args = []
            if getattr(args, "save_traj", False):
                design_traj_args.append("writer.save_traj=True")
            if getattr(args, "save_x0_traj", False):
                design_traj_args.append("writer.save_x0_traj=True")
            if getattr(args, "traj_stride", 1) != 1:
                design_traj_args.append(f"writer.traj_stride={args.traj_stride}")
            if getattr(args, "traj_align", None) is not None:
                design_traj_args.append(f"writer.traj_align={args.traj_align}")
            if not getattr(args, "save_traj_npz", True):
                design_traj_args.append("writer.save_traj_npz=False")

            material_design_args = []
            if material_layout_path is not None:
                material_design_args.append(
                    f"override.diffusion_process_args.material_config_path={material_layout_path}"
                )

            self.steps.append(
                PipelineStep(
                    name="design",
                    config_path=args.config_dir / "design.yaml",
                    args=[
                        f"output={output_dir}",
                        f"data.cfg.yaml_path=[{', '.join(str(s) for s in args.design_spec)}]",
                        f"trainer.devices={devices}",
                        f"data.num_workers={args.num_workers}",
                        f"data.cfg.skip_existing={args.reuse}",
                        f"data.cfg.multiplicity={num_batches}",
                        f"diffusion_samples={diffusion_batch_size}",
                        f"override.use_kernels={use_kernels}",
                        f"data.cfg.moldir={moldir}",
                    ]
                    + material_design_args
                    + design_step_and_noise_scale_args
                    + design_traj_args
                    + checkpoint_args
                    + config_args_by_step["design"],
                )
            )

            # Inverse folding of diffusion-generated backbones.
            if not args.skip_inverse_folding:
                exclude_residues = []
                if args.inverse_fold_avoid is None:
                    inverse_fold_avoid = (
                        "C"
                        if protocol
                        in ["peptide-anything", "nanobody-anything", "antibody-anything"]
                        else ""
                    )
                else:
                    inverse_fold_avoid = args.inverse_fold_avoid

                for one_letter_code in inverse_fold_avoid:
                    exclude_residues.append(const.prot_letter_to_token[one_letter_code])

                if len(exclude_residues) > 0:
                    print(
                        f"Inverse fold will avoid the following residues: {exclude_residues}"
                    )

                input_dir = output_dir
                output_dir = args.output / "intermediate_designs_inverse_folded"
                print(f"Inverse-folded designs will be saved to: {output_dir}")
                inverse_fold_args = [
                    f"output={output_dir}",
                    f"data.design_dir={input_dir}",
                    f"data.cfg.multiplicity={args.inverse_fold_num_sequences}",
                    f"data.cfg.num_workers={args.num_workers}",
                    f"data.skip_existing={args.reuse}",
                    f"data.skip_existing_kind=inverse_fold",
                    f"override.use_kernels={use_kernels}",
                    f"checkpoint={get_artifact_path(args, args.inverse_fold_checkpoint)}",
                    f"data.cfg.moldir={moldir}",
                    f"trainer.devices={devices}",
                    f"override.inverse_fold_args.inverse_fold_restriction=[{', '.join(exclude_residues)}]",
                ]
                inverse_fold_args.extend(_inverse_fold_bias_args(args, topology=topology))
                inverse_fold_args.extend(_inverse_fold_diversity_args(args))

                self.steps.append(
                    PipelineStep(
                        name="inverse_folding",
                        config_path=args.config_dir / "inverse_fold.yaml",
                        args=inverse_fold_args + config_args_by_step["inverse_folding"],
                    )
                )

                # Cheap sequence triage before the expensive folding step.
                # Only scheduled when a threshold is actually requested, so the
                # default pipeline is unchanged.
                sequence_screen_args = [f"design_dir={output_dir}"]
                for cli_name, cfg_name in (
                    ("max_helix_propensity_cost", "max_helix_propensity_cost"),
                    ("max_interior_proline", "max_interior_proline"),
                    ("min_hydrophobic_moment", "min_hydrophobic_moment"),
                ):
                    value = getattr(args, cli_name, None)
                    if value is not None:
                        sequence_screen_args.append(f"{cfg_name}={value}")
                if (
                    len(sequence_screen_args) > 1
                    or config_args_by_step["filter_sequences"]
                ):
                    self.steps.append(
                        PipelineStep(
                            name="filter_sequences",
                            config_path=args.config_dir / "filter_sequences.yaml",
                            args=sequence_screen_args
                            + config_args_by_step["filter_sequences"],
                        )
                    )

        if args.heteromer_counter_screen and not args.skip_inverse_folding:
            source_dir = output_dir
            if len(args.design_spec) != 1:
                raise ValueError(
                    "heteromer counter-screening currently requires exactly one material design spec"
                )
            layout_path = args.design_spec[0].resolve().parent / "material_layout.json"
            counter_screen_dir = args.output / "heteromer_counter_screens"
            if not layout_path.exists():
                raise FileNotFoundError(
                    "heteromer counter-screening requires material_builder layout metadata: "
                    f"{layout_path}"
                )
            layout_metadata = json.loads(layout_path.read_text())
            heteromer_meta = layout_metadata.get("heteromer_screening", {})
            if not heteromer_meta.get("enabled"):
                raise ValueError(
                    "design spec layout does not enable heteromer counter-screening; "
                    "generate it with material_builder.py --heteromer_counter_screen"
                )
            topology_params = heteromer_meta.get("topology_params", {})
            topology = heteromer_meta.get("topology")
            if args.target_max_rmsd is None:
                target_max_rmsd = _effective_refolding_rmsd_threshold(
                    user_config_args_by_step.get("filtering", []),
                    args.refolding_rmsd_threshold,
                    topology=topology,
                    protocol_filtering_args=protocol_args_by_step.get("filtering", []),
                )
            filter_args = [
                f"design_dir={source_dir}",
                f"layout_path={layout_path}",
                f"moldir={moldir}",
                f"max_partner_identity={args.max_partner_identity}",
                f"max_surviving_designs={args.max_surviving_designs}",
                f"orientation={getattr(args, 'partner_orientation', 'auto')}",
                f"weight_core={getattr(args, 'identity_filter_weight_core', 0.0)}",
                f"weight_surface={getattr(args, 'identity_filter_weight_surface', 1.0)}",
            ]
            if getattr(args, "identity_filter_zoned", None) is not None:
                filter_args.append(f"zoned={args.identity_filter_zoned}")
            self.steps.append(
                PipelineStep(
                    name="filter_identity_pairs",
                    config_path=args.config_dir / "filter_identity_pairs.yaml",
                    args=filter_args,
                )
            )

        # Folding (preserve full fold.yaml keys_dict_out so iptm/ptm/design_* remain available;
        # disable target_templates for de novo material designs to avoid leaking designed ligand
        # pairwise distances into Boltz-2's TemplateModule).
        input_dir = output_dir
        folding_material_args = (
            ["data.target_templates=false"] if material_layout_path is not None else []
        )
        self.steps.append(
            PipelineStep(
                name="folding",
                config_path=args.config_dir / "fold.yaml",
                args=[
                    f"output={output_dir}",
                    f"data.design_dir={input_dir}",
                    f"trainer.devices={devices}",
                    f"data.cfg.num_workers={args.num_workers}",
                    f"data.skip_existing={args.reuse}",
                    f"data.skip_existing_kind=folded",
                    f"override.use_kernels={use_kernels}",
                    f"checkpoint={get_artifact_path(args, args.folding_checkpoint)}",
                    f"data.cfg.moldir={moldir}",
                ]
                + folding_material_args
                + config_args_by_step["folding"],
            )
        )

        # Design folding
        input_dir = output_dir
        do_design_folding = protocol in ["protein-anything", "protein-small_molecule"]
        if do_design_folding:
            self.steps.append(
                PipelineStep(
                    name="design_folding",
                    config_path=args.config_dir / "fold.yaml",
                    args=[
                        f"output={output_dir}",
                        f"data.design_dir={input_dir}",
                        f"trainer.devices={devices}",
                        f"data.cfg.num_workers={args.num_workers}",
                        f"data.skip_existing={args.reuse}",
                        f"data.skip_existing_kind=design_folded",
                        f"override.use_kernels={use_kernels}",
                        f"checkpoint={get_artifact_path(args, args.folding_checkpoint)}",
                        f"data.cfg.moldir={moldir}",
                        f"writer.designfolding=True",
                        f"data.cfg.return_designfolding=True",
                    ]
                    + config_args_by_step["design_folding"],
                )
            )

        # Affinity
        use_affinity = protocol in ["protein-small_molecule"]
        if use_affinity:
            self.steps.append(
                PipelineStep(
                    name="affinity",
                    config_path=args.config_dir / "affinity.yaml",
                    args=[
                        f"output={output_dir}",
                        f"data.design_dir={input_dir}",
                        f"trainer.devices={devices}",
                        f"data.cfg.num_workers={args.num_workers}",
                        f"data.skip_existing={args.reuse}",
                        f"data.skip_existing_kind=affinity",
                        f"override.use_kernels={use_kernels}",
                        f"checkpoint={get_artifact_path(args, args.affinity_checkpoint)}",
                        f"data.cfg.moldir={moldir}",
                    ]
                    + config_args_by_step["affinity"],
                )
            )

        # Analysis
        analysis_material_args = []
        if material_layout_path is not None:
            analysis_material_args.append(f"material_layout_path={material_layout_path}")
        if topology:
            analysis_material_args.append(f"material_topology={topology}")
        self.steps.append(
            PipelineStep(
                name="analysis",
                config_path=args.config_dir / "analysis.yaml",
                args=[
                    f"design_dir={input_dir}",
                    f"data.skip_existing={args.reuse}",
                    f"data.skip_existing_kind=analyzed",
                    f"data.cfg.moldir={moldir}",
                    f"designfolding_metrics={do_design_folding}",
                    f"heteromer_counter_screening={args.heteromer_counter_screen}",
                    f"delta_sasa_original={args.skip_inverse_folding}",
                    f"noncovalents_original={args.skip_inverse_folding}",
                    f"allatom_fold_metrics={args.skip_inverse_folding}",
                ]
                + analysis_material_args
                + config_args_by_step["analysis"],
            )
        )
        if args.heteromer_counter_screen and not args.skip_inverse_folding:
            filter_candidate_args = [
                f"design_dir={input_dir}",
                f"max_rmsd={target_max_rmsd}",
                f"min_complex_plddt={args.target_min_plddt}",
                f"topology={topology}",
            ]
            if effective_min_ligand_distance is not None:
                filter_candidate_args.append(f"min_ligand_distance={effective_min_ligand_distance}")
            self.steps.append(
                PipelineStep(
                    name="filter_target_candidates",
                    config_path=args.config_dir / "filter_target_candidates.yaml",
                    args=filter_candidate_args
                    + config_args_by_step["filter_target_candidates"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="prepare_counter_screens",
                    config_path=args.config_dir / "prepare_counter_screens.yaml",
                    args=[
                        f"input_dir={source_dir}",
                        f"output_dir={counter_screen_dir}",
                        f"layout_path={layout_path}",
                        f"topology={topology}",
                        f"copies={layout_metadata['copies']}",
                        f"moldir={moldir}",
                        f"candidates_path={input_dir}/counter_screen_candidates.json",
                        "topology_params=" + json.dumps(topology_params),
                    ]
                    + config_args_by_step["prepare_counter_screens"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="counter_screen_folding",
                    config_path=args.config_dir / "fold.yaml",
                    args=[
                        f"output={counter_screen_dir}",
                        f"data.design_dir={counter_screen_dir}",
                        "data.target_templates=false",
                        f"trainer.devices={devices}",
                        f"data.cfg.num_workers={args.num_workers}",
                        f"data.skip_existing={args.reuse}",
                        f"data.skip_existing_kind=folded",
                        "data.cfg.target_id_regex='^(.+)$'",
                        f"override.use_kernels={use_kernels}",
                        f"checkpoint={get_artifact_path(args, args.folding_checkpoint)}",
                        f"data.cfg.moldir={moldir}",
                        "keys_dict_out=[complex_plddt,protein_iptm,design_iptm,iptm,ptm,ligand_iptm,min_interaction_pae]",
                    ]
                    + config_args_by_step["counter_screen_folding"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="merge_counter_screen_metrics",
                    config_path=args.config_dir / "merge_counter_screen_metrics.yaml",
                    args=[
                        f"design_dir={input_dir}",
                        f"counter_screen_dir={args.output / 'heteromer_counter_screens'}",
                    ]
                    + config_args_by_step["merge_counter_screen_metrics"],
                )
            )

        if getattr(args, "ligand_counter_screen", False) and not args.skip_inverse_folding:
            source_dir = output_dir
            counter_screen_dir = args.output / "ligand_counter_screens"
            topology = _resolve_material_topology(args) or "cyclic"
            explicit_rmsd = (
                args.target_max_rmsd
                if args.target_max_rmsd is not None
                else args.refolding_rmsd_threshold
            )
            use_template_rmsd = explicit_rmsd is not None
            filter_candidate_args = [
                f"design_dir={input_dir}",
                f"max_rmsd={'null' if explicit_rmsd is None else explicit_rmsd}",
                f"use_template_rmsd={use_template_rmsd}",
                f"min_complex_plddt={args.target_min_plddt}",
                f"topology={topology}",
                "rank_initial_candidates=True",
            ]
            if getattr(args, "max_target_candidates", None) is not None:
                filter_candidate_args.append(
                    f"max_candidates={args.max_target_candidates}"
                )
            if effective_min_ligand_distance is not None:
                filter_candidate_args.append(f"min_ligand_distance={effective_min_ligand_distance}")
            self.steps.append(
                PipelineStep(
                    name="filter_target_candidates",
                    config_path=args.config_dir / "filter_target_candidates.yaml",
                    args=filter_candidate_args
                    + config_args_by_step["filter_target_candidates"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="prepare_counter_screens",
                    config_path=args.config_dir / "prepare_ligand_counter_screens.yaml",
                    args=[
                        f"input_dir={source_dir}",
                        f"output_dir={counter_screen_dir}",
                        f"moldir={moldir}",
                        f"candidates_path={input_dir}/counter_screen_candidates.json",
                    ]
                    + config_args_by_step["prepare_counter_screens"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="counter_screen_folding",
                    config_path=args.config_dir / "fold.yaml",
                    args=[
                        f"output={counter_screen_dir}",
                        f"data.design_dir={counter_screen_dir}",
                        "data.target_templates=false",
                        f"trainer.devices={devices}",
                        f"data.cfg.num_workers={args.num_workers}",
                        f"data.skip_existing={args.reuse}",
                        f"data.skip_existing_kind=folded",
                        "data.cfg.target_id_regex='^(.+)$'",
                        f"override.use_kernels={use_kernels}",
                        f"checkpoint={get_artifact_path(args, args.folding_checkpoint)}",
                        f"data.cfg.moldir={moldir}",
                        "keys_dict_out=[complex_plddt,protein_iptm,design_iptm,iptm,ptm,ligand_iptm,min_interaction_pae]",
                    ]
                    + config_args_by_step["counter_screen_folding"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="merge_counter_screen_metrics",
                    config_path=args.config_dir / "merge_counter_screen_metrics.yaml",
                    args=[
                        f"design_dir={input_dir}",
                        f"counter_screen_dir={counter_screen_dir}",
                    ]
                    + config_args_by_step["merge_counter_screen_metrics"],
                )
            )
        elif getattr(args, "piezo_counter_screen", False):
            counter_screen_dir = args.output / "piezo_counter_screens"
            source_dir = (
                input_dir / const.folding_dirname
                if (input_dir / const.folding_dirname).is_dir()
                else input_dir / "intermediate_designs"
            )
            self.steps.append(
                PipelineStep(
                    name="prepare_counter_screens",
                    config_path=args.config_dir / "prepare_piezo_counter_screens.yaml",
                    args=[
                        f"input_dir={source_dir}",
                        f"output_dir={counter_screen_dir}",
                        f"strain_amplitude={args.axial_strain}",
                        f"moldir={moldir}",
                        f"mode={getattr(args, 'piezo_mode', 'rigid_centroid')}",
                        f"poisson_ratio={getattr(args, 'piezo_poisson_ratio', 0.35)}",
                    ]
                    + config_args_by_step["prepare_counter_screens"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="counter_screen_folding",
                    config_path=args.config_dir / "fold.yaml",
                    args=[
                        f"output={counter_screen_dir}",
                        f"data.design_dir={counter_screen_dir}",
                        "data.target_templates=false",
                        f"trainer.devices={devices}",
                        f"data.cfg.num_workers={args.num_workers}",
                        f"data.skip_existing={args.reuse}",
                        f"data.skip_existing_kind=folded",
                        "data.cfg.target_id_regex='^(.+)$'",
                        f"override.use_kernels={use_kernels}",
                        f"checkpoint={get_artifact_path(args, args.folding_checkpoint)}",
                        f"data.cfg.moldir={moldir}",
                        "keys_dict_out=[complex_plddt,protein_iptm,design_iptm,iptm,ptm,ligand_iptm,min_interaction_pae]",
                    ]
                    + config_args_by_step["counter_screen_folding"],
                )
            )
            self.steps.append(
                PipelineStep(
                    name="merge_counter_screen_metrics",
                    config_path=args.config_dir / "merge_counter_screen_metrics.yaml",
                    args=[
                        f"design_dir={input_dir}",
                        f"counter_screen_dir={counter_screen_dir}",
                    ]
                    + config_args_by_step["merge_counter_screen_metrics"],
                )
            )

        # Filtering
        output_dir = args.output / "final_ranked_designs"
        print(f"Final ranked designs will be saved to: {output_dir}")

        # Build filter arguments
        filter_args = [
            f"design_dir={input_dir}",
            f"outdir={args.output}",
            f"from_inverse_folded={not args.skip_inverse_folding}",
            f"use_affinity={use_affinity}",
            f"filter_designfolding={do_design_folding}",
            f"budget={args.budget}",
        ]
        if args.heteromer_counter_screen:
            if topology == "double_tape":
                filter_args.append(
                    "metrics_override={delta_design_iptm_vs_homomer_max: 1, "
                    "delta_complex_plddt_vs_homomer_max: 1, "
                    "delta_protein_iptm_vs_homomer_max: 2, "
                    "double_tape_neatness_score: 1, "
                    "neg_lattice_rmsd_refolded: 1, "
                    "neg_global_rmsd: null, "
                    "design_to_target_iptm: null, design_ptm: null, "
                    "neg_min_design_to_target_pae: null, "
                    "h_bonds_per_interface_refolded: null, packing_density_refolded: null}"
                )
            else:
                filter_args.append(
                    "metrics_override={delta_design_iptm_vs_homomer_max: 1, "
                    "delta_complex_plddt_vs_homomer_max: 1, "
                    "delta_protein_iptm_vs_homomer_max: 2, "
                    "design_to_target_iptm: null, design_ptm: null, "
                    "neg_min_design_to_target_pae: null, "
                    "neg_lattice_rmsd_refolded: null, "
                    "h_bonds_per_interface_refolded: null, packing_density_refolded: null}"
                )
        elif getattr(args, "ligand_counter_screen", False):
            filter_args.append("ligand_counter_screen=True")
            explicit_filter_rmsd = (
                args.refolding_rmsd_threshold is not None
                or args.target_max_rmsd is not None
            )
            filter_args.append(
                f"drop_template_rmsd_filters={not explicit_filter_rmsd}"
            )
        elif getattr(args, "piezo_counter_screen", False):
            filter_args.append(
                "metrics_override={piezo_e33_mean: 1, polar_order_parameter: 1, "
                "min_strained_iptm: 1, design_iptm: 1}"
            )

        # Add optional filtering arguments
        if args.alpha is not None:
            filter_args.append(f"alpha={args.alpha}")
        if args.filter_biased is not None:
            filter_args.append(f"filter_biased={args.filter_biased}")
        if args.refolding_rmsd_threshold is not None:
            filter_args.append(
                f"refolding_rmsd_threshold={args.refolding_rmsd_threshold}"
            )
        elif target_max_rmsd is not None and not getattr(args, "ligand_counter_screen", False):
            filter_args.append(f"refolding_rmsd_threshold={target_max_rmsd}")
        if args.metrics_override is not None:
            parsed_metrics = parse_metrics_override(args.metrics_override)
            print(f"Filtering metrics override: {parsed_metrics}")
            filter_args.append(f"metrics_override={parsed_metrics}")
        extra_filters = []
        if args.additional_filters is not None:
            parsed_filters = parse_additional_filters(args.additional_filters)
            if parsed_filters:
                extra_filters.extend(parsed_filters)
        if effective_min_ligand_distance is not None:
            if not any(f.get("feature") == "min_ligand_distance" for f in extra_filters):
                extra_filters.append(
                    {
                        "feature": "min_ligand_distance",
                        "threshold": float(effective_min_ligand_distance),
                        "lower_is_better": False,
                    }
                )
        if extra_filters:
            print(f"Filtering additional filters: {extra_filters}")
            filter_args.append(f"additional_filters={extra_filters}")
        if args.size_buckets is not None:
            parsed_size_buckets = parse_size_buckets(args.size_buckets)
            print(f"Filtering size buckets: {parsed_size_buckets}")
            filter_args.append(f"size_buckets={parsed_size_buckets}")

        self.steps.append(
            PipelineStep(
                name="filtering",
                config_path=args.config_dir / "filtering.yaml",
                args=protocol_args_by_step["filtering"]
                + filter_args
                + user_config_args_by_step["filtering"],
            )
        )

    def filter_steps(self, enabled_steps: List[str]):
        self.steps = [s for s in self.steps if s.name in enabled_steps]

    def pretty_print(self):
        for i, step in enumerate(self.steps):
            print(f"[{i + 1}] {step.name:25s}")


### Misc utiltiies ###
def _inverse_fold_bias_args(
    args: argparse.Namespace, *, topology: str | None = None
) -> List[str]:
    """Hydra overrides for sequence bias and anti-correlation options."""
    out = []
    anti_corr = getattr(args, "anti_correlation_strength", 0.0)
    if anti_corr > 0.0 or getattr(args, "heteromer_counter_screen", False):
        strength = anti_corr if anti_corr > 0.0 else 20.0
        out.append("override.inverse_fold_args.heteromer_anti_correlation=True")
        out.append(f"override.inverse_fold_args.anti_correlation_strength={strength}")
        mode = getattr(args, "anti_correlation_mode", "exact")
        if mode != "exact":
            out.append(f"override.inverse_fold_args.anti_correlation_mode={mode}")
        if getattr(args, "anti_correlation_surface_only", False):
            out.append("override.inverse_fold_args.anti_correlation_surface_only=True")

    # Only apply double-tape-specific biases when topology is double_tape or unspecified
    allow_dt_bias = topology is None or topology == "double_tape"
    if allow_dt_bias and getattr(args, "double_tape_core_bias", 0.0) > 0.0:
        out.append(
            f"override.inverse_fold_args.double_tape_core_bias={args.double_tape_core_bias}"
        )
    if allow_dt_bias and getattr(args, "double_tape_aromatic_bias", 0.0) > 0.0:
        out.append(
            f"override.inverse_fold_args.double_tape_aromatic_bias={args.double_tape_aromatic_bias}"
        )
    if allow_dt_bias and getattr(args, "double_tape_polar_bias", 0.0) > 0.0:
        out.append(
            f"override.inverse_fold_args.double_tape_polar_bias={args.double_tape_polar_bias}"
        )
    return out


def _inverse_fold_diversity_args(args: argparse.Namespace) -> List[str]:
    """Hydra overrides for the inverse folding diversity options (only non-default)."""
    out = []
    if getattr(args, "helix_propensity_bias", 0.0) > 0.0:
        out.append(
            "override.inverse_fold_args.helix_propensity_bias="
            f"{args.helix_propensity_bias}"
        )
        exempt = getattr(args, "helix_bias_exempt", None)
        if exempt:
            out.append(
                f"override.inverse_fold_args.helix_bias_exempt={exempt}"
            )
    if getattr(args, "backbone_noise", 0.0) > 0.0:
        out.append(f"override.inverse_fold_args.backbone_noise={args.backbone_noise}")
    if getattr(args, "background_unbias_strength", 0.0) > 0.0:
        out.append(
            f"override.inverse_fold_args.background_unbias_strength={args.background_unbias_strength}"
        )
    if getattr(args, "top_p", 1.0) < 1.0:
        out.append(f"override.inverse_fold_args.top_p={args.top_p}")
    if getattr(args, "repetition_penalty", 0.0) > 0.0:
        out.append(
            f"override.inverse_fold_args.repetition_penalty={args.repetition_penalty}"
        )
    return out


def check_design_specs(args: argparse.Namespace, moldir: Path, mols: Dict[str, Any]):
    last_banner = ""
    for design_spec in args.design_spec:
        banner = f"************** Checking design spec: {design_spec} **************"
        last_banner = banner
        print(banner)
        check_design_spec(args, moldir, design_spec, mols)
    if last_banner:
        print("*" * len(last_banner))


def check_design_spec(
    args: argparse.Namespace, moldir: Path, design_spec: Path, mols: Dict[str, Any]
):
    """
    Validate a single design specification, color/annotate its structure, and
    write an mmCIF visualization.

    This function parses a YAML design spec with `YamlDesignParser`, applies visual
    annotations to the parsed structure (via B-factors and per-residue color features),
    reports unresolved residues/atoms, and writes a colored mmCIF file if `--output`
    was provided on the CLI.

    - Writes `<output>/<design_spec.stem>.cif` if `args.output` is set.

        * B-factor encodes design/binding (100 for designed, +80 if binding).
        * `design_color_features`: 1.0 for binding residues, 0.8 otherwise.

    Examples
    --------
    From the CLI (via the `check` subcommand):

        $ boltzgen check path/to/design.yaml --output checked/

    From Python:

        moldir = PATH TO MOLDIR
        mols = load_canonicals(moldir=moldir)
        check_design_spec(args, moldir, Path("design.yaml"), mols)
    """
    parser = YamlDesignParser(moldir)
    parsed = parser.parse_yaml(design_spec, mols, moldir)
    structure = parsed.structure
    design_info = parsed.design_info
    design_color_features = np.ones_like(design_info.res_binding_type) * 0.8
    design_color_features[design_info.res_binding_type.astype(bool)] = 1.0
    extract_mask = np.zeros(len(structure.residues), dtype=bool)
    for i, residue in enumerate(structure.residues):
        structure.atoms["bfactor"][
            residue["atom_idx"] : residue["atom_idx"] + residue["atom_num"]
        ] = 100 * design_info.res_design_mask[i] + 80 * design_info.res_binding_type[i]

        atom_positions = structure.atoms["coords"][
            residue["atom_idx"] : residue["atom_idx"] + residue["atom_num"]
        ]
        zero_position_count = ((atom_positions**2).sum(axis=1) < 1e-6).sum()
        if not zero_position_count == len(atom_positions):
            extract_mask[i] = True

    structure_write = structure
    if extract_mask.sum() > 0:
        structure_write = structure.extract_residues(structure, extract_mask)
        design_color_features = design_color_features[extract_mask]

    mmcif = to_mmcif(
        structure_write,
        design_coloring=True,
        color_features=design_color_features,
    )

    # Check for unresolved residues and atoms to log a warning
    unresolved_residues = (~structure.residues["is_present"]).nonzero()[0]
    unresolved_atoms = (~structure.atoms["is_present"]).nonzero()[0]

    print(f"Total designed residues: {design_info.res_design_mask.sum()}")

    if len(unresolved_residues) > 0 or len(unresolved_atoms) > 0:
        atom_to_residue = {}
        for residue_idx, residue in enumerate(structure.residues):
            start = residue["atom_idx"]
            end = start + residue["atom_num"]
            for i in range(start, end):
                atom_to_residue[i] = residue_idx

        residue_to_chain = {}
        residue_in_chain = {}
        for chain in structure.chains:
            start = chain["res_idx"]
            end = start + chain["res_num"]
            j = 1
            for i in range(start, end):
                residue_to_chain[i] = chain["name"]
                residue_in_chain[i] = j
                j += 1

        atom_to_chain = {}
        for chain in structure.chains:
            start = chain["atom_idx"]
            end = start + chain["atom_num"]
            for i in range(start, end):
                atom_to_chain[i] = chain["name"]

        msg = f"There are {len(unresolved_residues)} unresolved residues and {len(unresolved_atoms)} unresolved atoms in the target."
        print(msg)

    if args.output is not None:
        output_path = args.output / (design_spec.stem + ".cif")
    else:
        output_path = design_spec.stem + ".cif"
    with open(output_path, "w") as f:
        f.write(mmcif)
    print(f"Design specification visualization is written to {str(output_path)}")


def get_artifact_path(
    args, artifact: str, repo_type: str = "model", verbose: bool = True
) -> Path:
    """Get the local path to an artifact that is either a local file or hosted on Hugging Face."""
    if artifact.startswith("huggingface:"):
        try:
            _, repo_id, filename = artifact.split(":")
        except ValueError:
            raise ValueError(
                f"Invalid artifact: {artifact}. Expected format: huggingface:<repo_id>:<filename>"
            )
        result = huggingface_hub.hf_hub_download(
            repo_id,
            filename,
            repo_type=repo_type,
            library_name="boltzgen",
            force_download=args.force_download,
            token=args.models_token,
            cache_dir=args.cache,
        )
        result = Path(result)
    else:
        result = Path(artifact)
    if not result.exists():
        raise FileNotFoundError(f"Model not found: {result}")
    if verbose:
        print(f"Using {repo_type} artifact: {result}")
    return result


def parse_config_args(base_config, config_args, valid_step_names):
    config_args_by_step = collections.defaultdict(list)
    config_args_by_step.update(base_config)
    if config_args:
        for config in config_args:
            if len(config) < 2:
                raise ValueError(
                    f"Invalid config: {config}. Expected format: <step_name> <arg1>=<value1> <arg2>=<value2> ..."
                )
            step_name = config[0]
            if step_name not in valid_step_names:
                raise ValueError(
                    f"Invalid step name: {step_name}. Available steps: {valid_step_names}"
                )
            key_value_pairs = config[1:]
            config_args_by_step[step_name].extend(key_value_pairs)
    return config_args_by_step


def _resolve_material_topology(args: argparse.Namespace) -> str | None:
    """Resolve material topology from CLI args, material_layout.json, or environment."""
    topology = getattr(args, "topology", None)
    if topology:
        return str(topology)
    if getattr(args, "design_spec", None):
        try:
            candidate_layout = args.design_spec[0].resolve().parent / "material_layout.json"
            if candidate_layout.exists():
                layout_data = json.loads(candidate_layout.read_text())
                layout_top = layout_data.get("topology") or layout_data.get(
                    "heteromer_screening", {}
                ).get("topology")
                if layout_top:
                    return str(layout_top)
        except Exception:
            pass
    env_top = os.environ.get("MAT_TOPOLOGY")
    if env_top:
        return str(env_top)
    return None


def _effective_refolding_rmsd_threshold(
    filtering_config_args: List[str],
    cli_threshold: float | None,
    topology: str | None = None,
    protocol_filtering_args: List[str] | None = None,
) -> float:
    """Resolve the local RMSD cutoff used by final filtering.

    Precedence (lowest to highest):
    1. Topology default (5.0 A for sheet/tape materials, 2.5 A otherwise).
    2. Protocol default (e.g. peptide-anything -> 2.0 A).
    3. Explicit CLI ``--refolding_rmsd_threshold``.
    4. Explicit per-step ``--config filtering refolding_rmsd_threshold=...``.
    """
    is_sheet_tape = topology in {"double_tape", "linear_tape", "bilayer_sheet"}
    threshold = 5.0 if is_sheet_tape else 2.5
    if protocol_filtering_args:
        for override in protocol_filtering_args:
            key, separator, value = override.partition("=")
            if separator and key == "refolding_rmsd_threshold":
                threshold = float(value)
    if cli_threshold is not None:
        threshold = cli_threshold
    for override in filtering_config_args:
        key, separator, value = override.partition("=")
        if separator and key == "refolding_rmsd_threshold":
            threshold = float(value)
    return threshold


### Filtering argument parsing functions ####
def parse_metrics_override(value_list):
    """Parse metrics_override from key=value pairs."""
    if not value_list:
        return None

    metrics_override = {}
    for item in value_list:
        if "=" in item:
            key, value = item.split("=", 1)
            if value == "" or value.lower() == "none":
                metrics_override[key] = None  # Remove metric
            else:
                try:
                    metrics_override[key] = float(value)
                except ValueError:
                    raise ValueError(
                        f"Invalid weight value for metric '{key}': '{value}'. Must be a number."
                    )
        else:
            raise ValueError(
                f"Invalid metrics_override format: '{item}'. Use 'metric_name=weight' format."
            )
    return metrics_override


def parse_additional_filters(value_list):
    """Parse additional_filters from feature>threshold or feature<threshold format."""
    if not value_list:
        return None

    additional_filters = []
    for item in value_list:
        if ">" in item:
            feature, threshold_str = item.split(">", 1)
            try:
                threshold = float(threshold_str)
                additional_filters.append(
                    {
                        "feature": feature,
                        "threshold": threshold,
                        "lower_is_better": False,  # > means higher is better
                    }
                )
            except ValueError:
                raise ValueError(
                    f"Invalid threshold value: '{threshold_str}'. Must be a number."
                )
        elif "<" in item:
            feature, threshold_str = item.split("<", 1)
            try:
                threshold = float(threshold_str)
                additional_filters.append(
                    {
                        "feature": feature,
                        "threshold": threshold,
                        "lower_is_better": True,  # < means lower is better
                    }
                )
            except ValueError:
                raise ValueError(
                    f"Invalid threshold value: '{threshold_str}'. Must be a number."
                )
        else:
            raise ValueError(
                f"Invalid additional_filters format: '{item}'. Use 'feature>threshold' or 'feature<threshold' format."
            )
    return additional_filters


def parse_size_buckets(value_list):
    """Parse size_buckets from min-max:count format."""
    if not value_list:
        return None

    size_buckets = []
    for item in value_list:
        if ":" in item and "-" in item:
            range_part, count_str = item.split(":", 1)
            if "-" in range_part:
                min_str, max_str = range_part.split("-", 1)
                try:
                    min_size = int(min_str)
                    max_size = int(max_str)
                    count = int(count_str)
                    size_buckets.append(
                        {"num_designs": count, "min": min_size, "max": max_size}
                    )
                except ValueError as e:
                    if "invalid literal" in str(e):
                        raise ValueError(
                            f"Invalid size_buckets format: '{item}'. All values must be integers. Use 'min-max:count' format."
                        )
                    else:
                        raise e
            else:
                raise ValueError(
                    f"Invalid size_buckets format: '{item}'. Use 'min-max:count' format."
                )
        else:
            raise ValueError(
                f"Invalid size_buckets format: '{item}'. Use 'min-max:count' format."
            )
    return size_buckets


def merge_command(args: argparse.Namespace) -> None:
    """
    Merge multiple BoltzGen output directories into a single destination directory so
    the filtering step can be rerun over the combined set of designs.
    """

    def _merge_design_dir(
        sources: list[Path],
        run_tags: dict[Path, str],
        dir_name: str,
        dest_dir: Path,
        id_map: dict[tuple[Path, str], str],
    ) -> int:
        metrics_frames: list[pd.DataFrame] = []
        seq_frames: list[pd.DataFrame] = []
        per_target_frames: list[pd.DataFrame] = []
        merged_count = 0

        for root in sources:
            src_dir = root / dir_name
            if not src_dir.exists():
                continue

            run_tag = run_tags[root]
            source_mappings: list[tuple[str, str, str, str]] = []

            metrics_path = src_dir / "aggregate_metrics_analyze.csv"
            if metrics_path.exists():
                df = pd.read_csv(metrics_path)
                if not df.empty:
                    updated_rows = []
                    for _, row in df.iterrows():
                        if "id" not in row or "file_name" not in row:
                            raise ValueError(
                                "aggregate_metrics_analyze.csv must contain 'id' and 'file_name' columns."
                            )
                        original_id = str(row["id"])
                        original_file = str(row["file_name"])
                        key = (root, original_id)
                        new_id = id_map.setdefault(key, f"{run_tag}_{original_id}")
                        new_file = _make_new_file_name(original_file, new_id)
                        updated_rows.append(
                            {**row, "id": new_id, "file_name": new_file}
                        )
                        source_mappings.append(
                            (original_id, new_id, original_file, new_file)
                        )
                    metrics_frames.append(pd.DataFrame(updated_rows))
                    merged_count += len(source_mappings)
            else:
                known_ids = [
                    (orig, new_id)
                    for (src, orig), new_id in id_map.items()
                    if src == root
                ]
                for original_id, new_id in known_ids:
                    original_file = f"{original_id}.cif"
                    new_file = _make_new_file_name(original_file, new_id)
                    source_mappings.append(
                        (original_id, new_id, original_file, new_file)
                    )

            if not source_mappings:
                continue

            dest_dir.mkdir(parents=True, exist_ok=True)

            seq_path = src_dir / "ca_coords_sequences.pkl.gz"
            if seq_path.exists():
                seq_df = pd.read_pickle(seq_path)
                original_ids = [orig for orig, _, _, _ in source_mappings]
                seq_subset = seq_df[seq_df["id"].astype(str).isin(original_ids)].copy()
                if not seq_subset.empty:
                    id_lookup = {orig: new for orig, new, _, _ in source_mappings}
                    seq_subset["id"] = seq_subset["id"].astype(str).map(id_lookup)
                    seq_frames.append(seq_subset)

            per_target_path = src_dir / "per_target_metrics_analyze.csv"
            if per_target_path.exists():
                per_target_frames.append(pd.read_csv(per_target_path))

            for original_id, new_id, original_file, new_file in source_mappings:
                _copy_design_files(
                    src_dir=src_dir,
                    dest_dir=dest_dir,
                    original_id=original_id,
                    new_id=new_id,
                    original_file=original_file,
                    new_file=new_file,
                    include_refold=True,
                )

        if metrics_frames:
            pd.concat(metrics_frames, ignore_index=True).to_csv(
                dest_dir / "aggregate_metrics_analyze.csv", index=False
            )
        if seq_frames:
            pd.concat(seq_frames, ignore_index=True).to_pickle(
                dest_dir / "ca_coords_sequences.pkl.gz", compression="gzip"
            )
        if per_target_frames:
            pd.concat(per_target_frames, ignore_index=True).to_csv(
                dest_dir / "per_target_metrics_analyze.csv", index=False
            )

        return merged_count


    def _copy_design_files(
        src_dir: Path,
        dest_dir: Path,
        original_id: str,
        new_id: str,
        original_file: str,
        new_file: str,
        include_refold: bool,
    ) -> None:
        _copy_path(src_dir / original_file, dest_dir / new_file, required=True)
        _copy_path(
            src_dir / f"{original_id}.npz",
            dest_dir / f"{new_id}.npz",
            required=False,
        )
        _copy_path(
            src_dir / f"{original_id}_native.cif",
            dest_dir / f"{new_id}_native.cif",
            required=False,
        )
        _copy_path(
            src_dir / f"{original_id}_native.pdb",
            dest_dir / f"{new_id}_native.pdb",
            required=False,
        )
        if include_refold:
            _copy_path(
                src_dir / const.refold_cif_dirname / original_file,
                dest_dir / const.refold_cif_dirname / new_file,
                required=False,
            )
            _copy_path(
                src_dir / const.refold_design_cif_dirname / original_file,
                dest_dir / const.refold_design_cif_dirname / new_file,
                required=False,
            )


    def _make_new_file_name(original_file: str, new_id: str) -> str:
        path = Path(original_file)
        suffix = "".join(path.suffixes)
        return f"{new_id}{suffix}" if suffix else new_id


    def _slugify_run_tag(path: Path, index: int) -> str:
        slug = re.sub(r"[^0-9A-Za-z]+", "-", path.name).strip("-").lower()
        return slug or f"run{index}"


    def _copy_path(src: Path, dst: Path, *, required: bool) -> None:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            # Try to make a hard link if possible, otherwise copy
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        elif required:
            raise FileNotFoundError(f"Required file missing during merge: {src}")

    if not args.sources:
        raise ValueError("Provide at least one source directory to merge.")

    dest_root = args.output.expanduser().resolve()

    source_roots: list[Path] = []
    for src in args.sources:
        root = Path(src).expanduser().resolve()
        if root == dest_root:
            print(f"Skipping {root} as it is the destination directory")
            continue
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Source directory not found: {root}")
        source_roots.append(root)

    dest_root.mkdir(parents=True, exist_ok=True)

    run_tags = {
        root: _slugify_run_tag(root, idx + 1) for idx, root in enumerate(source_roots)
    }
    id_map: dict[tuple[Path, str], str] = {}

    total_designs = 0
    for dir_name in [
        "intermediate_designs_inverse_folded",
        "intermediate_designs",
    ]:
        dest_dir = dest_root / dir_name
        merged = _merge_design_dir(
            sources=source_roots,
            run_tags=run_tags,
            dir_name=dir_name,
            dest_dir=dest_dir,
            id_map=id_map,
        )
        if merged:
            total_designs += merged
            print(f"- merged {merged} designs into {dest_dir}")

    if total_designs == 0:
        print("No designs found to merge.")
    else:
        print("===============================================")
        print(f"Merged {len(source_roots)} source(s) into {dest_root}")
        print(f"Total designs available for filtering: {total_designs}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        run_command(args)
    elif args.command == "configure":
        configure_command(args)
    elif args.command == "execute":
        execute_command(args)
    elif args.command == "download":
        download_command(args)
    elif args.command == "check":
        check_command(args)
    elif args.command == "merge":
        merge_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
