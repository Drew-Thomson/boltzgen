import argparse
import os
import subprocess
import yaml
import glob
import datetime
from pathlib import Path
from boltzgen.model.modules.material_layout import expand_material_spec, write_layout
try:
    from boltzgen.task.filter.material_presets import format_metrics_override, format_additional_filters
except ModuleNotFoundError as exc:
    # The presets module is optional in older/source-only BoltzGen installs.
    # Topologies without a custom ranking preset (such as cyclic) can still use
    # the filtering defaults without it.
    if exc.name != "boltzgen.task.filter.material_presets":
        raise

    def format_metrics_override(topology):
        # 2.0A is way too strict for multi-chain assemblies; 5.0A is more reasonable for global topology
        return "refolding_rmsd_threshold=5.0"
    def format_additional_filters(topology, *args, **kwargs):
        return None
try:
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbx as pdbx
except ImportError:
    print("Biotite not found. Please ensure it's installed (pip install biotite).")

def get_chain_id(idx):
    res = ""
    while idx >= 0:
        res = chr(65 + (idx % 26)) + res
        idx = idx // 26 - 1
    return res

def generate_yaml_from_spec(
    num_copies,
    asym_unit_def,
    output_file="material_spec.yaml",
    *,
    heteromer_counter_screen=False,
    topology=None,
    topology_params=None,
    guidance_params=None,
    charge_bias_strength=None,
):
    entities, layout = expand_material_spec(
        num_copies,
        asym_unit_def,
        heteromer_screening=heteromer_counter_screen,
        topology=topology,
        topology_params=topology_params,
        guidance_params=guidance_params,
        charge_bias_strength=charge_bias_strength,
    )
    spec = {"entities": entities}
    output_path = Path(output_file).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(spec, f, sort_keys=False)
    layout_path = output_path.with_name("material_layout.json")
    write_layout(layout, layout_path)
    os.environ["MAT_LAYOUT_FILE"] = str(layout_path)
    print(f"Generated design spec: {output_path}")
    return str(output_path)

def main():
    parser = argparse.ArgumentParser(description="Build peptide materials using BoltzGen")
    parser.add_argument(
        "--config",
        nargs="+",
        action="append",
        default=None,
        help="YAML configuration file for the material, or pipeline step overrides in format '<step_name> <arg1>=<value1> ...'",
    )
    parser.add_argument(
        "--save_traj",
        action="store_true",
        help="Save diffusion coordinate trajectories (coords_traj) during design",
    )
    parser.add_argument(
        "--save_x0_traj",
        action="store_true",
        help="Save denoised coordinate trajectories (x0_coords_traj) during design",
    )
    parser.add_argument(
        "--traj_stride",
        type=int,
        default=None,
        help="Stride for subsampling trajectory frames saved to disk",
    )
    parser.add_argument(
        "--traj_align",
        type=str,
        default=None,
        choices=["prev", "none"],
        help="Alignment mode for saved trajectories ('prev' or 'none')",
    )
    parser.add_argument("--copies", type=int, default=4, help="Number of identical peptide chains")
    parser.add_argument("--length", type=int, default=15, help="Length of the peptide")
    parser.add_argument("--output_dir", type=str, default="material_out", help="Directory for BoltzGen outputs")
    parser.add_argument("--num_designs", type=int, default=1, help="Number of design candidates to generate")
    parser.add_argument("--diffusion_batch_size", type=int, default=1, help="Number of diffusion samples per trunk run (default: 1)")
    parser.add_argument("--asym_unit_size", type=int, default=1, help="Number of chains in the asymmetric unit")
    parser.add_argument("--topology", type=str, choices=["floating", "cyclic", "cylindrical", "linear_tape", "double_tape", "helical", "open_arc", "bilayer_sheet", "hexagonal_mesh", "nanotube", "multi_helical"], default="floating", help="Topology constraint during diffusion")
    parser.add_argument("--guidance_scale", type=float, default=1.0, help="Maximum strength of shape guidance in [0.0, 1.0] (default: 1.0)")
    parser.add_argument("--guidance_mode", type=str, choices=["decoupled", "unified"], default="decoupled", help="Guidance architecture: decoupled (noise-level sigma-scheduled COM/shape/ligand guidance with late release) or unified (default: decoupled)")
    parser.add_argument("--guidance_start", type=float, default=0.50, help="Legacy unified-mode diffusion time t in [0.0, 1.0] to start ramping symmetry guidance (default: 0.50)")
    parser.add_argument("--guidance_end", type=float, default=0.30, help="Legacy unified-mode diffusion time t in [0.0, 1.0] where guidance reaches full scale (default: 0.30)")
    parser.add_argument("--guidance_pos_start", type=float, default=0.85, help="Legacy t-based start time for COM guidance (superseded by sigma schedule in decoupled mode)")
    parser.add_argument("--guidance_pos_end", type=float, default=0.50, help="Legacy t-based end time for COM guidance")
    parser.add_argument("--guidance_shape_start", type=float, default=0.50, help="Legacy t-based start time for shape consensus guidance")
    parser.add_argument("--guidance_shape_end", type=float, default=0.30, help="Legacy t-based end time for shape consensus guidance")
    parser.add_argument("--guidance_sigma_pos_start", type=float, default=50.0, help="Noise level sigma (A) where COM guidance starts ramping in (default: 50.0)")
    parser.add_argument("--guidance_sigma_pos_peak", type=float, default=18.0, help="Noise level sigma (A) where COM guidance reaches full scale (default: 18.0)")
    parser.add_argument("--guidance_sigma_pos_taper", type=float, default=4.0, help="Noise level sigma (A) where COM guidance begins late release taper (default: 4.0)")
    parser.add_argument("--guidance_sigma_pos_release", type=float, default=1.5, help="Noise level sigma (A) where COM guidance reaches 0 for free refinement (default: 1.5)")
    parser.add_argument("--guidance_sigma_shape_start", type=float, default=18.0, help="Noise level sigma (A) where shape consensus starts ramping in (default: 18.0)")
    parser.add_argument("--guidance_sigma_shape_peak", type=float, default=8.0, help="Noise level sigma (A) where shape consensus reaches full scale (default: 8.0)")
    parser.add_argument("--guidance_sigma_shape_taper", type=float, default=3.5, help="Noise level sigma (A) where shape consensus begins late release taper (default: 3.5)")
    parser.add_argument("--guidance_sigma_shape_release", type=float, default=1.5, help="Noise level sigma (A) where shape consensus reaches 0 for free refinement (default: 1.5)")
    parser.add_argument("--guidance_sigma_lig_start", type=float, default=40.0, help="Noise level sigma (A) where ligand guidance starts ramping in (default: 40.0)")
    parser.add_argument("--guidance_sigma_lig_peak", type=float, default=12.0, help="Noise level sigma (A) where ligand guidance reaches full scale (default: 12.0)")
    parser.add_argument("--guidance_sigma_lig_taper", type=float, default=2.0, help="Noise level sigma (A) where ligand guidance begins early release taper (default: 2.0)")
    parser.add_argument("--guidance_sigma_lig_release", type=float, default=0.8, help="Noise level sigma (A) where ligand guidance reaches 0 so coordination forms freely (default: 0.8)")
    parser.add_argument("--guidance_mid", type=float, default=None, help="Intermediate transition point for multi-stage unified schedules")
    parser.add_argument("--guidance_early_scale", type=float, default=0.10, help="Guidance scale plateau for early gentle sampling phases (default: 0.10)")
    parser.add_argument("--guidance_schedule", type=str, choices=["cosine", "linear", "sigmoid", "constant", "two_stage", "gentle_early", "quadratic", "power"], default="cosine", help="Symmetry guidance ramp schedule (default: cosine)")
    parser.add_argument(
        "--strand_spacing",
        "--target_pitch",
        dest="strand_spacing",
        type=float,
        default=4.8,
        help="Target spacing between adjacent strands for tapes (default: 4.8 A)",
    )
    parser.add_argument("--layer_dist", type=float, default=10.0, help="Target distance between the two layers in double_tape (A)")
    parser.add_argument(
        "--layer_offset_z",
        type=float,
        default=None,
        help="Target longitudinal offset between the two layers in double_tape (A); defaults to 0.5 * strand_spacing",
    )
    parser.add_argument("--target_twist", type=float, default=0.0, help="Target axial twist per step for double_tape / linear_tape (degrees)")
    parser.add_argument("--twist_noise", type=float, default=0.0, help="Standard deviation of noise to add to the axial twist (degrees)")
    parser.add_argument("--target_radius", type=float, default=15.0, help="Target radius for cyclic/cylindrical/helical (A)")
    parser.add_argument("--target_dz", type=float, default=None, help="Target axial translation per chain for helical / nanotube tier pitch / cylindrical intra-unit stagger (A)")
    parser.add_argument("--target_angle", type=float, default=None, help="Target rotation angle per chain for helical / cylindrical (degrees)")
    parser.add_argument("--radius_noise", type=float, default=None, help="Standard deviation of noise to add to the cylinder radius (A); defaults to spacing_noise")
    parser.add_argument("--slide_noise", type=float, default=None, help="Standard deviation of noise to add to the intra-unit helix slide vector (A); defaults to spacing_noise")
    parser.add_argument("--arc_radius", type=float, default=100.0, help="Target radius of curvature for open_arc (A)")
    parser.add_argument("--target_arc_spacing", type=float, default=10.0, help="Target spacing between adjacent chains along the arc (A)")
    parser.add_argument("--target_cage_radius", type=float, default=None, help="Target cage radius (A); defaults to 20.0 for tetrahedral and 35.0 for octahedral cages")
    parser.add_argument("--grid_dim_x", type=int, default=2, help="Grid width for bilayer_sheet / hexagonal_mesh")
    parser.add_argument("--grid_dim_y", type=int, default=2, help="Grid height for bilayer_sheet / hexagonal_mesh")
    parser.add_argument("--row_pitch", type=float, default=10.0, help="In-plane row spacing for bilayer_sheet (A)")
    parser.add_argument("--pore_diameter", type=float, default=None, help="Target pore diameter for hexagonal_mesh (A)")
    parser.add_argument("--lattice_constant", type=float, default=None, help="Hexagonal lattice constant (A), alternative to --pore_diameter")
    parser.add_argument("--ring_size", type=int, default=4, help="K-mer ring size for nanotube")
    parser.add_argument("--num_tiers", type=int, default=4, help="Number of stacked nanotube tiers")
    parser.add_argument("--chiral_stagger", type=float, default=0.0, help="Per-tier nanotube rotation offset (degrees)")
    parser.add_argument("--num_starts", type=int, default=3, help="Number of strands for multi_helical")
    parser.add_argument("--spacing_noise", type=float, default=0.0, help="Standard deviation of noise to add to the spacing target (A)")
    parser.add_argument("--antiparallel_prob", type=float, default=0.0, help="Probability (0.0-1.0) of generating an antiparallel arrangement")
    parser.add_argument("--secondary_structure", type=str, default=None, help="Secondary structure constraint (H, S, L, or a full string)")
    parser.add_argument("--inverse_temp", type=float, default=0.1, help="Sampling temperature for inverse folding (higher = more diverse)")
    parser.add_argument("--seqs_per_backbone", type=int, default=1, help="Number of sequences to generate per structural backbone")
    parser.add_argument("--avoid_aa", type=str, default=None, help="String of amino acids to completely avoid (e.g. 'CWP'); pass '' to explicitly allow Cysteine")
    parser.add_argument("--aa_bias", type=str, default="", help="Amino acid bias string for ProteinMPNN (e.g. 'T:1.0,S:0.5,V:-0.5,I:-0.5')")
    parser.add_argument("--helix_propensity_bias", type=float, default=0.0, help="Bias inverse folding toward helix-forming residues at positions conditioned as helix. Scales the Pace & Scholtz helix propensity cost in logit units (try 1.0-2.0); 0 disables")
    parser.add_argument("--max_helix_propensity_cost", type=float, default=None, help="Reject designs above this mean Pace & Scholtz helix propensity cost (kcal/mol per residue) BEFORE folding. ~0.25 is a canonical helical peptide; measured designs average 0.45")
    parser.add_argument("--max_interior_proline", type=int, default=None, help="Reject designs with more than this many non-terminal prolines before folding")
    parser.add_argument("--min_hydrophobic_moment", type=float, default=None, help="Reject designs below this Eisenberg hydrophobic moment (helical periodicity) before folding")
    parser.add_argument("--helix_bias_exempt", type=str, default=None, help="One-letter amino acids exempt from --helix_propensity_bias (default: 'HCDEM' when the design contains a metal ligand, so coordination residues are not suppressed)")
    parser.add_argument("--ligand_inclusion_bias", type=float, default=0.0, help="Strength of the inward centripetal force for ligands during diffusion (default: 0.0)")
    parser.add_argument("--ligand_anchor_residue", type=str, default=None, help="Optional residue index (1-indexed) or 'random' to anchor non-axial ligands to parent protein (default: None = disabled/rigid carry)")
    parser.add_argument("--ligand_anchor_distance", type=float, default=4.0, help="Distance in Angstroms from C_alpha for anchored ligand (default: 4.0)")
    parser.add_argument("--ligand_anchor_direction", type=str, choices=["outward", "radial", "sidechain", "auto", "inward", "interface"], default="outward", help="Direction to project anchored ligand from C_alpha (default: outward)")
    parser.add_argument("--run", action="store_true", help="Execute BoltzGen after generating YAML")
    parser.add_argument(
        "--heteromer_counter_screen",
        "--heteromer-counter-screen",
        action="store_true",
        help="Design a two-chain heteromer with alternating partner identities and run homomer counter-screens",
    )
    parser.add_argument(
        "--ligand_counter_screen",
        "--ligand-counter-screen",
        "--apo_counter_screen",
        "--apo-counter-screen",
        action="store_true",
        help="Run ligand-free (apo) counter-screen folds for ligand-bearing assemblies to discover ligand-dependent complexes",
    )
    parser.add_argument(
        "--heteromer_charge_bias",
        "--heteromer-charge-bias",
        type=float,
        default=None,
        help="Strength of global charge complementarity bias applied to sequences during inverse folding (default: 0.5 when --heteromer_counter_screen is enabled, 0.0 otherwise)",
    )
    parser.add_argument(
        "--max_partner_identity",
        "--max-partner-identity",
        type=float,
        default=0.5,
        help="Maximum allowed sequence identity between partners A and B before counter-screening (default: 0.5)",
    )
    parser.add_argument(
        "--max_surviving_designs",
        "--max-surviving-designs",
        type=int,
        default=None,
        help="Maximum number of designs to keep after identity filtering to prevent expensive downstream counter-screening",
    )
    parser.add_argument(
        "--anti_correlation_strength",
        "--anti-correlation-strength",
        type=float,
        default=0.0,
        help="Strength of cross-partner anti-correlation applied during inverse folding (raw logit scale, default: 0.0, recommended: 20.0-50.0 when active)",
    )
    parser.add_argument(
        "--anti_correlation_mode",
        "--anti-correlation-mode",
        type=str,
        default="exact",
        choices=["exact", "blosum62"],
        help="Mode for cross-partner anti-correlation penalty ('exact' or 'blosum62')",
    )
    parser.add_argument(
        "--anti_correlation_surface_only",
        "--anti-correlation-surface-only",
        action="store_true",
        default=False,
        help="Apply cross-partner anti-correlation only to surface (outward-facing) residues, leaving core residues unpenalized",
    )
    parser.add_argument(
        "--partner_orientation",
        "--partner-orientation",
        type=str,
        default="auto",
        choices=["auto", "parallel", "antiparallel"],
        help="Partner strand orientation for identity filtering ('auto', 'parallel', 'antiparallel')",
    )
    parser.add_argument(
        "--identity_filter_weight_core",
        "--identity-filter-weight-core",
        type=float,
        default=0.0,
        help="Weight for core residue identity in zoned partner identity filtering (default: 0.0)",
    )
    parser.add_argument(
        "--identity_filter_weight_surface",
        "--identity-filter-weight-surface",
        type=float,
        default=1.0,
        help="Weight for surface residue identity in zoned partner identity filtering (default: 1.0)",
    )
    parser.add_argument(
        "--identity_filter_zoned",
        "--identity-filter-zoned",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force enable or disable zoned identity filtering (default: auto for tape/sheet topologies)",
    )
    parser.add_argument(
        "--target_max_rmsd",
        type=float,
        default=None,
        help="Optional maximum local RMSD for target models before counter-screening (default: use the filtering RMSD threshold)",
    )
    parser.add_argument(
        "--refolding_rmsd_threshold",
        "--refolding-rmsd-threshold",
        type=float,
        default=None,
        help="RMSD threshold for filtering (default: 2.0 for monomers, recommended 4.0-5.0 for materials)",
    )
    parser.add_argument(
        "--target_min_plddt",
        type=float,
        default=0.0,
        help="Minimum allowed average target pLDDT (0-1 scale) for target models before discarding (default: 0.0)",
    )
    parser.add_argument(
        "--max_target_candidates",
        "--max-target-candidates",
        type=int,
        default=None,
        help="Maximum number of ranked initial-screen candidates to advance to ligand counter-screen folding (default: keep all passing)",
    )
    parser.add_argument(
        "--min_ligand_distance",
        "--min-ligand-distance",
        type=float,
        default=None,
        help="Minimum allowed pairwise distance in Angstroms between distinct ligand centers before counter-screening (default: None; recommended 3.5 for metalloproteins)",
    )
    parser.add_argument(
        "--double_tape_core_bias",
        "--double-tape-core-bias",
        type=float,
        default=0.0,
        help="Strength of inward core bias (boosts A,V,I,L,M,F,W; penalizes polar/charged) for double_tape (default: 0.0)",
    )
    parser.add_argument(
        "--double_tape_aromatic_bias",
        "--double-tape-aromatic-bias",
        type=float,
        default=0.0,
        help="Strength of outward boost for Y, W on double_tape exterior (default: 0.0)",
    )
    parser.add_argument(
        "--double_tape_polar_bias",
        "--double-tape-polar-bias",
        type=float,
        default=0.0,
        help="Strength of outward boost for R, K, D, E, N, Q, H, T, S on double_tape exterior (default: 0.0)",
    )
    parser.add_argument(
        "--filter_composition",
        "--enable_composition_filters",
        action="store_true",
        default=False,
        help="Apply composition and solubility filters for double_tape (outward_aromatic_fraction, design_hydrophobicity, THR_fraction)",
    )
    parser.add_argument(
        "--enable_consecutive_hydrophobics",
        action="store_true",
        default=False,
        help="Enable max_consecutive_ilv_sheet <= 2 filtering for sheet/tape materials",
    )
    parser.add_argument(
        "--backbone_noise",
        type=float,
        default=0.0,
        help="Std (A) of Gaussian noise added to all backbone atoms during inverse folding (default: 0.0; try 0.1-0.2)",
    )
    parser.add_argument(
        "--background_unbias_strength",
        type=float,
        default=0.0,
        help="Strength of natural amino acid background prior removal during inverse folding (default: 0.0; try 0.5-1.0)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=1.0,
        help="Nucleus sampling threshold for inverse folding (default: 1.0 = disabled)",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=0.0,
        help="Per-occurrence logit penalty for repeated amino acids within a chain (default: 0.0)",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="Specific pipeline steps to run (e.g. '--steps design' to generate backbone topologies without the full design pipeline)",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        default=False,
        help="Reuse existing intermediate results across pipeline steps when resuming a run",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help="Directory where Hugging Face model checkpoints and datasets are cached",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Number of designs to select in the final diversity-optimized set",
    )
    parser.add_argument(
        "--design_checkpoints",
        "--design-checkpoints",
        nargs="+",
        default=None,
        help="One or more design checkpoint paths or Hugging Face specs to pass to boltzgen run",
    )
    parser.add_argument(
        "--num_workers",
        "--num-workers",
        type=int,
        default=None,
        help="Number of DataLoader worker processes forwarded to boltzgen run",
    )
    parser.add_argument(
        "--use_kernels",
        "--use-kernels",
        type=str,
        choices=["auto", "true", "false"],
        default=None,
        help="Whether to use cuEquivariance kernels ('auto', 'true', or 'false')",
    )
    parser.add_argument(
        "--piezo_screen",
        "--piezo-screen",
        action="store_true",
        default=False,
        help="Enable tri-state mechanical deformation screening for piezoelectric helical assemblies",
    )
    parser.add_argument(
        "--axial_strain",
        "--axial-strain",
        type=float,
        default=0.10,
        help="Strain amplitude for tension (+eps) and compression (-eps) in piezo screening (default: 0.10)",
    )
    parser.add_argument(
        "--piezo_mode",
        "--piezo-mode",
        type=str,
        default="rigid_centroid",
        choices=["rigid_centroid", "affine"],
        help="Piezo deformation mode: 'rigid_centroid' (preserves helices) or 'affine' (1D scaling; default: rigid_centroid)",
    )
    parser.add_argument(
        "--piezo_poisson_ratio",
        "--piezo-poisson-ratio",
        type=float,
        default=0.35,
        help="Effective Poisson ratio for transverse strain in piezo screening (default: 0.35)",
    )
    
    args = parser.parse_args()

    # Determine which options were explicitly supplied on the CLI so precedence is
    # strictly CLI > YAML config > parser defaults.
    import sys as _sys
    explicit_dests: set[str] = set()
    option_to_dest: dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            option_to_dest[opt] = action.dest
            norm_opt = opt.lstrip("-").replace("-", "_")
            option_to_dest[norm_opt] = action.dest
    for tok in _sys.argv[1:]:
        if tok.startswith("-"):
            opt_name = tok.split("=", 1)[0]
            if opt_name in option_to_dest:
                explicit_dests.add(option_to_dest[opt_name])

    config = {}
    step_config_overrides = []
    if args.config:
        for cfg_item in args.config:
            if len(cfg_item) == 1 and (
                cfg_item[0].endswith(".yaml")
                or cfg_item[0].endswith(".yml")
                or Path(cfg_item[0]).is_file()
            ):
                with open(cfg_item[0], "r") as f:
                    loaded = yaml.safe_load(f)
                    if isinstance(loaded, dict):
                        config = loaded
            else:
                step_config_overrides.append(cfg_item)

        if config:
            action_map = {action.dest: action for action in parser._actions}
            alias_map = {
                "exclude_aa": "avoid_aa",
                "exclude_residues": "avoid_aa",
                "target_pitch": "strand_spacing",
                "enable_composition_filters": "filter_composition",
                "apo_counter_screen": "ligand_counter_screen",
                "piezo_counter_screen": "piezo_screen",
            }
            for k, v in config.items():
                norm_k = k.replace("-", "_")
                if norm_k == "asym_unit":
                    continue
                target_dest = alias_map.get(norm_k, option_to_dest.get(norm_k, norm_k))
                if target_dest in explicit_dests:
                    continue
                if hasattr(args, target_dest):
                    action = action_map.get(target_dest)
                    if target_dest in {"steps", "design_checkpoints"} and isinstance(v, str):
                        v = [v]
                    elif target_dest in {"steps", "design_checkpoints"} and isinstance(v, list):
                        v = [str(item) for item in v]
                    elif action and action.type is not None and v is not None:
                        try:
                            v = action.type(v)
                        except (ValueError, TypeError) as e:
                            parser.error(f"Invalid value for config option '{k}': {e}")
                    setattr(args, target_dest, v)
                else:
                    print(f"WARNING: Ignoring unrecognized config key '{k}' in YAML config.")

    if args.secondary_structure:
        args.secondary_structure = args.secondary_structure.replace("E", "S").replace("e", "s")

    if "asym_unit" in config:
        asym_unit_def = config["asym_unit"]
    else:
        asym_unit_def = [{"type": "protein", "length": args.length, "secondary_structure": args.secondary_structure} for _ in range(args.asym_unit_size)]

    if args.heteromer_counter_screen and "asym_unit" not in config:
        parser.error(
            "--heteromer_counter_screen requires asym_unit with two distinct, fixed sequence entries"
        )

    protein_templates = [
        item for item in asym_unit_def if str(item.get("type", "protein")).lower() == "protein"
    ]
    args.asym_unit_size = len(protein_templates)
    if not protein_templates:
        parser.error("asym_unit must contain at least one protein template")

    supported_heteromer_topologies = {
        "cyclic",
        "cylindrical",
        "linear_tape",
        "double_tape",
        "open_arc",
        "helical",
    }
    if args.heteromer_counter_screen:
        if len(protein_templates) != 2:
            parser.error(
                "--heteromer_counter_screen requires exactly two protein templates"
            )
        if any(
            str(item.get("type", "protein")).lower() == "ligand"
            for item in asym_unit_def
        ):
            parser.error(
                "--heteromer_counter_screen does not support ligands in the asymmetric unit; "
                "ligand-mediated assembly is a ternary system and is unsuitable for the "
                "current protein-only homomer controls"
            )
        if args.topology not in supported_heteromer_topologies:
            parser.error(
                "--heteromer_counter_screen supports cyclic, cylindrical, linear_tape, "
                "double_tape, open_arc, and helical topologies"
            )
    if args.ligand_counter_screen:
        if not any(
            str(item.get("type", "protein")).lower() == "ligand"
            for item in asym_unit_def
        ):
            parser.error(
                "--ligand_counter_screen requires at least one ligand in the asymmetric unit"
            )
    is_heteromer_assembly = args.heteromer_counter_screen or (
        len(protein_templates) == 2 and args.topology in supported_heteromer_topologies
    )
    if is_heteromer_assembly:
        if args.topology == "double_tape":
            if args.copies % 4 != 0:
                parser.error(
                    f"double_tape with two protein templates requires --copies to be a multiple of 4; got {args.copies}"
                )
        elif args.copies % 2 != 0:
            parser.error(
                f"{args.topology} with two protein templates requires --copies to be an even number (multiple of 2); got {args.copies}"
            )
    else:
        if args.asym_unit_size > 1 and args.copies % args.asym_unit_size != 0:
            parser.error(
                f"--copies ({args.copies}) must be a multiple of the asymmetric unit protein count ({args.asym_unit_size})"
            )
        if args.topology == "double_tape" and args.copies % 2 != 0:
            parser.error(
                f"double_tape requires --copies to be an even number (multiple of 2); got {args.copies}"
            )

    if args.grid_dim_x < 1 or args.grid_dim_y < 1:
        parser.error("--grid_dim_x and --grid_dim_y must be positive")

    if args.target_dz is None:
        if args.topology == "nanotube":
            args.target_dz = 4.8
        elif args.topology == "cylindrical":
            args.target_dz = 0.0
        else:
            args.target_dz = 5.0

    if args.target_angle is None:
        if args.topology == "cylindrical":
            args.target_angle = 0.0
        else:
            args.target_angle = 30.0

    if args.ring_size < 1 or args.num_tiers < 1 or args.num_starts < 1:
        parser.error("--ring_size, --num_tiers, and --num_starts must be positive")

    if args.topology == "bilayer_sheet":
        if args.asym_unit_size != 1:
            parser.error("bilayer_sheet requires exactly one protein template per placement")
        expected_copies = 2 * args.grid_dim_x * args.grid_dim_y
        if args.copies != expected_copies:
            parser.error(
                f"bilayer_sheet requires --copies {expected_copies}; got {args.copies}"
            )
    if args.topology == "hexagonal_mesh":
        if args.asym_unit_size != 1:
            parser.error("hexagonal_mesh requires exactly one protein template per placement")
        expected_copies = 3 * args.grid_dim_x * args.grid_dim_y
        if args.copies != expected_copies:
            parser.error(
                f"hexagonal_mesh requires --copies {expected_copies}; got {args.copies}"
            )
        if args.pore_diameter is None and args.lattice_constant is None:
            parser.error("hexagonal_mesh requires --pore_diameter or --lattice_constant")
        if args.pore_diameter is not None and args.lattice_constant is not None:
            parser.error("specify only one of --pore_diameter or --lattice_constant")
        if args.lattice_constant is None and args.pore_diameter is not None:
            args.lattice_constant = args.pore_diameter + 10.0

    if args.topology == "nanotube":
        if args.asym_unit_size != 1:
            parser.error("nanotube requires exactly one protein template per placement")
        expected_copies = args.ring_size * args.num_tiers
        if args.copies != expected_copies:
            parser.error(
                f"nanotube requires --copies {expected_copies}; got {args.copies}"
            )
    if args.topology == "multi_helical":
        if args.asym_unit_size != 1:
            parser.error("multi_helical requires exactly one protein template per placement")
        if args.copies % args.num_starts != 0:
            parser.error(
                "multi_helical requires --copies divisible by --num_starts "
                f"({args.num_starts})"
            )

    if args.piezo_screen:
        parser.error(
            "--piezo_screen is currently shelved/quarantined pending strained-template "
            "conditioning and real dipole extraction fixes."
        )

    if args.output_dir == "material_out":
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"{args.output_dir}_{timestamp}"

    args.target_pitch = getattr(args, "strand_spacing", getattr(args, "target_pitch", 4.8))
    effective_charge_bias = (
        args.heteromer_charge_bias
        if args.heteromer_charge_bias is not None
        else (0.5 if args.heteromer_counter_screen else 0.0)
    )
    eff_asym_unit_size = 1 if is_heteromer_assembly else args.asym_unit_size

    # Keep MAT_* env vars synchronized for backward compatibility, while persisting
    # the canonical configuration inside material_layout.json.
    os.environ["MAT_TOPOLOGY"] = args.topology
    os.environ["MAT_GUIDANCE_MODE"] = str(args.guidance_mode)
    os.environ["MAT_GUIDANCE_SCALE"] = str(args.guidance_scale)
    os.environ["MAT_GUIDANCE_START"] = str(args.guidance_start)
    os.environ["MAT_GUIDANCE_END"] = str(args.guidance_end)
    os.environ["MAT_GUIDANCE_SCHEDULE"] = str(args.guidance_schedule)
    os.environ["MAT_GUIDANCE_POS_START"] = str(args.guidance_pos_start)
    os.environ["MAT_GUIDANCE_POS_END"] = str(args.guidance_pos_end)
    os.environ["MAT_GUIDANCE_SHAPE_START"] = str(args.guidance_shape_start)
    os.environ["MAT_GUIDANCE_SHAPE_END"] = str(args.guidance_shape_end)
    if args.guidance_mid is not None:
        os.environ["MAT_GUIDANCE_MID"] = str(args.guidance_mid)
    else:
        os.environ.pop("MAT_GUIDANCE_MID", None)
    os.environ["MAT_GUIDANCE_EARLY_SCALE"] = str(args.guidance_early_scale)
    os.environ["MAT_LIGAND_INCLUSION_BIAS"] = str(args.ligand_inclusion_bias)
    if args.ligand_anchor_residue is not None:
        os.environ["MAT_LIGAND_ANCHOR_RESIDUE"] = str(args.ligand_anchor_residue)
    else:
        os.environ.pop("MAT_LIGAND_ANCHOR_RESIDUE", None)
    os.environ["MAT_LIGAND_ANCHOR_DISTANCE"] = str(args.ligand_anchor_distance)
    os.environ["MAT_LIGAND_ANCHOR_DIRECTION"] = str(args.ligand_anchor_direction)
    os.environ["MAT_ASYM_UNIT_SIZE"] = str(eff_asym_unit_size)
    os.environ["MAT_TARGET_PITCH"] = str(args.target_pitch)
    os.environ["MAT_STRAND_SPACING"] = str(args.target_pitch)
    os.environ["MAT_TARGET_RADIUS"] = str(args.target_radius)
    os.environ["MAT_TARGET_DZ"] = str(args.target_dz)
    os.environ["MAT_TARGET_ANGLE"] = str(args.target_angle)
    os.environ["MAT_ARC_RADIUS"] = str(args.arc_radius)
    os.environ["MAT_TARGET_ARC_SPACING"] = str(args.target_arc_spacing)
    os.environ["MAT_SPACING_NOISE"] = str(args.spacing_noise)
    for env_k, val in [
        ("MAT_RADIUS_NOISE", args.radius_noise),
        ("MAT_SLIDE_NOISE", args.slide_noise),
        ("MAT_LAYER_OFFSET_Z", args.layer_offset_z),
        ("MAT_PORE_DIAMETER", args.pore_diameter),
        ("MAT_LATTICE_CONSTANT", args.lattice_constant),
    ]:
        if val is not None:
            os.environ[env_k] = str(val)
        else:
            os.environ.pop(env_k, None)
    os.environ["MAT_ANTIPARALLEL_PROB"] = str(args.antiparallel_prob)
    os.environ["MAT_LAYER_DIST"] = str(args.layer_dist)
    os.environ["MAT_TARGET_TWIST"] = str(args.target_twist)
    os.environ["MAT_TWIST_NOISE"] = str(args.twist_noise)
    os.environ["MAT_GRID_DIM_X"] = str(args.grid_dim_x)
    os.environ["MAT_GRID_DIM_Y"] = str(args.grid_dim_y)
    os.environ["MAT_ROW_PITCH"] = str(args.row_pitch)
    os.environ["MAT_RING_SIZE"] = str(args.ring_size)
    os.environ["MAT_NUM_TIERS"] = str(args.num_tiers)
    os.environ["MAT_CHIRAL_STAGGER"] = str(args.chiral_stagger)
    os.environ["MAT_NUM_STARTS"] = str(args.num_starts)
    os.environ.pop("MAT_LAYOUT_FILE", None)

    topology_params_dict = {
        "asym_unit_size": eff_asym_unit_size,
        "target_pitch": args.target_pitch,
        "strand_spacing": args.target_pitch,
        "target_radius": args.target_radius,
        "target_dz": args.target_dz,
        "target_angle": args.target_angle,
        "arc_radius": args.arc_radius,
        "target_arc_spacing": args.target_arc_spacing,
        "layer_dist": args.layer_dist,
        "layer_offset_z": args.layer_offset_z,
        "spacing_noise": args.spacing_noise,
        "radius_noise": args.radius_noise,
        "slide_noise": args.slide_noise,
        "target_twist": args.target_twist,
        "twist_noise": args.twist_noise,
        "antiparallel_prob": args.antiparallel_prob,
        "grid_dim_x": args.grid_dim_x,
        "grid_dim_y": args.grid_dim_y,
        "row_pitch": args.row_pitch,
        "pore_diameter": args.pore_diameter,
        "lattice_constant": args.lattice_constant,
        "ring_size": args.ring_size,
        "num_tiers": args.num_tiers,
        "chiral_stagger": args.chiral_stagger,
        "num_starts": args.num_starts,
    }
    guidance_params_dict = {
        "guidance_mode": args.guidance_mode,
        "guidance_scale": args.guidance_scale,
        "guidance_schedule": args.guidance_schedule,
        "guidance_start": args.guidance_start,
        "guidance_end": args.guidance_end,
        "guidance_mid": args.guidance_mid,
        "guidance_early_scale": args.guidance_early_scale,
        "guidance_pos_start": args.guidance_pos_start,
        "guidance_pos_end": args.guidance_pos_end,
        "guidance_shape_start": args.guidance_shape_start,
        "guidance_shape_end": args.guidance_shape_end,
        "guidance_sigma_pos_start": args.guidance_sigma_pos_start,
        "guidance_sigma_pos_peak": args.guidance_sigma_pos_peak,
        "guidance_sigma_pos_taper": args.guidance_sigma_pos_taper,
        "guidance_sigma_pos_release": args.guidance_sigma_pos_release,
        "guidance_sigma_shape_start": args.guidance_sigma_shape_start,
        "guidance_sigma_shape_peak": args.guidance_sigma_shape_peak,
        "guidance_sigma_shape_taper": args.guidance_sigma_shape_taper,
        "guidance_sigma_shape_release": args.guidance_sigma_shape_release,
        "guidance_sigma_lig_start": args.guidance_sigma_lig_start,
        "guidance_sigma_lig_peak": args.guidance_sigma_lig_peak,
        "guidance_sigma_lig_taper": args.guidance_sigma_lig_taper,
        "guidance_sigma_lig_release": args.guidance_sigma_lig_release,
        "ligand_inclusion_bias": args.ligand_inclusion_bias,
        "ligand_anchor_residue": args.ligand_anchor_residue,
        "ligand_anchor_distance": args.ligand_anchor_distance,
        "ligand_anchor_direction": args.ligand_anchor_direction,
    }

    spec_output_path = Path(args.output_dir) / "material_spec.yaml"
    yaml_file = generate_yaml_from_spec(
        args.copies,
        asym_unit_def,
        output_file=str(spec_output_path),
        heteromer_counter_screen=args.heteromer_counter_screen,
        topology=args.topology,
        topology_params=topology_params_dict,
        guidance_params=guidance_params_dict,
        charge_bias_strength=effective_charge_bias,
    )

    if args.run:
        asym_size = eff_asym_unit_size
        n_units = args.copies if is_heteromer_assembly else args.copies // args.asym_unit_size
        if "asym_unit" in config:
            print(f"Running BoltzGen with {args.copies} total chains ({n_units} asymmetric units of size {asym_size})...")
        else:
            print(f"Running BoltzGen with {args.copies} total chains of length {args.length}...")
        print(f"Topology constraint: {args.topology} (Asym Unit Size: {asym_size})")

        cmd = [
            "boltzgen", "run", yaml_file,
            "--output", args.output_dir,
            "--protocol", "peptide-anything",
            "--num_designs", str(args.num_designs),
            "--diffusion_batch_size", str(args.diffusion_batch_size),
            "--inverse_fold_num_sequences", str(args.seqs_per_backbone),
            "--config", "inverse_folding", f"override.inverse_fold_args.sampling_temperature={args.inverse_temp}"
        ]
        eff_target_rmsd = (
            args.target_max_rmsd
            if args.target_max_rmsd is not None
            else getattr(args, "refolding_rmsd_threshold", None)
        )
        eff_filter_rmsd = (
            getattr(args, "refolding_rmsd_threshold", None)
            if getattr(args, "refolding_rmsd_threshold", None) is not None
            else args.target_max_rmsd
        )
        if eff_target_rmsd is not None:
            cmd.extend(["--target_max_rmsd", str(eff_target_rmsd)])
        if eff_filter_rmsd is not None:
            cmd.extend(["--refolding_rmsd_threshold", str(eff_filter_rmsd)])

        if args.heteromer_counter_screen:
            cmd.append("--heteromer_counter_screen")
            if hasattr(args, "max_partner_identity"):
                cmd.extend(["--max_partner_identity", str(args.max_partner_identity)])
            if hasattr(args, "max_surviving_designs") and args.max_surviving_designs is not None:
                cmd.extend(["--max_surviving_designs", str(args.max_surviving_designs)])
            if hasattr(args, "target_min_plddt"):
                cmd.extend(["--target_min_plddt", str(args.target_min_plddt)])

        if args.ligand_counter_screen:
            cmd.append("--ligand_counter_screen")
            if hasattr(args, "target_min_plddt"):
                cmd.extend(["--target_min_plddt", str(args.target_min_plddt)])
            if getattr(args, "max_target_candidates", None) is not None:
                cmd.extend(["--max_target_candidates", str(args.max_target_candidates)])
            if getattr(args, "min_ligand_distance", None) is not None:
                cmd.extend(["--min_ligand_distance", str(args.min_ligand_distance)])
        elif getattr(args, "min_ligand_distance", None) is not None:
            cmd.extend(["--min_ligand_distance", str(args.min_ligand_distance)])

        if getattr(args, "anti_correlation_strength", 0.0) > 0.0:
            cmd.extend(["--anti_correlation_strength", str(args.anti_correlation_strength)])
        if (
            getattr(args, "anti_correlation_strength", 0.0) > 0.0
            or args.heteromer_counter_screen
        ) and getattr(args, "anti_correlation_mode", "exact") != "exact":
            cmd.extend(["--anti_correlation_mode", str(args.anti_correlation_mode)])

        if getattr(args, "anti_correlation_surface_only", False):
            cmd.append("--anti_correlation_surface_only")
        if getattr(args, "partner_orientation", "auto") != "auto":
            cmd.extend(["--partner_orientation", str(args.partner_orientation)])
        if getattr(args, "identity_filter_weight_core", 0.0) != 0.0:
            cmd.extend(["--identity_filter_weight_core", str(args.identity_filter_weight_core)])
        if getattr(args, "identity_filter_weight_surface", 1.0) != 1.0:
            cmd.extend(["--identity_filter_weight_surface", str(args.identity_filter_weight_surface)])
        if getattr(args, "identity_filter_zoned", None) is not None:
            cmd.append(f"--{'identity-filter-zoned' if args.identity_filter_zoned else 'no-identity-filter-zoned'}")

        # All double_tape_*_bias options now default to 0.0, so forwarding non-zero
        # values only applies when explicitly requested by the user.
        if getattr(args, "double_tape_core_bias", 0.0) > 0.0:
            cmd.extend(["--double_tape_core_bias", str(args.double_tape_core_bias)])
        if getattr(args, "double_tape_aromatic_bias", 0.0) > 0.0:
            cmd.extend(["--double_tape_aromatic_bias", str(args.double_tape_aromatic_bias)])
        if getattr(args, "double_tape_polar_bias", 0.0) > 0.0:
            cmd.extend(["--double_tape_polar_bias", str(args.double_tape_polar_bias)])
        if getattr(args, "backbone_noise", 0.0) > 0.0:
            cmd.extend(["--backbone_noise", str(args.backbone_noise)])
        if getattr(args, "background_unbias_strength", 0.0) > 0.0:
            cmd.extend(["--background_unbias_strength", str(args.background_unbias_strength)])
        if getattr(args, "top_p", 1.0) < 1.0:
            cmd.extend(["--top_p", str(args.top_p)])
        if getattr(args, "repetition_penalty", 0.0) > 0.0:
            cmd.extend(["--repetition_penalty", str(args.repetition_penalty)])
        if getattr(args, "helix_propensity_bias", 0.0) > 0.0:
            cmd.extend(
                ["--helix_propensity_bias", str(args.helix_propensity_bias)]
            )
        # Pre-folding sequence triage thresholds.
        for flag in (
            "max_helix_propensity_cost",
            "max_interior_proline",
            "min_hydrophobic_moment",
        ):
            value = getattr(args, flag, None)
            if value is not None:
                cmd.extend([f"--{flag}", str(value)])

        # Only pass standalone topology metrics_override when no counter-screen preset owns ranking
        if not args.heteromer_counter_screen and not args.ligand_counter_screen:
            material_filtering_override = format_metrics_override(args.topology)
            if material_filtering_override is not None:
                cmd.extend(["--config", "filtering", material_filtering_override])

        additional_filters_override = format_additional_filters(
            args.topology,
            enable_consecutive_hydrophobics=getattr(args, "enable_consecutive_hydrophobics", False),
            is_heteromer=is_heteromer_assembly,
            enable_composition_filters=getattr(args, "filter_composition", False),
        )
        if additional_filters_override is not None:
            cmd.extend(["--config", "filtering", additional_filters_override])

        # Metal-bearing assemblies allow Cysteine by default unless user explicitly specifies avoid_aa
        metal_ccds = {
            "ZN", "CU", "CU1", "CU2", "FE", "FE2", "CO", "NI", "MN", "MG", "CA",
            "CD", "HG", "AG", "AU", "PT", "PB", "PD", "RU", "MO", "W", "V", "CR",
            "SR", "BA", "K", "NA", "LI", "AL", "GA", "IN", "TB", "EU", "GD", "YB",
            "SM", "LA", "CE", "ND", "HO", "ER", "LU",
        }
        has_metal_ligand = any(
            str(item.get("type", "protein")).lower() == "ligand"
            and str(item.get("ccd", "")).strip().upper() in metal_ccds
            for item in asym_unit_def
        )
        if args.avoid_aa is not None:
            cmd.extend(["--inverse_fold_avoid", args.avoid_aa])
        elif has_metal_ligand:
            cmd.extend(["--inverse_fold_avoid", ""])

        # His and Cys are poor helix formers, so an unqualified helix-propensity
        # bias would suppress exactly the residues a metal site needs. Exempt the
        # coordinating set by default whenever the design carries a metal.
        if getattr(args, "helix_propensity_bias", 0.0) > 0.0:
            helix_exempt = getattr(args, "helix_bias_exempt", None)
            if helix_exempt is None and has_metal_ligand:
                helix_exempt = "HCDEM"
            if helix_exempt:
                cmd.extend(["--helix_bias_exempt", helix_exempt])

        if args.aa_bias:
            cmd.extend(
                ["--config", "inverse_folding", f"override.inverse_fold_args.aa_bias={args.aa_bias}"]
            )
        if getattr(args, "save_traj", False):
            cmd.append("--save_traj")
        if getattr(args, "save_x0_traj", False):
            cmd.append("--save_x0_traj")
        if getattr(args, "traj_stride", None) is not None:
            cmd.extend(["--traj_stride", str(args.traj_stride)])
        if getattr(args, "traj_align", None) is not None:
            cmd.extend(["--traj_align", str(args.traj_align)])

        if getattr(args, "reuse", False):
            cmd.append("--reuse")
        if getattr(args, "cache", None) is not None:
            cmd.extend(["--cache", str(args.cache)])
        if getattr(args, "budget", None) is not None:
            cmd.extend(["--budget", str(args.budget)])
        if getattr(args, "design_checkpoints", None):
            ckpts = (
                [args.design_checkpoints]
                if isinstance(args.design_checkpoints, str)
                else [str(c) for c in args.design_checkpoints]
            )
            cmd.extend(["--design_checkpoints"] + ckpts)
        if getattr(args, "num_workers", None) is not None:
            cmd.extend(["--num_workers", str(args.num_workers)])
        if getattr(args, "use_kernels", None) is not None:
            cmd.extend(["--use_kernels", str(args.use_kernels)])

        for override in step_config_overrides:
            cmd.extend(["--config"] + override)

        if getattr(args, "steps", None):
            steps_list = [args.steps] if isinstance(args.steps, str) else list(args.steps)
            cmd.extend(["--steps"] + steps_list)

        try:
            subprocess.run(cmd, check=True)
            print("BoltzGen run completed successfully.")

            output_cifs = glob.glob(os.path.join(args.output_dir, "final_ranked_designs", "final_*_designs", "*.cif"))
            if not output_cifs:
                output_cifs = glob.glob(os.path.join(args.output_dir, "intermediate_designs_inverse_folded", "refold_cif", "*.cif"))
            if not output_cifs:
                output_cifs = glob.glob(os.path.join(args.output_dir, "intermediate_designs", "*.cif"))

            import pandas as pd
            metrics_csvs = glob.glob(os.path.join(args.output_dir, "final_ranked_designs", "final_designs_metrics_*.csv"))
            if not metrics_csvs:
                metrics_csvs = glob.glob(os.path.join(args.output_dir, "final_ranked_designs", "metrics_*.csv"))
            if metrics_csvs:
                df = pd.read_csv(metrics_csvs[0])
                if "max_rank" in df.columns:
                    df = df.sort_values("max_rank")
                print("\n--- TOP RESULTS BY COMPOSITE METRICS ---")
                cols_to_print = [
                    "id",
                    "max_rank",
                    "holo_apo_rmsd",
                    "complex_plddt",
                    "ligand_iptm",
                    "ligand_min_coord_number",
                    "ligand_min_coord_n_chains",
                    "sym_d3_broken_polar_ligands",
                    "sym_suggest_double_ligands",
                    "neg_lattice_rmsd_refolded",
                    "design_to_target_iptm",
                ]
                available_cols = [c for c in cols_to_print if c in df.columns]
                print(df[available_cols].head(10).to_string(index=False))
            elif output_cifs:
                print(f"Generated {len(output_cifs)} design structure(s): {', '.join([os.path.basename(c) for c in output_cifs[:5]])}{'...' if len(output_cifs) > 5 else ''}")
            else:
                print("No output metrics CSV found.")

        except subprocess.CalledProcessError as e:
            print(f"Error running BoltzGen: {e}")
            raise SystemExit(e.returncode) from e

if __name__ == "__main__":
    main()
