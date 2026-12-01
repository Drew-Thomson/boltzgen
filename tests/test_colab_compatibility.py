import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_material_screen.ipynb"


@pytest.mark.parametrize(
    ("cuda_available", "capability", "precision", "expected"),
    [
        (True, (7, 5), "bf16-mixed", "32-true"),
        (True, (7, 5), "bf16", "32-true"),
        (True, (8, 9), "bf16-mixed", "bf16-mixed"),
        (True, (7, 5), "32", "32"),
        (False, (0, 0), "bf16-mixed", "bf16-mixed"),
    ],
)
def test_resolve_trainer_kwargs_t4_precision_fallback(
    monkeypatch: pytest.MonkeyPatch,
    cuda_available: bool,
    capability: tuple[int, int],
    precision: str,
    expected: str,
) -> None:
    """Verify bf16 precision downgrades to 32-true only on CUDA CC < 8.0."""
    import torch
    from boltzgen.task.predict.predict import _resolve_trainer_kwargs

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)

    base = {"accelerator": "gpu", "devices": 1, "precision": precision}
    resolved = _resolve_trainer_kwargs(base)
    assert resolved["precision"] == expected
    assert base["precision"] == precision


def test_pipeline_init_cpu_only_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify BinderDesignPipeline initializes cleanly without CUDA."""
    import torch
    import boltzgen.cli.boltzgen as boltzgen_cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _raise_if_called(*_args: object, **_kwargs: object) -> tuple[int, int]:
        raise AssertionError("CUDA device capability should not be queried on CPU")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _raise_if_called)
    monkeypatch.setattr(
        boltzgen_cli,
        "get_artifact_path",
        lambda *_args, **_kwargs: Path("dummy_ckpt"),
    )

    parser = boltzgen_cli.build_parser()
    args = parser.parse_args(["run", "dummy.yaml", "--num_designs", "4"])
    args.output = Path("test_out")
    args.config_dir = Path("test_config")
    args.design_spec = [Path("dummy.yaml")]
    args.design_checkpoints = ["dummy_ckpt"]

    pipeline = boltzgen_cli.BinderDesignPipeline(args, Path("dummy_moldir"))
    design_step = next(s for s in pipeline.steps if s.name == "design")
    assert "override.use_kernels=False" in design_step.args
    assert "trainer.devices=1" in design_step.args


def test_counter_screen_config_overrides_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --config overrides propagate to counter-screen pipeline steps."""
    import torch
    import boltzgen.cli.boltzgen as boltzgen_cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        boltzgen_cli,
        "get_artifact_path",
        lambda *_args, **_kwargs: Path("dummy_ckpt"),
    )

    parser = boltzgen_cli.build_parser()
    args = parser.parse_args(
        [
            "run",
            "dummy.yaml",
            "--ligand_counter_screen",
            "--num_designs",
            "4",
            "--config",
            "counter_screen_folding",
            "diffusion_samples=2",
            "--config",
            "filter_target_candidates",
            "max_candidates=7",
        ]
    )
    args.output = Path("test_out")
    args.config_dir = Path("test_config")
    args.design_spec = [Path("dummy.yaml")]
    args.design_checkpoints = ["dummy_ckpt"]

    pipeline = boltzgen_cli.BinderDesignPipeline(args, Path("dummy_moldir"))
    cs_fold = next(s for s in pipeline.steps if s.name == "counter_screen_folding")
    cand_filter = next(s for s in pipeline.steps if s.name == "filter_target_candidates")
    assert "diffusion_samples=2" in cs_fold.args
    assert "max_candidates=7" in cand_filter.args


def test_material_builder_forwards_colab_quota_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify material_builder.py forwards --reuse, --cache, --budget, checkpoints, workers, kernels."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import material_builder

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "copies": 6,
                "topology": "cyclic",
                "num_designs": 2,
                "design_checkpoints": "huggingface:boltzgen/boltzgen-1:boltzgen1_diverse.ckpt",
                "reuse": True,
                "budget": 12,
                "num_workers": 2,
                "use_kernels": "false",
                "cache": str(tmp_path / "hf_cache"),
            }
        )
    )

    captured_cmds: list[list[str]] = []

    def _mock_run(cmd: list[str], check: bool = True) -> None:  # noqa: ARG001
        captured_cmds.append(list(cmd))

    monkeypatch.setattr(material_builder.subprocess, "run", _mock_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "material_builder.py",
            "--config",
            str(cfg_path),
            "--output_dir",
            str(tmp_path / "out"),
            "--run",
        ],
    )
    material_builder.main()

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--reuse" in cmd
    assert cmd[cmd.index("--cache") + 1] == str(tmp_path / "hf_cache")
    assert cmd[cmd.index("--budget") + 1] == "12"
    assert cmd[cmd.index("--num_workers") + 1] == "2"
    assert cmd[cmd.index("--use_kernels") + 1] == "false"
    ckpt_idx = cmd.index("--design_checkpoints")
    assert cmd[ckpt_idx + 1] == "huggingface:boltzgen/boltzgen-1:boltzgen1_diverse.ckpt"


def _load_cell_helpers(
    code_cells: list[dict], cell_index: int, extra_ns: dict | None = None
) -> dict:
    """Compile and execute top-level functions (and PRESET_TABLE) from a notebook cell."""
    from typing import Any

    cell_src = "".join(code_cells[cell_index]["source"])
    cell_tree = ast.parse(cell_src)
    func_nodes = [
        node
        for node in cell_tree.body
        if isinstance(node, ast.FunctionDef)
        or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "PRESET_TABLE"
        )
    ]
    ns: dict = {"Path": Path, "subprocess": subprocess, "sys": sys, "yaml": yaml, "Any": Any}
    if extra_ns:
        ns.update(extra_ns)
    exec(compile(ast.Module(body=func_nodes, type_ignores=[]), f"cell{cell_index + 1}_helpers", "exec"), ns)
    return ns


def test_colab_notebook_structure_syntax_and_dry_run(tmp_path: Path) -> None:
    """Validate Colab notebook JSON, AST syntax of all cells, and cyclic Zn 6-mer dry run."""
    assert NOTEBOOK_PATH.exists()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 9

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 9

    for idx, cell in enumerate(code_cells):
        src_lines = [
            line
            for line in cell["source"]
            if not line.lstrip().startswith(("!", "%"))
        ]
        ast.parse("".join(src_lines), filename=f"colab_cell_{idx + 1}.py")

    cell3_src = "".join(code_cells[2]["source"])
    assert "RAW_YAML_OVERRIDE" not in cell3_src

    ns = _load_cell_helpers(code_cells, 2)

    cfg = ns["build_cyclic_material_config"](
        copies=6,
        target_radius=9.0,
        spacing_noise=1.0,
        antiparallel_prob=1.0,
        peptide_length=20,
        secondary_structure="H",
        ligand_ccd="ZN",
        ligand_placement_mode="interface_anchored",
        ligands_per_peptide=0.5,
        anchor_residue="random",
        anchor_distance=3.5,
        anchor_direction="interface",
        axial_count=2,
        axial_z_min=-6.0,
        axial_z_max=6.0,
        min_ligand_distance=3.5,
        ligand_counter_screen=True,
        num_designs=10,
        seqs_per_backbone=3,
        max_target_candidates=10,
        inverse_temp=0.15,
        backbone_noise=0.1,
        repetition_penalty=0.5,
        avoid_aa="M",
        aa_bias="",
    )
    assert cfg["copies"] == 6
    assert cfg["topology"] == "cyclic"
    assert cfg["ligand_counter_screen"] is True
    assert len(cfg["asym_unit"]) == 2
    assert cfg["asym_unit"][1]["ccd"] == "ZN"

    cfg_yaml = tmp_path / "cyclic_scout.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    out_dir = tmp_path / "dry_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "material_builder.py"),
            "--config",
            str(cfg_yaml),
            "--output_dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Generated design spec" in proc.stdout
    spec = yaml.safe_load((out_dir / "material_spec.yaml").read_text())
    entities = spec["entities"]
    proteins = [e for e in entities if "protein" in e]
    ligands = [e for e in entities if "ligand" in e]
    assert len(proteins) == 6
    assert len(ligands) == 3
    assert all(lig["ligand"]["ccd"] == "ZN" for lig in ligands)


def test_colab_notebook_double_tape_heteromer_and_yaml_upload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Validate double_tape heteromer config, YAML upload/path helpers, and runner cmd."""
    import types

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell3_ns = _load_cell_helpers(code_cells, 2)
    cell4_ns = _load_cell_helpers(code_cells, 3)

    # 1. Built-in double_tape heteromer config + material_builder dry run
    dt_cfg = cell3_ns["build_double_tape_material_config"](
        copies=16,
        peptide_length=9,
        layer_dist=8.0,
        strand_spacing=4.8,
        antiparallel_prob=1.0,
        spacing_noise=0.2,
        twist_noise=5.0,
        heteromer_counter_screen=True,
        heteromer_charge_bias=3.5,
        anti_correlation_strength=20.0,
        anti_correlation_mode="exact",
        anti_correlation_surface_only=True,
        max_partner_identity=0.5,
        max_surviving_designs=0,
        double_tape_core_bias=3.0,
        double_tape_aromatic_bias=2.8,
        double_tape_polar_bias=0.0,
        target_max_rmsd=4.0,
        alternating_ala_constraints=True,
        num_designs=10,
        seqs_per_backbone=3,
        max_target_candidates=10,
        inverse_temp=0.5,
        backbone_noise=0.2,
        repetition_penalty=1.0,
        background_unbias_strength=0.2,
        top_p=0.9,
        avoid_aa="CPGM",
    )
    assert dt_cfg["topology"] == "double_tape"
    assert dt_cfg["heteromer_counter_screen"] is True
    assert len(dt_cfg["asym_unit"]) == 2
    assert dt_cfg["asym_unit"][0]["residue_constraints"][0]["position"] == "1,3,5,7,9"
    assert dt_cfg["asym_unit"][0]["residue_constraints"][1]["position"] == "2,4,6,8"

    with pytest.raises(ValueError, match="multiple of 4"):
        cell3_ns["build_double_tape_material_config"](
            copies=6,
            peptide_length=9,
            layer_dist=8.0,
            strand_spacing=4.8,
            antiparallel_prob=1.0,
            spacing_noise=0.2,
            twist_noise=5.0,
            heteromer_counter_screen=True,
            heteromer_charge_bias=3.5,
            anti_correlation_strength=20.0,
            anti_correlation_mode="exact",
            anti_correlation_surface_only=True,
            max_partner_identity=0.5,
            max_surviving_designs=0,
            double_tape_core_bias=3.0,
            double_tape_aromatic_bias=2.8,
            double_tape_polar_bias=0.0,
            target_max_rmsd=4.0,
            alternating_ala_constraints=True,
            num_designs=10,
            seqs_per_backbone=3,
            max_target_candidates=10,
            inverse_temp=0.5,
            backbone_noise=0.2,
            repetition_penalty=1.0,
            background_unbias_strength=0.2,
            top_p=0.9,
            avoid_aa="CPGM",
        )

    dt_yaml = tmp_path / "double_tape_cfg.yaml"
    dt_yaml.write_text(yaml.safe_dump(dt_cfg, sort_keys=False))
    dt_out = tmp_path / "dt_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "material_builder.py"),
            "--config",
            str(dt_yaml),
            "--output_dir",
            str(dt_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Generated design spec" in proc.stdout
    dt_spec = yaml.safe_load((dt_out / "material_spec.yaml").read_text())
    dt_proteins = [e for e in dt_spec["entities"] if "protein" in e]
    dt_ligands = [e for e in dt_spec["entities"] if "ligand" in e]
    assert len(dt_proteins) == 16
    assert len(dt_ligands) == 0
    dt_layout = json.loads((dt_out / "material_layout.json").read_text())
    assert dt_layout["topology"] == "double_tape"
    assert dt_layout["heteromer_screening"]["enabled"] is True

    # 2. YAML upload, parsing, and overrides using test_double_tape.yaml
    sample_dt_bytes = (REPO_ROOT / "test_double_tape.yaml").read_bytes()
    parsed_dt = cell3_ns["parse_material_yaml_bytes"](sample_dt_bytes, "test_double_tape.yaml")
    preset_scout = cell3_ns["resolve_preset_settings"](
        "Scout (10x3, fold=2, ~30m)", 10, 3, 2, 10
    )

    kept_cfg = cell3_ns["apply_yaml_overrides"](
        parsed_dt,
        preset_cfg=preset_scout,
        preset_name="Scout (10x3, fold=2, ~30m)",
        apply_preset=False,
        counter_screen_override="auto (keep YAML)",
    )
    assert kept_cfg["num_designs"] == 20
    assert kept_cfg["seqs_per_backbone"] == 5

    scaled_hcs_cfg = cell3_ns["apply_yaml_overrides"](
        parsed_dt,
        preset_cfg=preset_scout,
        preset_name="Scout (10x3, fold=2, ~30m)",
        apply_preset=True,
        counter_screen_override="heteromer (homomer controls)",
    )
    assert scaled_hcs_cfg["topology"] == "double_tape"
    assert scaled_hcs_cfg["num_designs"] == 10
    assert scaled_hcs_cfg["seqs_per_backbone"] == 3
    assert scaled_hcs_cfg["max_target_candidates"] == 10
    assert scaled_hcs_cfg["heteromer_counter_screen"] is True
    assert scaled_hcs_cfg["ligand_counter_screen"] is False
    assert len(scaled_hcs_cfg["asym_unit"]) == 2

    scaled_yaml = tmp_path / "scaled_dt.yaml"
    scaled_yaml.write_text(yaml.safe_dump(scaled_hcs_cfg, sort_keys=False))
    scaled_out = tmp_path / "scaled_dt_out"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "material_builder.py"),
            "--config",
            str(scaled_yaml),
            "--output_dir",
            str(scaled_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    scaled_layout = json.loads((scaled_out / "material_layout.json").read_text())
    assert scaled_layout["heteromer_screening"]["enabled"] is True

    # Guardrails: pre-expanded spec and mutually exclusive counter-screens
    with pytest.raises(ValueError, match="pre-expanded"):
        cell3_ns["parse_material_yaml_bytes"](
            yaml.safe_dump({"entities": [{"protein": {"id": "A", "sequence": "AAA"}}]}).encode("utf-8")
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        cell3_ns["parse_material_yaml_bytes"](
            yaml.safe_dump(
                {"topology": "cyclic", "heteromer_counter_screen": True, "ligand_counter_screen": True}
            ).encode("utf-8")
        )

    # Simulated Colab files.upload()
    fake_files = types.SimpleNamespace(upload=lambda: {"test_double_tape.yaml": sample_dt_bytes})
    fake_colab = types.SimpleNamespace(files=fake_files)
    monkeypatch.setitem(sys.modules, "google", types.SimpleNamespace(colab=fake_colab))
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    uploaded_cfg, uploaded_name = cell3_ns["load_yaml_from_colab_or_path"](
        "Upload .yaml file",
        "",
        in_colab=True,
        repo_root=REPO_ROOT,
        work_root=tmp_path,
    )
    assert uploaded_name == "test_double_tape.yaml"
    assert uploaded_cfg["topology"] == "double_tape"

    # 3. Runtime estimator: heteromer counter-screen (~2x candidates) > ligand counter-screen
    t_lig = cell3_ns["estimate_t4_minutes"](
        num_designs=10,
        seqs_per_backbone=3,
        fold_samples=2,
        max_target_candidates=10,
        ligand_counter_screen=True,
        heteromer_counter_screen=False,
    )
    t_het = cell3_ns["estimate_t4_minutes"](
        num_designs=10,
        seqs_per_backbone=3,
        fold_samples=2,
        max_target_candidates=10,
        ligand_counter_screen=False,
        heteromer_counter_screen=True,
    )
    assert t_het > t_lig

    # 4. Runner CLI builder forwards heteromer flags and preserves folding overrides with steps_override
    cmd_full = cell4_ns["build_material_runner_cmd"](
        repo_root=REPO_ROOT,
        cfg_path=dt_yaml,
        run_dir=dt_out,
        fold_samples=2,
        ligand_counter_screen=False,
        heteromer_counter_screen=True,
        max_target_candidates=10,
        design_only=False,
        resume_existing=True,
        budget=20,
        num_workers=2,
        use_kernels="auto",
        design_checkpoints=[],
        cache_dir=tmp_path / "cache",
    )
    assert "--config" in cmd_full
    assert "diffusion_samples=2" in cmd_full
    assert "max_candidates=10" in cmd_full

    seq_steps = [
        "inverse_folding",
        "filter_identity_pairs",
        "folding",
        "analysis",
        "filter_target_candidates",
        "prepare_counter_screens",
        "counter_screen_folding",
        "merge_counter_screen_metrics",
        "filtering",
    ]
    cmd_seq = cell4_ns["build_material_runner_cmd"](
        repo_root=REPO_ROOT,
        cfg_path=dt_yaml,
        run_dir=dt_out,
        fold_samples=3,
        ligand_counter_screen=False,
        heteromer_counter_screen=True,
        max_target_candidates=8,
        design_only=False,
        resume_existing=True,
        budget=20,
        num_workers=2,
        use_kernels="auto",
        design_checkpoints=[],
        cache_dir=tmp_path / "cache",
        steps_override=seq_steps,
    )
    assert "--steps" in cmd_seq
    assert "filter_identity_pairs" in cmd_seq
    assert "diffusion_samples=3" in cmd_seq
    assert "max_candidates=8" in cmd_seq


def test_colab_notebook_partner_sequence_extraction() -> None:
    """Verify Cell 7 sequence helpers handle both homomers and 2-partner heteromers."""
    import pandas as pd

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell7_ns = _load_cell_helpers(code_cells, 6, extra_ns={"pd": pd})

    homomer_row = pd.Series({"designed_chain_sequence": "EEEELLLLKKKK"})
    assert cell7_ns["extract_partner_sequences"](homomer_row) == ["EEEELLLLKKKK"]
    assert cell7_ns["format_top_sequences"](homomer_row) == "EEEELLLLKKKK"

    heteromer_row = pd.Series(
        {
            "designed_sequence_0": "YASASASAY",
            "designed_sequence_1": "YASASASAY",
            "designed_sequence_2": "WADADADAW",
            "designed_sequence_3": "WADADADAW",
            "designed_chain_sequence": "YASASASAY",
        }
    )
    assert cell7_ns["extract_partner_sequences"](heteromer_row) == [
        "YASASASAY",
        "WADADADAW",
    ]
    assert (
        cell7_ns["format_top_sequences"](heteromer_row)
        == "A: YASASASAY | B: WADADADAW"
    )
