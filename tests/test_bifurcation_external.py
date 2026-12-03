import hashlib
import json

import numpy as np
import pytest
import torch

from research.bifurcation_gentk.center_manifold_2605_12763 import (
    external_figures,
    figure1_training,
    reproduce,
)


def _roots(tmp_path):
    return external_figures.ExternalRoots(
        figure1=tmp_path / "figure1",
        paired=tmp_path / "paired",
        figure6=tmp_path / "figure6",
    )


def test_external_input_inspection_is_read_only_and_hash_aware(tmp_path):
    roots = _roots(tmp_path)
    requirements = external_figures.requirements_for_figure(1, roots)

    records = external_figures.inspect_requirements(requirements)
    assert len(records) == 8
    assert all(not record["exists"] for record in records)
    assert not roots.figure1.exists()

    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"gentk")
    requirement = external_figures.InputRequirement(
        payload, "test payload", size=5, sha256=hashlib.sha256(b"gentk").hexdigest(),
    )
    record = external_figures.validate_requirements([requirement], verify_hashes=True)[
        0
    ]
    assert record["size_ok"] is True
    assert record["sha256_ok"] is True

    bad = external_figures.InputRequirement(payload, "drifted payload", size=6)
    with pytest.raises(external_figures.ExternalInputError, match="mismatched"):
        external_figures.validate_requirements([bad])


def test_external_manifests_cover_lineage_specific_inputs(tmp_path):
    roots = _roots(tmp_path)
    figure4 = external_figures.requirements_for_figure(4, roots)
    figure5 = external_figures.requirements_for_figure(5, roots)
    audit = external_figures.requirements_for_figure(
        6, roots, figure6_lineage="paper-audit"
    )
    corrected = external_figures.requirements_for_figure(
        6, roots, figure6_lineage="corrected-fixation"
    )

    figure4_names = {item.path.name for item in figure4}
    assert "step_0000000.pt" in figure4_names
    assert "step_1999999.pt" in figure4_names
    assert sum(item.path.name == "training_log.csv" for item in figure4) == 3
    assert sum(item.path.name == "training_log.csv" for item in figure5) == 5
    assert any("backward_branches" in str(item.path) for item in audit)
    assert any("fixation_loopdetect_branches" in str(item.path) for item in corrected)
    assert all(item.sha256 for item in audit)
    assert all(item.sha256 for item in corrected)

    _, audit_key, audit_label = external_figures._figure6_paths(
        roots.figure6, "paper-audit"
    )
    _, corrected_key, corrected_label = external_figures._figure6_paths(
        roots.figure6, "corrected-fixation"
    )
    assert audit_key == "lam"
    assert corrected_key == "fixation_off"
    assert audit_label != corrected_label


def test_external_cli_dry_run_reports_missing_inputs_without_writing(tmp_path, capsys):
    roots = _roots(tmp_path)
    output = tmp_path / "output"
    arguments = [
        "--dry-run",
        "--output-dir",
        str(output),
        "--figure1-root",
        str(roots.figure1),
        "--paired-root",
        str(roots.paired),
        "--figure6-root",
        str(roots.figure6),
    ]
    for figure in (1, 4, 5, 6):
        arguments.extend(("--figure", str(figure)))

    assert reproduce.main(arguments) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["will_create_output_dir"] is False
    assert {job["figures"][0] for job in plan["jobs"]} == {1, 4, 5, 6}
    assert all(
        not record["exists"]
        for job in plan["jobs"]
        for record in job["external_inputs"]
    )
    assert not output.exists()


def test_external_cli_requires_portable_root_configuration(
    tmp_path, monkeypatch, capsys
):
    for environment in (
        reproduce.FIGURE1_ROOT_ENV,
        reproduce.PAIRED_ROOT_ENV,
        reproduce.FIGURE6_ROOT_ENV,
    ):
        monkeypatch.delenv(environment, raising=False)

    arguments = ["--figure", "1", "--dry-run"]
    assert reproduce.main(arguments) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["missing_external_root_configuration"] == [
        "--figure1-root or " + reproduce.FIGURE1_ROOT_ENV
    ]

    with pytest.raises(SystemExit):
        reproduce.main(["--figure", "1", "--output-dir", str(tmp_path / "out")])
    assert reproduce.FIGURE1_ROOT_ENV in capsys.readouterr().err

    configured = tmp_path / "frozen-figure1"
    monkeypatch.setenv(reproduce.FIGURE1_ROOT_ENV, str(configured))
    assert reproduce.main(arguments) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["missing_external_root_configuration"] == []
    assert all(
        str(record["path"]).startswith(str(configured))
        for job in plan["jobs"]
        for record in job.get("external_inputs", [])
    )


def test_external_selection_validates_before_rendering(tmp_path, monkeypatch):
    roots = _roots(tmp_path)
    rendered = []

    monkeypatch.setattr(
        external_figures,
        "requirements_for_figure",
        lambda figure, *args, **kwargs: (figure,),
    )

    def validate(requirements, verify_hashes=False):
        figure = requirements[0]
        if figure == 4:
            raise external_figures.ExternalInputError("figure 4 is absent")
        return [{"figure": figure}]

    monkeypatch.setattr(external_figures, "validate_requirements", validate)
    monkeypatch.setattr(
        external_figures,
        "reproduce_figure1",
        lambda *args, **kwargs: rendered.append(1),
    )

    with pytest.raises(external_figures.ExternalInputError, match="figure 4"):
        external_figures.reproduce_external_figures((1, 4), roots, tmp_path / "output")
    assert rendered == []
    assert not (tmp_path / "output").exists()


def test_optional_figure6_pca_renderer_accepts_compact_archive(tmp_path):
    trajectory = tmp_path / "trajectory.npz"
    rng = np.random.default_rng(4)
    np.savez(
        trajectory,
        fixation_off=np.linspace(0.0, 1.0, 5),
        ntk_norm=np.linspace(1.0, 2.0, 5),
        h=rng.standard_normal((5, 6, 4, 3)).astype(np.float32),
        epochs=np.array({"delay1": (1, 5)}, dtype=object),
    )

    output = tmp_path / "rendered"
    written = external_figures._reproduce_figure6_pca(trajectory, output)
    assert {path.suffix for path in written} == {".png", ".pdf"}
    assert all(path.is_file() for path in written)


def test_figure1_generator_matches_frozen_config_and_runs_bounded_smoke(tmp_path):
    paper = figure1_training.preset_config("paper")
    assert (paper.hidden, paper.time, paper.batch, paper.steps) == (16, 25, 256, 8000)
    assert paper.learning_rate == 5e-3
    assert paper.seed == 2
    assert len(paper.snapshot_steps) == 253
    assert paper.snapshot_steps[:3] == (0, 2500, 2520)
    assert paper.snapshot_steps[-2:] == (7500, 7999)

    root = tmp_path / "generated"
    result = figure1_training.generate_figure1_source(root, "smoke")
    assert result["status"] == "complete"
    assert result["snapshot_count"] == 3
    context = torch.load(root / "model_snapshots/run_context.pt", map_location="cpu")
    assert context["snapshot_steps"] == [0, 3, 7]
    rows = [
        json.loads(line)
        for line in (root / "model_snapshots/snapshot_index.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["step"] for row in rows] == [0, 3, 7]
    assert all((root / "model_snapshots" / row["path"]).is_file() for row in rows)
    # Reusing a completed, matching run is safe and does not duplicate rows.
    assert (
        figure1_training.generate_figure1_source(root, "smoke")["status"] == "complete"
    )


def test_mixed_bifurcation_selection_preflights_before_output(tmp_path, capsys):
    output = tmp_path / "never-created"
    missing = tmp_path / "missing-frozen-run"
    assert (
        reproduce.main(
            [
                "--preset",
                "smoke",
                "--figure",
                "1",
                "--figure",
                "2",
                "--figure1-root",
                str(missing),
                "--output-dir",
                str(output),
            ]
        )
        == 2
    )
    assert not output.exists()
    assert "missing" in capsys.readouterr().err


def test_bifurcation_manifest_records_generation_failure(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic generator failure")

    monkeypatch.setattr(figure1_training, "generate_figure1_source", fail)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="synthetic generator failure"):
        reproduce.main(
            [
                "--preset",
                "smoke",
                "--figure",
                "1",
                "--figure1-source",
                "generate",
                "--output-dir",
                str(output),
            ]
        )
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert "synthetic generator failure" in manifest["error"]
