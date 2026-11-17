"""Tests for the unified config loader: local overrides and the data root."""

from __future__ import annotations

from pathlib import Path

from river_pollution_brazil.config import settings


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_local_file_is_merged_on_top(tmp_path):
    config = _write(tmp_path / "project.yaml", "root_dir: .\ndatasets: [{id: a}]\nnested: {x: 1, y: 2}\n")
    _write(tmp_path / "project.local.yaml", "root_dir: /elsewhere\nnested: {y: 3}\n")

    merged = settings.read(config)

    assert merged["root_dir"] == "/elsewhere"
    assert merged["nested"] == {"x": 1, "y": 3}
    assert merged["datasets"] == [{"id": "a"}]


def test_relative_root_dir_is_resolved_against_the_project_root(tmp_path):
    config = _write(tmp_path / "project.yaml", "root_dir: some/data\n")

    assert settings.load(config).root_dir == settings.PROJECT_ROOT / "some" / "data"


def test_explicit_root_dir_overrides_the_config(tmp_path):
    config = _write(tmp_path / "project.yaml", "root_dir: /from/config\n")

    context = settings.load(config, root_dir=tmp_path)

    assert context.root_dir == tmp_path
    assert context.config_path == config


def test_the_project_config_declares_the_panels():
    context = settings.load()

    assert {dataset["id"] for dataset in context.datasets} >= {"sensor_panel", "adm2_panel"}
