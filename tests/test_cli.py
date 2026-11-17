from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "river_pollution_brazil", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_preprocess_hard_blocks_on_unmet_prerequisites(tmp_path):
    """land_cover's preprocess requires river_network to be preprocessed
    first -- on an empty root, that's unmet, so the CLI must refuse to run
    and exit non-zero with a clear, actionable message instead of crashing
    deep inside land_cover's own preprocessing code."""
    result = _run_cli(
        ["data", "preprocess", "--source", "land_cover", "--phase", "extract", "--root-dir", str(tmp_path)]
    )

    assert result.returncode == 1
    assert "Cannot preprocess 'land_cover': prerequisites not satisfied." in result.stderr
    assert "river_network" in result.stderr
    assert "--chain" in result.stderr
    assert "--skip-dependency-check" in result.stderr


def test_preprocess_skip_dependency_check_bypasses_the_gate(tmp_path):
    result = _run_cli(
        [
            "data",
            "preprocess",
            "--source",
            "land_cover",
            "--phase",
            "extract",
            "--skip-dependency-check",
            "--root-dir",
            str(tmp_path),
        ]
    )

    # The gate must not have fired -- whatever happens next (it will still
    # fail, since there's no real land_cover/river_network data on an empty
    # root) is a separate, expected failure, not the dependency check.
    assert "Cannot preprocess" not in result.stderr
    assert "prerequisites not satisfied" not in result.stderr


def test_preprocess_chain_stops_at_unresolvable_manual_source(tmp_path):
    """river_network has no automated fetch -- --chain can run every
    auto-resolvable prerequisite, but must fail clearly (not crash) once it
    hits a source whose raw data can only be placed manually."""
    result = _run_cli(
        [
            "data",
            "preprocess",
            "--source",
            "land_cover",
            "--phase",
            "extract",
            "--chain",
            "--root-dir",
            str(tmp_path),
        ]
    )

    assert result.returncode == 1
    assert "must be placed manually" in result.stderr
    assert "river_network" in result.stderr


def test_preprocess_passes_through_silently_once_prerequisites_are_satisfied(tmp_path):
    """biomes.preprocess requires sensor_data to be fetched (its raw
    'stations' table), gadm to be preprocessed (its simplified boundary
    output), and biomes' own raw archive -- once all three exist, the gate
    must let the run proceed to biomes' own preprocessing code instead of
    blocking."""
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    from river_pollution_brazil.data.sources.biomes.constants import archive_path
    from river_pollution_brazil.data.sources.gadm.constants import (
        DEFAULT_ADM0_LAYER,
        DEFAULT_ADM2_LAYER,
        DEFAULT_SIMPLIFIED_GADM_PATH,
    )
    from river_pollution_brazil.data.sources.sensor_data.constants import get_raw_dir
    from river_pollution_brazil.data.sources.sensor_data.schema import RAW_STATIONS_PARQUET

    stations = pd.DataFrame({"station_code": ["11111111"]})
    stations_geo = gpd.GeoDataFrame(
        stations, geometry=gpd.points_from_xy([-45.0], [-10.0]), crs=4326
    )
    # Fetch completeness (`_sensor_data_list_fetched`) and biomes.preprocess
    # both read fetch's public hand-off -- the raw export parquet under
    # `raw/` -- not the internal DuckDB working store, so write there
    # directly rather than through `write_geodataframe_table`.
    raw_dir = get_raw_dir(str(tmp_path))
    raw_dir.mkdir(parents=True, exist_ok=True)
    stations_geo.to_parquet(raw_dir / RAW_STATIONS_PARQUET, index=False)

    biomes_archive = archive_path(tmp_path)
    biomes_archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(biomes_archive, "w") as archive:
        archive.writestr("biomes.shp", "fake-shapefile-bytes" * 100)

    gadm_path = tmp_path / DEFAULT_SIMPLIFIED_GADM_PATH
    gadm_path.parent.mkdir(parents=True, exist_ok=True)
    frame = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs=4326)
    frame.to_file(gadm_path, layer=DEFAULT_ADM0_LAYER, driver="GPKG")
    frame.to_file(gadm_path, layer=DEFAULT_ADM2_LAYER, driver="GPKG")

    result = _run_cli(["data", "preprocess", "--source", "biomes", "--root-dir", str(tmp_path)])

    assert "Cannot preprocess" not in result.stderr
    assert "prerequisites not satisfied" not in result.stderr


def _dry_run(capsys, *flags):
    from river_pollution_brazil.cli.main import main

    argv = ["data", "preprocess", "--source", "land_cover", "--phase", "extract", "--skip-dependency-check",
            "--slurm", "--dry-run", *flags]
    assert main(argv) == 0
    return capsys.readouterr().out


def test_slurm_uses_the_product_specific_job_spec(monkeypatch, capsys):
    from river_pollution_brazil.data.shared import slurm

    monkeypatch.setattr(slurm, "submit_job", lambda script: pytest.fail("a dry run must not submit"))

    assert "#SBATCH --job-name=extract_land_cover_mining" in _dry_run(capsys, "--product", "mining")
    assert "#SBATCH --job-name=extract_land_cover\n" in _dry_run(capsys, "--product", "land_cover")


def test_slurm_overrides_resources_and_drops_submission_flags(capsys):
    script = _dry_run(capsys, "--slurm-mem", "8G", "--slurm-time=0-01:00:00", "--product", "mining")

    assert "#SBATCH --mem=8G" in script
    assert "#SBATCH --time=0-01:00:00" in script
    assert "#SBATCH --output=log/data/land_cover/slurm-%j.log" in script
    assert f"#SBATCH --chdir={PROJECT_ROOT}" in script
    command = script.strip().splitlines()[-1]
    assert command == (
        "python -m river_pollution_brazil data preprocess --source land_cover --phase extract "
        "--skip-dependency-check --product mining"
    )


def test_extract_flag_reads_both_spellings():
    from river_pollution_brazil.cli.data.handlers import _extract_flag

    assert _extract_flag(["--product", "mining"], "--product") == "mining"
    assert _extract_flag(["--product=mining"], "--product") == "mining"
    assert _extract_flag(["--root-dir", "."], "--product") is None


def test_console_script_lists_every_registered_source():
    from river_pollution_brazil.data.sources.registry import SOURCE_REGISTRY

    script = Path(sys.executable).parent / "river_pollution_brazil"
    result = subprocess.run(
        [str(script), "data", "list"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, result.stderr
    listed = {line.split()[0] for line in result.stdout.splitlines() if line.strip()}
    assert listed == set(SOURCE_REGISTRY)
    assert "requires: river_network.preprocess, sensor_data.preprocess" in result.stdout


def test_main_returns_one_instead_of_raising(monkeypatch, capsys):
    from river_pollution_brazil.cli.data import handlers
    from river_pollution_brazil.cli.main import main

    def broken(args):
        raise RuntimeError("boom")

    monkeypatch.setattr(handlers, "run_verification", broken)

    assert main(["data", "summary"]) == 1
    assert "boom" in capsys.readouterr().err


def test_fetch_of_a_manual_source_exits_with_one():
    from river_pollution_brazil.cli.main import main

    assert main(["data", "fetch", "--source", "gadm", "--skip-dependency-check"]) == 1


def test_config_sets_the_data_root_of_a_command(tmp_path):
    config = tmp_path / "project.yaml"
    config.write_text(f"root_dir: {tmp_path / 'root'}\n")

    result = _run_cli(["data", "verify", "--source", "assembly", "--config", str(config)])

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "root" / "data" / "assembly" / ".verification.json").exists()
