"""Read the unified config and its local overrides once.

`orchestration/configs/river_pollution_brazil.yaml` holds the data root and the
assembly datasets; `river_pollution_brazil.local.yaml` next to it (git-ignored)
holds per-machine values and is merged on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "orchestration" / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "river_pollution_brazil.yaml"
SLURM_JOBS_PATH = CONFIG_DIR / "slurm_jobs.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def local_path(path: str | Path) -> Path:
    """The per-machine overrides read on top of the config at `path`."""
    path = Path(path)
    return path.with_name(f"{path.stem}.local.yaml")


def read(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """The raw config at `path`, with its `.local.yaml` applied on top."""
    path = Path(path)
    config = yaml.safe_load(path.read_text()) or {}
    local = local_path(path)
    if local.exists():
        config = _merge(config, yaml.safe_load(local.read_text()) or {})
    return config


@dataclass(frozen=True)
class RunContext:
    """What a command needs from the config: where the data lives and what to assemble."""

    root_dir: Path
    config_path: Path
    datasets: list = field(default_factory=list)


def load(path: str | Path = DEFAULT_CONFIG_PATH, root_dir: str | Path | None = None) -> RunContext:
    """The config at `path` as a RunContext; `root_dir` overrides its data root for one run.

    A relative `root_dir` in the config is resolved against the project root,
    so commands find the data from any working directory; one passed here (a
    `--root-dir` flag) is taken as given.
    """
    path = Path(path)
    config = read(path)
    if root_dir is None:
        root_dir = Path(config.get("root_dir", "."))
        if not root_dir.is_absolute():
            root_dir = PROJECT_ROOT / root_dir
    return RunContext(root_dir=Path(root_dir), config_path=path, datasets=config.get("datasets", []))
