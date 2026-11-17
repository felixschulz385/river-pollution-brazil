"""Render and submit Slurm jobs equivalent to a `river_pollution_brazil data` invocation.

Resource specs live in `orchestration/configs/slurm_jobs.yaml`, keyed by `<source>.<verb>`
or `<source>.<verb>.<phase>` (see that file for the `defaults` block merged
into every entry). The job body is just the same CLI invocation the user
ran, minus `--slurm` -- there's a single source of truth for "what the job
runs."
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Sequence

from river_pollution_brazil.config import settings

_ENV_VAR_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DEFAULT_JOB_CONFIG_PATH = settings.SLURM_JOBS_PATH


class SlurmJobSpecError(Exception):
    """Raised when `orchestration/configs/slurm_jobs.yaml` has no entry for a requested key."""


# Per-run overrides (`--slurm-<name>` flags) and the spec field each one sets.
OVERRIDE_FIELDS = {"time": "time", "mem": "mem", "cpus": "cpus_per_task", "qos": "qos", "partition": "partition"}


def load_job_spec(key: str, config_path: Path = DEFAULT_JOB_CONFIG_PATH, overrides: dict | None = None) -> dict:
    """Return the resource spec for `key`, merged with the config's `defaults` block.

    A `slurm_jobs.local.yaml` next to the config is applied on top (per-machine
    values), `project_dir` defaults to this project's root, and `overrides`
    (keys of `OVERRIDE_FIELDS`, None for unset) replace single fields for one run.
    """
    config = settings.read(config_path)
    jobs = config.get("jobs", {})
    if key not in jobs:
        available = ", ".join(sorted(jobs)) or "(none defined)"
        raise SlurmJobSpecError(
            f"No Slurm job defined for '{key}' in {config_path}. "
            f"Available keys: {available}. Add an entry or run without --slurm."
        )
    spec = {"project_dir": str(settings.PROJECT_ROOT), **config.get("defaults", {}), **jobs[key]}
    for name, value in (overrides or {}).items():
        if value is not None:
            spec[OVERRIDE_FIELDS[name]] = value
    return spec


def render_sbatch_script(spec: dict, command_argv: Sequence[str], log_dir: str) -> str:
    """Render an sbatch script that runs `python -m river_pollution_brazil <command_argv>`."""
    # `#SBATCH` lines are directives read by Slurm's own parser, not bash, but a
    # value containing a newline could still forge an extra directive; reject
    # that up front. Values used on lines bash actually executes (`eval`,
    # `conda activate`, `cd`, `mkdir`, `export`) are additionally
    # `shlex.quote`d below, since those are real shell-injection surfaces.
    for key in (
        "job_name",
        "partition",
        "time",
        "qos",
        "conda_hook",
        "conda_env",
        "project_dir",
        "cpus_per_task",
        "mem",
    ):
        value = spec.get(key)
        if isinstance(value, str) and "\n" in value:
            raise SlurmJobSpecError(f"Slurm job spec field {key!r} must not contain newlines.")
    if "\n" in str(log_dir):
        raise SlurmJobSpecError("log_dir must not contain newlines.")

    job_name = spec["job_name"]
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        # The job's working directory, against which Slurm resolves the
        # relative --output path, whatever directory it was submitted from.
        f"#SBATCH --chdir={spec['project_dir']}",
        # A single combined log, not a separate --error file: this repo's
        # CLI reports routine progress via `logging.info(...)` (see
        # `configure_logging()`), and Python's logging module defaults to
        # stderr for that -- so a split --output/--error would put nearly
        # everything worth reading in the "-error" file regardless of
        # whether it's actually an error, while --output stayed empty.
        f"#SBATCH --output={log_dir}/slurm-%j.log",
        f"#SBATCH --partition={spec['partition']}",
        f"#SBATCH --time={spec['time']}",
    ]
    if spec.get("qos"):
        lines.append(f"#SBATCH --qos={spec['qos']}")
    lines.append(f"#SBATCH --cpus-per-task={spec['cpus_per_task']}")
    lines.append(f"#SBATCH --mem={spec['mem']}")
    lines += [
        "",
        "set -euo pipefail",
        "",
        f'eval "$({shlex.quote(spec["conda_hook"])} shell.bash hook)"',
        f"conda activate {shlex.quote(spec['conda_env'])}",
        "",
        f"cd {shlex.quote(spec['project_dir'])}",
        f"mkdir -p {shlex.quote(str(log_dir))}",
        "",
    ]
    for name, value in (spec.get("extra_env") or {}).items():
        if not _ENV_VAR_NAME_PATTERN.match(name):
            raise SlurmJobSpecError(f"Invalid extra_env variable name: {name!r}")
        lines.append(f"export {name}={shlex.quote(str(value))}")
    if spec.get("extra_env"):
        lines.append("")

    command = "python -m river_pollution_brazil " + " ".join(shlex.quote(arg) for arg in command_argv)
    lines.append(command)
    lines.append("")
    return "\n".join(lines)


def resolve_n_jobs() -> int:
    """Worker count for CPU-bound parallel preprocessing steps.

    `os.cpu_count()` reports the node's full core count, not what Slurm
    actually allocated to this job -- `--mem`/`--cpus-per-task` are sized
    together, so spinning up a worker per node core (e.g. 128 on a shared
    node) can request far more memory than the job's cgroup allows and get
    OOM-killed. Cap to `SLURM_CPUS_PER_TASK` when running under Slurm.
    """
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        try:
            return max(1, int(slurm_cpus))
        except ValueError:
            pass
    return max(1, os.cpu_count() or 1)


def submit_job(script_text: str) -> str:
    """Submit `script_text` via `sbatch` and return the new job id."""
    result = subprocess.run(
        ["sbatch"],
        input=script_text,
        text=True,
        capture_output=True,
        check=True,
    )
    stdout = result.stdout.strip()
    # Slurm prints "Submitted batch job <id>".
    job_id = stdout.rsplit(" ", 1)[-1]
    if not job_id.isdigit():
        raise SlurmJobSpecError(f"Could not parse job id from sbatch output: {stdout!r}")
    return job_id
