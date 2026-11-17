"""Helpers every domain uses; defined here once and imported everywhere else."""

from __future__ import annotations

import argparse
import logging

from river_pollution_brazil.config.settings import DEFAULT_CONFIG_PATH


def setup_logging(level: str = "INFO", debug: bool = False) -> None:
    """Configure root logging once for CLI and batch execution."""
    logging.basicConfig(
        level=logging.DEBUG if debug else getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def add_logging_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO).",
    )
    parser.add_argument("--debug", action="store_true", help="Shorthand for --log-level DEBUG.")


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="The unified configuration file.")


def add_source_arg(parser: argparse.ArgumentParser, choices: list[str]) -> None:
    parser.add_argument("--source", required=True, choices=choices, help="a registered data source")


# Flags that only shape a submission; they are dropped from the command the job runs.
SLURM_OVERRIDES = ("time", "mem", "cpus", "qos", "partition")


def add_slurm_arg(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Slurm (resources from orchestration/configs/slurm_jobs.yaml)")
    group.add_argument("--slurm", action="store_true", help="Submit as a Slurm job instead of running locally.")
    group.add_argument("--dry-run", action="store_true", help="With --slurm: print the job script instead of submitting it.")
    for name in SLURM_OVERRIDES:
        group.add_argument(f"--slurm-{name}", default=None, help=f"With --slurm: override the job's {name} for this run.")
