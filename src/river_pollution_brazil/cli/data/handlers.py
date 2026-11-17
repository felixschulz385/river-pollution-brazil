"""What the ``data`` verbs do."""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path

from river_pollution_brazil.cli.common import SLURM_OVERRIDES
from river_pollution_brazil.config import settings
from river_pollution_brazil.data.sources.registry import SOURCE_REGISTRY

logger = logging.getLogger(__name__)


def list_sources(args: argparse.Namespace) -> int:
    """Print each registered source, its steps and its cross-source prerequisites."""
    from river_pollution_brazil.data.pipeline_dependencies import PIPELINE_DEPENDENCIES

    for source, spec in SOURCE_REGISTRY.items():
        steps = ["fetch"] if spec["fetch"] else []
        steps.append(f"preprocess ({', '.join(spec['phases'])})" if spec["phases"] else "preprocess")
        requires = []
        for verb in ("fetch", "preprocess"):
            prerequisites = PIPELINE_DEPENDENCIES.get((source, verb))
            if prerequisites is None:
                continue
            requires += [f"{name}.fetch" for name in prerequisites.requires_fetched]
            requires += [f"{name}.preprocess" for name in prerequisites.requires_preprocessed]
        print(f"{source:<18} steps: {', '.join(steps):<38} requires: {', '.join(requires) or '-'}")
    return 0


def _resolve_action(source: str, verb: str, phase: str | None) -> str:
    """Map a (source, verb, phase) combo onto that source module's `action` value."""
    spec = SOURCE_REGISTRY[source]

    if verb == "fetch":
        if not spec["fetch"]:
            raise ValueError(f"'{source}' has no automated fetch step (raw data is placed manually).")
        if phase is not None:
            raise ValueError("--phase is only valid for 'preprocess'.")
        return "fetch"

    # verb == "preprocess"
    phases = spec["phases"]
    if phases is None:
        if phase is not None:
            raise ValueError(f"'{source}' has a single preprocessing step; --phase is not supported.")
        return "preprocess"

    if phase is None:
        raise ValueError(f"'{source}' requires --phase, one of: {', '.join(phases)}.")
    return "preprocess" if phase == "extract" else "assemble"


def _slurm_job_key(source: str | None, verb: str, phase: str | None) -> str:
    if verb == "assemble" and source is None:
        return "assemble"
    key = f"{source}.{verb}"
    return f"{key}.{phase}" if phase else key


def _extract_flag(remainder: list[str], flag: str) -> str | None:
    """Value of `flag` among a source's forwarded flags (`--flag value` or `--flag=value`)."""
    for index, token in enumerate(remainder):
        if token == flag and index + 1 < len(remainder):
            return remainder[index + 1]
        if token.startswith(f"{flag}="):
            return token.split("=", 1)[1]
    return None


def _job_command(argv: list[str]) -> list[str]:
    """`argv` without the flags that only shape the submission (`--slurm`,
    `--dry-run`, `--slurm-<name> value` or `--slurm-<name>=value`)."""
    value_flags = {f"--slurm-{name}" for name in SLURM_OVERRIDES}
    command, skip = [], False
    for token in argv:
        if skip:
            skip = False
        elif token in ("--slurm", "--dry-run"):
            continue
        elif token in value_flags:
            skip = True
        elif token.split("=", 1)[0] not in value_flags:
            command.append(token)
    return command


def _submit_slurm(args: argparse.Namespace, job_key: str, log_dir: str, product: str | None = None) -> int:
    """Submit this invocation under `job_key`'s resource spec (or print it, with --dry-run).

    With a `--product` (e.g. land_cover's `mining`), the spec
    `<job_key>.<product>` is used when it exists, else `job_key`.
    """
    from river_pollution_brazil.data.shared.slurm import (
        SlurmJobSpecError,
        load_job_spec,
        render_sbatch_script,
        submit_job,
    )

    overrides = {name: getattr(args, f"slurm_{name}") for name in SLURM_OVERRIDES}
    spec = None
    if product is not None:
        try:
            spec = load_job_spec(f"{job_key}.{product}", overrides=overrides)
            job_key = f"{job_key}.{product}"
        except SlurmJobSpecError:
            spec = None
    try:
        spec = spec or load_job_spec(job_key, overrides=overrides)
    except SlurmJobSpecError as exc:
        logger.error("%s", exc)
        return 1

    script = render_sbatch_script(spec, _job_command(args.argv), log_dir=log_dir)
    if args.dry_run:
        print(script)
        return 0
    # Slurm does not create the --output directory; a missing one loses the log.
    (Path(spec["project_dir"]) / log_dir).mkdir(parents=True, exist_ok=True)
    job_id = submit_job(script)
    logger.info("Submitted Slurm job %s for '%s' (job-name=%s)", job_id, job_key, spec["job_name"])
    print(job_id)
    return 0


def _dispatch_module(source: str, action: str, module_args: list[str]) -> None:
    """Shared "import the source's __main__, parse its own flags, run()" core,
    reused both for the directly-requested step (with the user's own
    remainder flags) and for chained prerequisite steps (with just
    --root-dir)."""
    module = importlib.import_module(f"{SOURCE_REGISTRY[source]['package']}.__main__")
    source_parser = argparse.ArgumentParser()
    module.configure_parser(source_parser, include_action=False)
    source_args = source_parser.parse_args(module_args)
    source_args.action = action
    module.run(source_args)


def _dispatch_source_step(source: str, verb: str, root_dir: str) -> None:
    """Run one chained prerequisite step locally with default source-module
    flags (only --root-dir carried through). For a phased source's
    "preprocess" step, runs both phases in sequence: "preprocessed" (for
    gating purposes) means the source's final output artifact exists, which
    for a phased source only appears once its aggregate phase has run."""
    phases = SOURCE_REGISTRY[source]["phases"]
    step_phases = phases if (verb == "preprocess" and phases is not None) else (None,)
    for phase in step_phases:
        action = _resolve_action(source, verb, phase)
        _dispatch_module(source, action, ["--root-dir", root_dir])
        logger.info("Chain: completed %s %s (%s) successfully", source, verb, action)


def _enforce_dependencies(
    source: str, verb: str, root_dir: str, *, chain: bool, config_path=None, dry_run: bool = False
) -> bool:
    """Check `(source, verb)`'s prerequisites. Returns True if the caller
    should stop (hard-blocked). When `chain` is True, runs every unmet
    prerequisite step first (locally, regardless of --slurm) instead of
    blocking. Raises ValueError if the chain can't be resolved, e.g. a
    manual-placement source's (river_network's) raw data is missing."""
    from river_pollution_brazil.data.pipeline_dependencies import build_chain, unmet_prerequisites

    unmet = unmet_prerequisites(source, verb, root_dir=root_dir, config_path=config_path)
    if not unmet:
        return False

    if not chain:
        logger.error("Cannot %s '%s': prerequisites not satisfied.", verb, source)
        for problem in unmet:
            logger.error("  - %s", problem)
        logger.error(
            "Pass --chain to run these automatically first, or --skip-dependency-check to bypass this check."
        )
        return True

    chain_steps = build_chain(source, verb, root_dir=root_dir, config_path=config_path)
    for chain_source, chain_verb in chain_steps[:-1]:
        if dry_run:
            logger.info("Chain (dry run): would run %s %s first", chain_source, chain_verb)
            continue
        logger.info("Chain: running %s %s (prerequisite of %s %s)", chain_source, chain_verb, source, verb)
        _dispatch_source_step(chain_source, chain_verb, root_dir)
    return False


def run_source_verb(args: argparse.Namespace) -> int:
    """Dispatch `data fetch`/`data preprocess` to the resolved source module."""
    source = args.source
    verb = args.verb
    phase = getattr(args, "phase", None)

    try:
        action = _resolve_action(source, verb, phase)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    # The data root is the config's unless the forwarded source flags carry
    # --root-dir; either way the source module receives it explicitly, so the
    # dependency check and the run look at the same root.
    root_flag = _extract_flag(args.remainder, "--root-dir")
    root_dir = str(settings.load(args.config, root_dir=root_flag).root_dir)
    if root_flag is None:
        args.remainder = [*args.remainder, "--root-dir", root_dir]

    if not args.skip_dependency_check:
        try:
            if _enforce_dependencies(
                source, verb, root_dir, chain=args.chain, config_path=args.config, dry_run=args.slurm and args.dry_run
            ):
                return 1
        except ValueError as exc:
            logger.error("%s", exc)
            return 1

    if args.slurm:
        return _submit_slurm(
            args,
            _slurm_job_key(source, verb, phase),
            log_dir=f"log/data/{source}",
            product=_extract_flag(args.remainder, "--product"),
        )

    _dispatch_module(source, action, args.remainder)
    logger.info("Completed %s %s (%s) successfully", source, verb, action)
    return 0


def run_assemble(args: argparse.Namespace) -> int:
    from river_pollution_brazil.data.assembly.__main__ import run as run_assembly
    from river_pollution_brazil.data.pipeline_dependencies import ASSEMBLY_NODE

    root_dir = str(settings.load(args.config, root_dir=args.root_dir).root_dir)
    if not args.skip_dependency_check:
        try:
            if _enforce_dependencies(
                ASSEMBLY_NODE, "assemble", root_dir, chain=args.chain, config_path=args.config,
                dry_run=args.slurm and args.dry_run,
            ):
                return 1
        except ValueError as exc:
            logger.error("%s", exc)
            return 1

    if args.slurm:
        return _submit_slurm(args, _slurm_job_key(None, "assemble", None), log_dir="log/data/assembly")

    run_assembly(args)
    logger.info("Completed assemble successfully")
    return 0


def run_verification(args: argparse.Namespace) -> int:
    from river_pollution_brazil.data.verification.__main__ import run as run_verification

    args.action = args.verb  # "summary" or "verify"
    run_verification(args)
    return 0
