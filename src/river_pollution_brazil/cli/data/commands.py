"""argparse wiring of the ``data`` domain."""

from __future__ import annotations

import argparse
import importlib

from river_pollution_brazil.cli.common import (
    add_config_arg,
    add_logging_args,
    add_slurm_arg,
    add_source_arg,
)
from river_pollution_brazil.cli.data import handlers
from river_pollution_brazil.data.sources.registry import SOURCE_REGISTRY


def register(domains: argparse._SubParsersAction) -> None:
    from river_pollution_brazil.data.assembly.__main__ import (
        configure_parser as configure_assembly_parser,
    )
    from river_pollution_brazil.data.verification.__main__ import (
        configure_parser as configure_verification_parser,
    )

    data = domains.add_parser("data", help="data sources: list, fetch, preprocess, assemble, summary, verify")
    verbs = data.add_subparsers(dest="verb", metavar="VERB", required=True)

    ls = verbs.add_parser("list", help="the registered sources, their steps and prerequisites")
    add_logging_args(ls)
    ls.set_defaults(func=handlers.list_sources)

    for verb, help_text in (("summary", "Summarize pipeline completeness"), ("verify", "Verify preprocessed outputs")):
        parser = verbs.add_parser(verb, help=help_text)
        configure_verification_parser(parser, include_action=False)
        add_logging_args(parser)
        parser.set_defaults(func=handlers.run_verification)

    fetch = verbs.add_parser(
        "fetch",
        help="Fetch raw data for a source",
        epilog="--source and --slurm must precede source-specific flags.",
    )
    add_source_arg(fetch, sorted(SOURCE_REGISTRY))
    add_config_arg(fetch)
    add_slurm_arg(fetch)
    _add_dependency_flags(fetch)
    add_logging_args(fetch)
    fetch.set_defaults(func=handlers.run_source_verb, forward_unknown=True)

    preprocess = verbs.add_parser(
        "preprocess",
        help="Preprocess a source's raw data",
        epilog="--source, --phase, and --slurm must precede source-specific flags.",
    )
    add_source_arg(preprocess, sorted(SOURCE_REGISTRY))
    preprocess.add_argument(
        "--phase",
        choices=["extract", "aggregate"],
        default=None,
        help="For sources with a two-stage preprocess: raw extraction vs. roll-up into upstream panels.",
    )
    add_config_arg(preprocess)
    add_slurm_arg(preprocess)
    _add_dependency_flags(preprocess)
    add_logging_args(preprocess)
    preprocess.set_defaults(func=handlers.run_source_verb, forward_unknown=True)

    assemble = verbs.add_parser("assemble", help="Join preprocessed sources into an analysis-ready dataset")
    configure_assembly_parser(assemble, include_action=False)
    add_slurm_arg(assemble)
    _add_dependency_flags(assemble)
    add_logging_args(assemble)
    assemble.set_defaults(func=handlers.run_assemble)


def _add_dependency_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--chain",
        action="store_true",
        help=(
            "Auto-run any unmet prerequisite fetch/preprocess steps first, in "
            "dependency order, before this one. Prerequisite steps always run "
            "locally, even when combined with --slurm (only the originally "
            "requested step is submitted to Slurm)."
        ),
    )
    parser.add_argument(
        "--skip-dependency-check",
        action="store_true",
        help="Bypass the prerequisite check and run even if prerequisites aren't satisfied.",
    )


def show_source_help(argv: list[str]) -> None:
    """If this is `data fetch|preprocess --source X --help`, show X's own
    flags (not just --source/--phase/--slurm) and exit. `--help` on the
    generic `fetch`/`preprocess` subparser can't see them since they're only
    known once --source is resolved.
    """
    if len(argv) < 2 or argv[0] != "data" or argv[1] not in ("fetch", "preprocess"):
        return
    if "--help" not in argv and "-h" not in argv:
        return
    if "--source" not in argv:
        return
    source = argv[argv.index("--source") + 1]
    if source not in SOURCE_REGISTRY:
        return

    module = importlib.import_module(f"{SOURCE_REGISTRY[source]['package']}.__main__")
    source_parser = argparse.ArgumentParser(
        prog=f"river_pollution_brazil data {argv[1]} --source {source}",
        description=f"'{argv[1]}' flags for source '{source}' (in addition to --source/--phase/--slurm).",
    )
    module.configure_parser(source_parser, include_action=False)
    source_parser.parse_args(["--help"])  # always exits
