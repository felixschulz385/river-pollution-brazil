"""``river_pollution_brazil <domain> <verb>``: build_parser() and main()."""

from __future__ import annotations

import argparse
import logging
import sys

from river_pollution_brazil.cli import data
from river_pollution_brazil.cli.common import setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="river_pollution_brazil",
        description="Data pipelines for land use, river pollution and health in Brazil",
    )
    domains = parser.add_subparsers(dest="domain", metavar="DOMAIN", required=True)
    data.register(domains)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command; return 0 on success and 1 on error, never a bare traceback."""
    argv = list(argv if argv is not None else sys.argv[1:])
    setup_logging()
    data.show_source_help(argv)
    parser = build_parser()
    # Verbs that set `forward_unknown` (`data fetch`/`data preprocess`) pass
    # unrecognized flags on to their source module's own parser;
    # argparse.REMAINDER doesn't reliably capture leading "--flag" tokens when
    # it follows other optionals in the same subparser, so we use
    # parse_known_args and forward the leftovers ourselves. Every other verb
    # still rejects unknown arguments.
    args, extra = parser.parse_known_args(argv)
    if getattr(args, "forward_unknown", False):
        args.remainder = extra
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    args.argv = argv
    setup_logging(args.log_level, args.debug)

    try:
        return args.func(args) or 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    except Exception as exc:  # noqa: BLE001 - the top level reports every error
        logger.exception("Error running %s %s: %s", args.domain, getattr(args, "verb", ""), exc)
        return 1
