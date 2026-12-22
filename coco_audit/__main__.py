"""Command line: python -m coco_audit EXPORT [EXPORT ...] [--datumaro PATH] [--ignore CODES]"""
from __future__ import annotations

import argparse
import errno
import os
import stat
import sys
from typing import Dict, List, Optional, Sequence

from . import __version__
from .checks import CODES, DEFECT, Finding, audit, describe, plural
from .crosscheck import crosscheck, describe_datumaro
from .load import InputError, load_coco, load_datumaro

EXIT_CLEAN, EXIT_FINDINGS, EXIT_ERROR, EXIT_INTERNAL = 0, 1, 2, 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m coco_audit",
        description=(
            "Audit a COCO annotation export: one JSON file, several split files, or a zip. "
            "All inputs are read as one export."
        ),
        epilog=(
            "Exit status: 0 no findings, 1 findings, 2 an input could not be read, "
            "3 this tool failed (a bug, not a finding)."
        ),
    )
    parser.add_argument("exports", nargs="+", metavar="EXPORT", help="COCO JSON file or zip")
    parser.add_argument(
        "--datumaro",
        metavar="PATH",
        help="Datumaro JSON file or zip of the same task, to cross-check annotation counts",
    )
    parser.add_argument(
        "--ignore",
        default="",
        metavar="CODES",
        help="finding codes to leave out, separated by commas",
    )
    parser.add_argument("--version", action="version", version=f"coco-export-audit {__version__}")
    return parser


def _line(finding: Finding, numbers: Dict[str, str]) -> str:
    where = f"{numbers.get(finding.part, finding.part)} {finding.record}" if finding.part else finding.record
    return f"{finding.severity.upper():<8} {finding.code:<20} {where}: {finding.message}"


def _write(text: str) -> None:
    """Print the report. When whatever reads it stops early, as head does, the rest is
    dropped without an error, so the exit status stays the one for the whole report."""
    try:
        print(text, flush=True)
    except OSError as exc:
        if not _reader_stopped(exc):
            raise
        # Python flushes the output again as it exits: send that to the null device.
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except (OSError, ValueError):  # an output with no file descriptor
            pass


def _reader_stopped(exc: OSError) -> bool:
    """Whether a failed write of the report means that whatever reads it stopped reading.
    A write to a pipe whose reader has gone fails with a broken pipe or, on Windows when
    the reader exited before reading anything, with EINVAL."""
    if isinstance(exc, BrokenPipeError):
        return True
    if exc.errno != errno.EINVAL:
        return False
    try:
        return stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)
    except (OSError, ValueError):  # an output with no file descriptor
        return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the audit. An error raised while it runs exits 3, not 1, so that it
    cannot be read as findings about the export."""
    try:
        return _run(argv)
    except Exception as exc:  # any failure here is a bug in this tool
        print(
            f"error: coco-export-audit failed ({type(exc).__name__}: {exc}). "
            "This is a bug in the tool, not a finding about the export.",
            file=sys.stderr,
        )
        return EXIT_INTERNAL


def _run(argv: Optional[Sequence[str]]) -> int:
    args = _parser().parse_args(argv)
    ignore = {code.strip() for code in args.ignore.split(",") if code.strip()}
    unknown = sorted(ignore - set(CODES))
    if unknown:
        print(
            f"error: unknown finding code: {', '.join(unknown)}. Codes: {', '.join(CODES)}",
            file=sys.stderr,
        )
        return EXIT_ERROR
    try:
        parts = load_coco(args.exports)
        datumaro_parts = load_datumaro(args.datumaro) if args.datumaro else []
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    findings, indexes = audit(parts)
    lines: List[str] = [f"coco-export-audit {__version__}", f"Read {plural(len(parts), 'COCO file')}:"]
    numbers: Dict[str, str] = {}
    for number, (part, index) in enumerate(zip(parts, indexes), 1):
        numbers[part.name] = f"[{number}]"
        lines += [f"  [{number}] {part.name}", f"      {describe(index)}"]
    if datumaro_parts:
        lines.append(f"Read {plural(len(datumaro_parts), 'Datumaro file')}:")
        for part in datumaro_parts:
            lines += [f"  {part.name}", f"      {describe_datumaro(part)}"]
        cross, summary = crosscheck(indexes, datumaro_parts)
        lines.append(f"Cross-check: {summary}")
        findings += cross

    shown = [finding for finding in findings if finding.code not in ignore]
    shown.sort(key=lambda finding: finding.severity != DEFECT)  # defects first, otherwise as found
    hidden = len(findings) - len(shown)
    lines.append("")
    lines += [_line(finding, numbers) for finding in shown]
    if shown:
        defects = sum(finding.severity == DEFECT for finding in shown)
        summary_line = (
            f"{plural(len(shown), 'finding')}: {plural(defects, 'defect')}, "
            f"{plural(len(shown) - defects, 'warning')}."
        )
    else:
        summary_line = "No findings to show." if hidden else "No findings."
    if hidden:
        summary_line += f" {plural(hidden, 'finding')} left out by --ignore."
    lines += ([""] if shown else []) + [summary_line]
    _write("\n".join(lines))
    return EXIT_FINDINGS if shown else EXIT_CLEAN


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
