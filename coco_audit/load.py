"""Read COCO and Datumaro exports from JSON files or zip archives."""
from __future__ import annotations

import json
import os
import zipfile
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


class InputError(Exception):
    """An input could not be read as the expected kind of export."""


@dataclass
class Part:
    """One JSON document of an export, such as train/_annotations.coco.json."""

    name: str
    data: Dict[str, Any]


def is_coco(doc: object) -> bool:
    return isinstance(doc, dict) and "images" in doc and "annotations" in doc


def is_datumaro(doc: object) -> bool:
    return (
        isinstance(doc, dict)
        and isinstance(doc.get("items"), list)
        and isinstance(doc.get("categories"), dict)
    )


def _parse(raw: bytes, name: str) -> object:
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"{name}: not valid UTF-8 JSON ({exc})") from None
    except RecursionError:
        raise InputError(f"{name}: nested too deeply to read") from None
    except ValueError as exc:  # valid JSON that Python will not read, such as an integer of over 4300 digits
        raise InputError(f"{name}: cannot be read ({exc})") from None


def _is_macos_copy(member: str) -> bool:
    """A file macOS adds to a zip: one in a __MACOSX folder, or one whose name starts with "._"."""
    *folders, name = member.split("/")
    return "__MACOSX" in folders or name.startswith("._")


def _unreadable(path: str, exc: Exception, member: Optional[str] = None) -> InputError:
    reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    where = f"{member}: " if member else ""
    return InputError(f"{path}: the zip cannot be read ({where}{reason})")


def _read_zip(path: str) -> List[Tuple[str, bytes]]:
    """(member name, bytes) for each .json member of a zip, in name order, leaving out
    the copies that macOS adds. The zip module and its decompressors raise many kinds
    of error, and each of them means the zip cannot be read."""
    try:
        archive = zipfile.ZipFile(path)
    except Exception as exc:
        raise _unreadable(path, exc) from None
    with archive:
        names = [
            member
            for member in archive.namelist()
            if member.lower().endswith(".json") and not _is_macos_copy(member)
        ]
        repeated = sorted(member for member, n in Counter(names).items() if n > 1)
        if repeated:
            raise InputError(
                f"{path}: the zip holds {names.count(repeated[0])} files named '{repeated[0]}', "
                "and which one is meant cannot be told"
            )
        members = []
        for member in sorted(names):
            try:
                members.append((member, archive.read(member)))
            except Exception as exc:
                raise _unreadable(path, exc, member) from None
    return members


def _documents(path: str) -> Iterator[Tuple[str, object]]:
    """Yield (name, parsed JSON) for a .json file, or for each .json member of a zip."""
    if not os.path.isfile(path):
        raise InputError(f"{path}: no such file")
    if zipfile.is_zipfile(path):
        for member, raw in _read_zip(path):
            name = f"{os.path.basename(path)}:{member}"
            yield name, _parse(raw, name)
    else:
        try:
            with open(path, "rb") as handle:
                raw = handle.read()
        except OSError as exc:
            raise InputError(f"{path}: cannot be read ({exc.strerror or exc})") from None
        yield path, _parse(raw, path)


def _check_distinct(paths: Sequence[str]) -> None:
    seen = set()
    for path in paths:
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            raise InputError(f"{path}: given twice")
        seen.add(key)


def load_coco(paths: Sequence[str]) -> List[Part]:
    """Every COCO document in the given files; all of them are treated as one export."""
    _check_distinct(paths)
    parts: List[Part] = []
    for path in paths:
        found = [Part(name, doc) for name, doc in _documents(path) if is_coco(doc)]
        if not found:
            raise InputError(
                f"{path}: no COCO JSON found (a COCO document is an object with "
                "'images' and 'annotations')"
            )
        parts.extend(found)
    return parts


def load_datumaro(path: str) -> List[Part]:
    """Every Datumaro document in a .json file or zip, such as annotations/default.json."""
    found = [Part(name, doc) for name, doc in _documents(path) if is_datumaro(doc)]
    if not found:
        raise InputError(
            f"{path}: no Datumaro JSON found (a Datumaro document is an object with "
            "an 'items' list and a 'categories' object)"
        )
    return found
