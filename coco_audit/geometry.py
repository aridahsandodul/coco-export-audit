"""Polygon and mask geometry, standard library only.

COCO stores a mask as run-length encoding (RLE) over the pixels in
column-major order: down the first column, then down the next. The runs
alternate between background and foreground and always start with a
background run, which may be 0 long. The counts are either a list of
integers or a compressed string; decode_counts and encode_counts implement
the compressed form.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]

# The most characters one value of compressed counts may take. 11 hold any value
# from -2**54 to 2**54 - 1: every run of a mask of up to 2**53 pixels, the largest
# that checks.py decodes, and every difference between two such runs. Reading a
# value takes time that grows with the square of its length, so without this
# limit a crafted string could take minutes.
MAX_VALUE_LENGTH = 11


def polygon_area(flat: Sequence[float]) -> float:
    """Area of a polygon given as [x0, y0, x1, y1, ...], by the shoelace formula."""
    n = len(flat) // 2
    twice = 0.0
    for i in range(n):
        j = (i + 1) % n
        twice += flat[2 * i] * flat[2 * j + 1] - flat[2 * j] * flat[2 * i + 1]
    return abs(twice) / 2.0


def polygon_outline(flat: Sequence[float]) -> float:
    """Length of the closed outline of a polygon given as [x0, y0, x1, y1, ...]."""
    n = len(flat) // 2
    total = 0.0
    for i in range(n):
        j = (i + 1) % n
        total += math.hypot(flat[2 * j] - flat[2 * i], flat[2 * j + 1] - flat[2 * i + 1])
    return total


def polygon_extent(parts: Sequence[Sequence[float]]) -> Box:
    """[x, y, width, height] of the smallest box around every point of every part."""
    xs = [v for part in parts for v in part[0::2]]
    ys = [v for part in parts for v in part[1::2]]
    return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def decode_counts(text: str) -> List[int]:
    """Decode compressed COCO RLE counts into run lengths.

    Each value is written in 5-bit groups, low bits first, each group stored
    as a character offset by 48. Bit 0x20 of a group means another group
    follows; bit 0x10 of the last group is the sign. From the fourth value
    on, each value is stored as its difference from the value two places
    earlier. Raises ValueError on malformed input, and on a value longer
    than MAX_VALUE_LENGTH characters.
    """
    counts: List[int] = []
    pos = 0
    while pos < len(text):
        start = pos
        value = 0
        shift = 0
        more = True
        while more:
            if pos >= len(text):
                raise ValueError("the counts string ends in the middle of a value")
            if pos - start == MAX_VALUE_LENGTH:
                raise ValueError(
                    f"the value at position {start} is longer than {MAX_VALUE_LENGTH} characters, "
                    "the most any run of a mask small enough to check needs"
                )
            group = ord(text[pos]) - 48
            if not 0 <= group <= 63:
                raise ValueError(f"character {text[pos]!r} at position {pos} is not an RLE character")
            value |= (group & 0x1F) << shift
            more = bool(group & 0x20)
            pos += 1
            shift += 5
            if not more and group & 0x10:
                value |= -1 << shift
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def encode_counts(runs: Sequence[int]) -> str:
    """Encode run lengths as compressed COCO RLE counts; the inverse of decode_counts."""
    out = []
    for i, run in enumerate(runs):
        value = run - runs[i - 2] if i > 2 else run
        more = True
        while more:
            group = value & 0x1F
            value >>= 5
            more = value != -1 if group & 0x10 else value != 0
            if more:
                group |= 0x20
            out.append(chr(group + 48))
    return "".join(out)


def mask_runs(counts: object) -> List[int]:
    """Run lengths from RLE 'counts', given either as a list or as a compressed string."""
    if isinstance(counts, str):
        runs = decode_counts(counts)
    elif isinstance(counts, list) and all(
        isinstance(c, int) and not isinstance(c, bool) for c in counts
    ):
        runs = list(counts)
    else:
        raise ValueError("counts must be a list of integers or a compressed string")
    if any(run < 0 for run in runs):
        raise ValueError("counts contain a negative run")
    return runs


def mask_pixels(runs: Sequence[int]) -> int:
    """Number of foreground pixels: every second run, starting with the second."""
    return sum(runs[1::2])


def mask_extent(runs: Sequence[int], height: int) -> Optional[Tuple[int, int, int, int]]:
    """[x, y, width, height] around the foreground pixels, or None if there are none.

    Pixel number p lies in column p // height and row p % height. A run that
    continues into the next column covers the bottom of one column and the
    top of the next, so it spans every row.
    """
    x_min = y_min = math.inf
    x_max = y_max = -math.inf
    pos = 0
    for i, run in enumerate(runs):
        if i % 2 == 1 and run > 0:
            first, last = pos, pos + run - 1
            column_first, column_last = first // height, last // height
            x_min = min(x_min, column_first)
            x_max = max(x_max, column_last)
            if column_first == column_last:
                y_min = min(y_min, first % height)
                y_max = max(y_max, last % height)
            else:
                y_min, y_max = 0, height - 1
        pos += run
    if x_max < 0:
        return None
    return (int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1))
