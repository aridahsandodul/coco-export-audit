"""Compare a COCO export with a Datumaro export of the same task.

Images are matched by file name, without folder or extension. For each image
the annotations are counted per label and type. A count that differs means
one of the two exports lost or added records; this check cannot tell which.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import List, Sequence, Set, Tuple

from .checks import Finding, Index, annotation_kind, plural
from .load import Part

# Datumaro annotation types, as the COCO kind each corresponds to.
# Any other type keeps its own name, so it can only match itself.
DATUMARO_KINDS = {
    "bbox": "box",
    "polygon": "polygon",
    "mask": "mask",
    "points": "keypoints",
    "skeleton": "keypoints",
}


def _base(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def _stem(path: str) -> str:
    return os.path.splitext(_base(path))[0]


def coco_counts(indexes: Sequence[Index]) -> Tuple[Counter, Set[str]]:
    counts: Counter = Counter()
    stems: Set[str] = set()
    for index in indexes:
        names = {
            image_id: _stem(image["file_name"])
            for image_id, image in index.images.items()
            if isinstance(image["file_name"], str)
        }
        stems.update(names.values())
        for ann in index.annotations:
            stem = names.get(ann["image_id"])
            if stem is not None:
                counts[(stem, index.categories[ann["category_id"]], annotation_kind(ann))] += 1
    return counts, stems


def datumaro_counts(parts: Sequence[Part]) -> Tuple[Counter, Set[str]]:
    counts: Counter = Counter()
    stems: Set[str] = set()
    for part in parts:
        label_category = part.data["categories"].get("label")
        labels = label_category.get("labels") if isinstance(label_category, dict) else None
        names = [label.get("name") if isinstance(label, dict) else None for label in labels or []]
        for item in part.data["items"]:
            if not isinstance(item, dict):
                continue
            image = item.get("image")
            path = image.get("path") if isinstance(image, dict) else None
            if isinstance(path, str) and path:
                stem = _stem(path)
            elif isinstance(item.get("id"), (str, int)):
                stem = _base(str(item["id"]))
            else:
                continue
            stems.add(stem)
            annotations = item.get("annotations")
            for ann in annotations if isinstance(annotations, list) else []:
                if not isinstance(ann, dict):
                    continue
                label_id = ann.get("label_id")
                label = "(no label)"
                if isinstance(label_id, int) and not isinstance(label_id, bool) and 0 <= label_id < len(names):
                    if isinstance(names[label_id], str):
                        label = names[label_id]
                kind = DATUMARO_KINDS.get(ann.get("type"), str(ann.get("type")))
                counts[(stem, label, kind)] += 1
    return counts, stems


def crosscheck(indexes: Sequence[Index], datumaro_parts: Sequence[Part]) -> Tuple[List[Finding], str]:
    """Findings, and a one-line summary of what was compared."""
    coco, coco_stems = coco_counts(indexes)
    datumaro, datumaro_stems = datumaro_counts(datumaro_parts)
    findings: List[Finding] = []
    for stem in sorted(coco_stems - datumaro_stems):
        findings.append(Finding("crosscheck-image", "", stem, "in the COCO export only"))
    for stem in sorted(datumaro_stems - coco_stems):
        findings.append(Finding("crosscheck-image", "", stem, "in the Datumaro export only"))
    shared = coco_stems & datumaro_stems
    for key in sorted(set(coco) | set(datumaro)):
        stem, label, kind = key
        if stem in shared and coco[key] != datumaro[key]:
            findings.append(
                Finding("crosscheck-count", "", stem, f"{label} {kind}: {datumaro[key]} in Datumaro, {coco[key]} in COCO")
            )
    summary = (
        f"{plural(len(shared), 'image')} in both; "
        f"{sum(coco.values())} COCO and {sum(datumaro.values())} Datumaro annotations compared"
    )
    return findings, summary


def describe_datumaro(part: Part) -> str:
    items = [item for item in part.data["items"] if isinstance(item, dict)]
    types: Counter = Counter()
    for item in items:
        annotations = item.get("annotations")
        for ann in annotations if isinstance(annotations, list) else []:
            if isinstance(ann, dict):
                types[str(ann.get("type"))] += 1
    detail = ", ".join(f"{kind} {count}" for kind, count in sorted(types.items()))
    text = f"{plural(len(items), 'item')}, {plural(sum(types.values()), 'annotation')}"
    return f"{text} ({detail})" if detail else text
