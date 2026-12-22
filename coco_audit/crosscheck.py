"""Compare a COCO export with a Datumaro export of the same task.

Images are matched by file name, without folder or extension; a file renamed by
an exporter also matches its original name. For each image the annotations are
counted per label and type. A count that differs means one of the two exports
lost or added records; this check cannot tell which.

A COCO record too damaged to place or label is not guessed at. The image it
belongs to is left out of the comparison, and the summary says which and why.
So are COCO images that have the same name without folder or extension, since
which of them a Datumaro item is cannot be told.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .checks import Finding, Index, annotation_kind, original_name, plural, read_id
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


def _datumaro_type(ann: dict) -> str:
    kind = ann.get("type")
    return kind if isinstance(kind, str) else "(no type)"


@dataclass
class CocoSide:
    counts: Counter = field(default_factory=Counter)  # (stem, label, kind) -> annotations
    stems: Set[str] = field(default_factory=set)  # every image with a usable file name
    not_compared: Dict[str, str] = field(default_factory=dict)  # stem -> why its counts are not compared
    unnamed_images: int = 0  # image records with no usable file name
    unplaced: int = 0  # annotations that cannot be placed on a named image


def _matching_stem(image: dict, name: str, datumaro_stems: Set[str]) -> str:
    """The image's stem, or its original stem when it was renamed and only that one
    is in the Datumaro export."""
    stem = _stem(name)
    renamed = original_name(image)
    if stem not in datumaro_stems and renamed is not None and _stem(renamed[0]) in datumaro_stems:
        return _stem(renamed[0])
    return stem


def _label(index: Index, category_id: object) -> Tuple[Optional[str], str]:
    """The name of the category an annotation names, or None and why it cannot be told."""
    category_id = read_id(category_id)
    if category_id is None:
        return None, "an annotation has no usable category_id"
    if category_id in index.categories.repeated:
        return None, "two or more categories use an annotation's category id"
    category = index.categories.by_id.get(category_id)
    if category is None:
        return None, "an annotation's category is not declared"
    name = category.get("name")
    if not isinstance(name, str):
        return None, "an annotation's category has no usable name"
    return name, ""


def coco_side(indexes: Sequence[Index], datumaro_stems: Set[str]) -> CocoSide:
    side = CocoSide()
    images_named: Counter = Counter()  # stem -> COCO image records with that name
    for index in indexes:
        stem_of: Dict[object, str] = {}
        for _, image in index.images.records:
            name = image.get("file_name")
            if not isinstance(name, str):
                side.unnamed_images += 1
                continue
            stem = _matching_stem(image, name, datumaro_stems)
            side.stems.add(stem)
            images_named[stem] += 1
            image_id = read_id(image.get("id"))
            if image_id is None:
                side.not_compared.setdefault(stem, "its image record has no usable id")
            elif image_id in index.images.by_id:
                stem_of[image_id] = stem
            else:
                side.not_compared.setdefault(stem, "another image record has the same id")
        for _, ann in index.annotations.records:
            image_id = read_id(ann.get("image_id"))
            if image_id in index.images.repeated:
                continue  # the images that share this id are not compared
            stem = stem_of.get(image_id)
            if stem is None:
                side.unplaced += 1
                continue
            label, why = _label(index, ann.get("category_id"))
            kind = annotation_kind(ann)
            if label is None:
                side.not_compared.setdefault(stem, why)
            elif kind == "other":
                side.not_compared.setdefault(stem, "an annotation's segmentation cannot be read")
            else:
                side.counts[(stem, label, kind)] += 1
    for stem, n in images_named.items():
        if n > 1:
            side.not_compared[stem] = f"{n} COCO images have this name without folder or extension"
    return side


def datumaro_counts(parts: Sequence[Part]) -> Tuple[Counter, Set[str]]:
    counts: Counter = Counter()
    stems: Set[str] = set()
    for part in parts:
        label_category = part.data["categories"].get("label")
        labels = label_category.get("labels") if isinstance(label_category, dict) else None
        names = [
            label.get("name") if isinstance(label, dict) else None
            for label in (labels if isinstance(labels, list) else [])
        ]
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
                kind = _datumaro_type(ann)
                counts[(stem, label, DATUMARO_KINDS.get(kind, kind))] += 1
    return counts, stems


def crosscheck(indexes: Sequence[Index], datumaro_parts: Sequence[Part]) -> Tuple[List[Finding], str]:
    """Findings, and a one-line summary of what was compared."""
    datumaro, datumaro_stems = datumaro_counts(datumaro_parts)
    coco = coco_side(indexes, datumaro_stems)
    findings: List[Finding] = []
    for stem in sorted(coco.stems - datumaro_stems):
        findings.append(Finding("crosscheck-image", "", stem, "in the COCO export only"))
    unnamed = ""
    if coco.unnamed_images == 1:
        unnamed = ", unless it is the COCO image record that has no usable file_name"
    elif coco.unnamed_images:
        unnamed = f", unless it is one of the {coco.unnamed_images} COCO image records that have no usable file_name"
    for stem in sorted(datumaro_stems - coco.stems):
        findings.append(Finding("crosscheck-image", "", stem, "in the Datumaro export only" + unnamed))

    shared = coco.stems & datumaro_stems
    compared = {stem for stem in shared if stem not in coco.not_compared}
    unplaced = ""
    if coco.unplaced:
        unplaced = (
            f"; {plural(coco.unplaced, 'COCO annotation')} could not be placed on an image "
            "and may account for this"
        )
    for key in sorted(set(coco.counts) | set(datumaro)):
        stem, label, kind = key
        if stem in compared and coco.counts[key] != datumaro[key]:
            message = f"{label} {kind}: {datumaro[key]} in Datumaro, {coco.counts[key]} in COCO"
            if coco.counts[key] < datumaro[key]:
                message += unplaced
            findings.append(Finding("crosscheck-count", "", stem, message))

    summary = f"{plural(len(shared), 'image')} in both"
    left_out = sorted(shared - compared)
    if left_out:
        reasons = "; ".join(f"{stem}: {coco.not_compared[stem]}" for stem in left_out)
        summary += f", {len(left_out)} not compared ({reasons})"
    coco_total = sum(n for (stem, _, _), n in coco.counts.items() if stem in compared)
    datumaro_total = sum(n for (stem, _, _), n in datumaro.items() if stem in compared)
    summary += f"; {coco_total} COCO and {datumaro_total} Datumaro annotations compared"
    if coco.unplaced:
        summary += f"; {plural(coco.unplaced, 'COCO annotation')} not placed on any image"
    return findings, summary


def describe_datumaro(part: Part) -> str:
    items = [item for item in part.data["items"] if isinstance(item, dict)]
    types: Counter = Counter()
    for item in items:
        annotations = item.get("annotations")
        for ann in annotations if isinstance(annotations, list) else []:
            if isinstance(ann, dict):
                types[_datumaro_type(ann)] += 1
    detail = ", ".join(f"{kind} {count}" for kind, count in sorted(types.items()))
    text = f"{plural(len(items), 'item')}, {plural(sum(types.values()), 'annotation')}"
    return f"{text} ({detail})" if detail else text
