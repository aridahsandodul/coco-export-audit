"""Check the tests against broken versions of the code.

Each entry in CHANGES below is one deliberate bug. For each, this script copies
the package, the tests and the README into a temporary folder, makes that one
change, and runs the whole test suite there. A change is caught when at least
one test fails. A change no test notices is a gap in the tests. A run is stopped
after TIMEOUT seconds and counts as caught, since a change that makes the tests
hang does not go unnoticed; the line for it says so.

    python tools/mutants.py

Exit status: 0 when every change is caught, 1 when any is missed, 2 when the
tests fail on the unchanged code or a change no longer matches the code (this
list must then be brought up to date). Standard library only; the temporary
folder is removed at the end.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT = 120  # seconds for one run of the test suite

C, X, L, M, G = "checks.py", "crosscheck.py", "load.py", "__main__.py", "geometry.py"

# (what the change breaks, module, text to replace, replacement). Each text must
# occur exactly once in its module.
CHANGES = [
    # The fifteen broken versions a review found passing all 63 tests of the first version.
    ("number check lets NaN and infinity through", C, "        return math.isfinite(value)\n", "        return True\n"),
    ("number check accepts booleans", C,
     "if isinstance(value, bool) or not isinstance(value, (int, float)):",
     "if not isinstance(value, (int, float)):"),
    ("id check accepts booleans", C,
     "return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(value, str)",
     "return isinstance(value, int) or isinstance(value, str)"),
    ("box-bounds checks only the right edge", C,
     "if x < -EPS or y < -EPS or x + w > width + EPS or y + h > height + EPS:",
     "if x + w > width + EPS:"),
    ("segmentation of the wrong type: silent", C,
     'add("bad-value", label, f"segmentation is {_json_type(seg)}, not a list of polygons or an RLE object")',
     "pass"),
    ("category name that is not a string: silent", C,
     "add(\"bad-value\", label, f\"name {_shown(category['name'])} is not a string\")", "pass"),
    ("record that is not an object: silent", C,
     'add("bad-value", f"{section}[{position}]", f"is {_json_type(record)}, not an object")', "pass"),
    ("area that is not a number: silent", C,
     'add("bad-value", label, f"area {_shown(area)} is not a number")', "pass"),
    ("image_id or category_id that is not an id: silent", C,
     'add("bad-value", label, _bad_id(key, target))', "pass"),
    ("RLE size that is not [height, width]: silent", C,
     'add("mask-rle", label, f"RLE size {_shown(shape)} is not [height, width]")', "pass"),
    ("polygon coordinate that is not a number: silent", C,
     'add("polygon-points", label, f"{where} is not a flat list of numbers [x0, y0, x1, y1, ...]")', "pass"),
    ("bounds allowance 0", C, "EPS = 1e-3", "EPS = 0.0"),
    ("bounds allowance 0.9 pixels", C, "EPS = 1e-3", "EPS = 0.9"),
    ("box-against-shape tolerance 1.9 pixels", C, "BBOX_TOLERANCE = 1.0", "BBOX_TOLERANCE = 1.9"),
    ("mask area tolerance 1.9 pixels", C, "MASK_AREA_TOLERANCE = 1.0", "MASK_AREA_TOLERANCE = 1.9"),
    # One more: an image with an unusable size must not be checked as if it had one.
    ("unusable image size read as 0x0", C,
     'size = index.sizes.get(read_id(ann.get("image_id")))',
     'size = index.sizes.get(read_id(ann.get("image_id")), (0.0, 0.0))'),
    # Each fix made after that review, undone one at a time.
    ("an id two records share counts as undeclared", C,
     "if target_id is not None and not section.declares(target_id):",
     "if target_id is not None and target_id not in section.by_id:"),
    ("a record missing a key is not declared", C,
     "        else:\n            scanned.by_id[record_id] = record",
     "        elif not missing:\n            scanned.by_id[record_id] = record"),
    ("an unusable bbox skips the shape checks", C,
     "        bbox = _usable_box(ann, label, add)\n",
     "        bbox = _usable_box(ann, label, add)\n        if bbox is None:\n            continue\n"),
    ("a repeated annotation id skips the shape checks", C,
     '        label = _label("annotations", position, ann, index.annotations.repeated)\n        bbox =',
     '        label = _label("annotations", position, ann, index.annotations.repeated)\n'
     '        if ann.get("id") in index.annotations.repeated:\n            continue\n        bbox ='),
    ("box compared value by value, not edge by edge", C,
     "zip(_edges(bbox), _edges(extent))", "zip(bbox, extent)"),
    ("box area 0 passes on the allowance", C,
     "if area is not None and (area == 0 or abs(area - w * h) > outline_allowance(2 * (w + h))):",
     "if area is not None and abs(area - w * h) > outline_allowance(2 * (w + h)):"),
    ("polygon area 0 passes on the allowance", C,
     "if area == 0 or abs(area - exact) > allowance:", "if abs(area - exact) > allowance:"),
    ("mask area 0 passes on the tolerance", C,
     "if area == 0 or abs(area - pixels) > MASK_AREA_TOLERANCE:", "if abs(area - pixels) > MASK_AREA_TOLERANCE:"),
    ("negative area accepted", C,
     '    if area < 0:\n        add("bad-value", label, f"area {_num(area)} is negative")\n        return None\n', ""),
    ("unused-category matched by name only", C,
     "        if (name, category_id) in used:\n            continue",
     "        if name in {used_name for used_name, _ in used}:\n            continue"),
    ("a section that is not a list reported as missing", C,
     "add(\"bad-value\", \"top level\", f\"'{section}' is {_json_type(value)}, not a list\")",
     "add(\"missing-key\", \"top level\", f\"no '{section}' list\")"),
    ("a mask is checked only when its image has a usable size", C,
     "    mask_height, mask_width = shape\n",
     "    mask_height, mask_width = shape\n    if size is None:\n        return\n"),
    ("no limit on mask size", C, "    if total > MAX_MASK_PIXELS:", "    if False:"),
    ("an integer too large for a float crashes the number check", C,
     "except OverflowError:  # an integer too large to be a float", "except ZeroDivisionError:"),
    ("a renamed file matches only its exported name", X,
     "    if stem not in datumaro_stems and renamed is not None and _stem(renamed[0]) in datumaro_stems:",
     "    if False:"),
    ("an image that cannot be labelled is compared anyway", X,
     "    compared = {stem for stem in shared if stem not in coco.not_compared}", "    compared = shared"),
    ("annotations placed on no image are not mentioned on a count", X,
     "            message += unplaced", "            pass"),
    ("an image only in Datumaro loses the file_name caveat", X,
     '"in the Datumaro export only" + unnamed', '"in the Datumaro export only"'),
    ("nesting too deep to parse is not caught", L,
     '    except RecursionError:\n        raise InputError(f"{name}: nested too deeply to read") from None\n', ""),
    ("an integer too long to parse is not caught", L,
     "    except ValueError as exc:  # valid JSON that Python will not read, such as an integer of over 4300 digits\n"
     '        raise InputError(f"{name}: cannot be read ({exc})") from None\n', ""),
    ("a zip member that cannot be read is not caught", L,
     "            except Exception as exc:\n                raise _unreadable(path, exc, member)",
     "            except ImportError as exc:\n                raise _unreadable(path, exc, member)"),
    ("an error inside the tool is not caught", M,
     "    except Exception as exc:  # any failure here is a bug in this tool",
     "    except ImportError as exc:  # any failure here is a bug in this tool"),
    # The thirty broken versions a second review found passing all 104 tests of the code
    # it read, each written for the code as it is now.
    ("size stored for every image, the last one of an id wins", C,
     "            if image_id in index.images.by_id:\n                index.sizes[image_id]",
     "            if image_id is not None:\n                index.sizes[image_id]"),
    ("box-size checks the width only", C, "    if w <= 0 or h <= 0:", "    if w <= 0:"),
    ("box-size accepts negative sizes", C, "    if w <= 0 or h <= 0:", "    if w == 0 or h == 0:"),
    ("polygon-bounds checks only the right edge", C,
     "px < -EPS or py < -EPS or px > width + EPS or py > height + EPS", "px > width + EPS"),
    ("box-bounds allowance 0.9 pixels on the right edge", C, "x + w > width + EPS", "x + w > width + 0.9"),
    ("polygon-bounds allowance 0.9 pixels on the right edge", C, "px > width + EPS", "px > width + 0.9"),
    ("box against shape compared at the right and bottom edges only", C,
     "zip(_edges(bbox), _edges(extent))", "zip(_edges(bbox)[2:], _edges(extent)[2:])"),
    ("odd number of polygon coordinates: silent", C,
     '        elif len(part) % 2:\n            add("polygon-points", label, f"{where} has an odd number of '
     'coordinates ({len(part)})")\n', ""),
    ("a polygon of 2 points accepted", C, "        elif len(part) < 6:", "        elif len(part) < 4:"),
    ("an image size of 0 or below accepted", C,
     "return _is_number(value) and value > 0 and float(value).is_integer()",
     "return _is_number(value) and float(value).is_integer()"),
    ("an area of NaN or infinity accepted", C,
     "    if not _is_number(area):", "    if not isinstance(area, (int, float)):"),
    ("a polygon coordinate of NaN or infinity accepted", C,
     "        if not all(_is_number(v) for v in part):",
     "        if not all(isinstance(v, (int, float)) for v in part):"),
    ("the box-area note added to every area finding", C,
     "    if bbox is not None and stored > 0 and math.isclose(stored, bbox[2] * bbox[3], rel_tol=1e-3, abs_tol=1.0):",
     "    if bbox is not None:"),
    ("a polygon's box and area checked when some of its parts cannot be read", C,
     "    if len(usable) < len(parts):", "    if not usable:"),
    ("an image with an unreadable segmentation is compared", X,
     '            elif kind == "other":\n                side.not_compared.setdefault(stem, "an annotation\'s '
     'segmentation cannot be read")\n', ""),
    ("annotations on a repeated image id counted as not placed", X,
     "            if image_id in index.images.repeated:\n"
     "                continue  # the images that share this id are not compared\n", ""),
    ("an image with no usable id is compared", X,
     'side.not_compared.setdefault(stem, "its image record has no usable id")', "pass"),
    ("the not-placed note on every count finding", X,
     "            if coco.counts[key] < datumaro[key]:", "            if coco.counts[key] != datumaro[key]:"),
    ("string ids are not ids", C,
     "return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(value, str)",
     "return isinstance(value, int) and not isinstance(value, bool)"),
    ("JSON that cannot be read is not caught", L,
     '    except (UnicodeDecodeError, json.JSONDecodeError) as exc:\n        raise InputError(f"{name}: not valid '
     'UTF-8 JSON ({exc})") from None\n', ""),
    ("a file given twice in two spellings is read twice", L,
     "        key = os.path.normcase(os.path.abspath(path))", "        key = path"),
    ("zip members must end in lower-case .json", L,
     'if member.lower().endswith(".json")', 'if member.endswith(".json")'),
    ("negative Datumaro label ids accepted", X,
     "and 0 <= label_id < len(names):", "and label_id < len(names):"),
    ("Datumaro points not matched with keypoints", X, '    "points": "keypoints",\n', ""),
    ("RLE size accepts booleans", C,
     "all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in shape)",
     "all(isinstance(v, int) and v > 0 for v in shape)"),
    ("RLE size accepts 0 and below", C,
     "all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in shape)",
     "all(isinstance(v, int) and not isinstance(v, bool) for v in shape)"),
    ("a mask of exactly 2**53 pixels called too large", C,
     "    if total > MAX_MASK_PIXELS:", "    if total >= MAX_MASK_PIXELS:"),
    ("the file summary leaves out the annotation kinds", C,
     '    return f"{text} ({detail})" if detail else text', "    return text"),
    ("findings name their file by path, not by [n]", M,
     '    where = f"{numbers.get(finding.part, finding.part)} {finding.record}" if finding.part else finding.record',
     '    where = f"{finding.part} {finding.record}" if finding.part else finding.record'),
    ("findings not sorted defects first", M,
     "    shown.sort(key=lambda finding: finding.severity != DEFECT)  # defects first, otherwise as found", "    pass"),
    # Each fix made after the second review, undone one at a time.
    ("a zip that cannot be opened is caught only when damaged", L,
     "        archive = zipfile.ZipFile(path)\n    except Exception as exc:",
     "        archive = zipfile.ZipFile(path)\n    except zipfile.BadZipFile as exc:"),
    ("a zip member that cannot be read is caught only when damaged", L,
     "            except Exception as exc:\n                raise _unreadable(path, exc, member)",
     "            except zipfile.BadZipFile as exc:\n                raise _unreadable(path, exc, member)"),
    ("the files macOS adds to a zip are read", L,
     'if member.lower().endswith(".json") and not _is_macos_copy(member)', 'if member.lower().endswith(".json")'),
    ("two zip members of one name are both read", L,
     "        if repeated:\n            raise InputError(", "        if False:\n            raise InputError("),
    ("output closed early ends in an error", M, "    if isinstance(exc, BrokenPipeError):\n        return True\n", ""),
    ("a reader that exits before reading anything ends in an error on Windows", M,
     "    if exc.errno != errno.EINVAL:\n        return False\n", "    return False\n"),
    ("a write that fails on a file is taken for a reader that stopped", M,
     "        return stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)", "        return True"),
    ("no limit on the length of an RLE value", G, "MAX_VALUE_LENGTH = 11", "MAX_VALUE_LENGTH = 1000"),
    ("a category whose id two categories use is not used", C,
     "        if index.categories.declares(category_id):\n            index.used_categories.add(category_id)",
     "        if category_id in index.categories.by_id:\n            index.used_categories.add(category_id)"),
    ("a category whose id two categories use counts as used only in its own file", C,
     "            if category_id in index.used_categories:\n                used.add((name, category_id))",
     "            if category_id in index.used_categories and category_id in index.categories.by_id:\n"
     "                used.add((name, category_id))"),
    ("width and height checked only when both are present", C,
     'bad = [key for key in ("width", "height") if key in image and not _is_size(image[key])]',
     'bad = [key for key in ("width", "height") if "width" in image and "height" in image '
     "and not _is_size(image[key])]"),
    ("an id written as 1.0 is not read as 1", C,
     "    if isinstance(value, float) and value.is_integer():\n        return int(value)\n", ""),
    ("COCO images of one name without folder or extension are compared", X,
     "        if n > 1:\n            side.not_compared[stem]",
     "        if False:\n            side.not_compared[stem]"),
    ("an image size of 100.5 accepted", C,
     "return _is_number(value) and value > 0 and float(value).is_integer()",
     "return _is_number(value) and value > 0"),
    ("a polygon's bounds checked only when every part can be read", C,
     "    # Each part that can be read is checked against the image, even when another part cannot.\n"
     "    if size is not None:",
     "    if len(usable) < len(parts):\n        return\n    if size is not None:"),
    ("a mask of another size than its image is not read", C,
     '            f"image is {_num(width)}x{_num(height)}",\n        )\n',
     '            f"image is {_num(width)}x{_num(height)}",\n        )\n        return\n'),
    ("the box of a mask of another size is checked where its pixels would lie", C,
     "    if bbox is not None and not other_size and _off(bbox, extent):",
     "    if bbox is not None and _off(bbox, extent):"),
    ("a category that cannot be named gets the old, single reason", X,
     "return None, \"two or more categories use an annotation's category id\"",
     "return None, \"an annotation's category cannot be named\""),
]


def run_tests(folder):
    """(passed, first failing test) for the test suite in a copy of the repo."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "unittest"],
            cwd=folder,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {TIMEOUT} s"
    failed = re.search(r"^(?:FAIL|ERROR): (\S+) \((\S+)\)", result.stderr, re.M)
    if not failed:
        return result.returncode == 0, ""
    test, where = failed.groups()
    if where.endswith("." + test):  # Python 3.11 and later repeat the test's name here
        where = where[: -len(test) - 1]
    return result.returncode == 0, f"{where.rsplit('.', 1)[-1]}.{test}"


def copy_repo(target):
    for sub in ("coco_audit", "tests"):
        shutil.copytree(
            os.path.join(REPO, sub), os.path.join(target, sub), ignore=shutil.ignore_patterns("__pycache__")
        )
    shutil.copy(os.path.join(REPO, "README.md"), target)


def read(path):
    """A module's text with its line endings read as \\n, whatever git checked out."""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def main():
    stale = []
    for name, module, old, _ in CHANGES:
        count = read(os.path.join(REPO, "coco_audit", module)).count(old)
        if count != 1:
            stale.append(f"{name}: its text occurs {count} times in {module}")
    if stale:
        print("These changes no longer match the code; update CHANGES first:\n  " + "\n  ".join(stale))
        return 2

    missed = []
    with tempfile.TemporaryDirectory() as tmp:
        baseline = os.path.join(tmp, "unchanged")
        copy_repo(baseline)
        passed, first = run_tests(baseline)
        if not passed:
            print(f"The tests fail on the unchanged code ({first}); fix that first.")
            return 2
        for number, (name, module, old, new) in enumerate(CHANGES, 1):
            target = os.path.join(tmp, f"change{number:02d}")
            copy_repo(target)
            path = os.path.join(target, "coco_audit", module)
            text = read(path)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text.replace(old, new))
            passed, first = run_tests(target)
            if passed:
                missed.append(name)
            print(f"{number:2d}  {'MISSED' if passed else 'caught'}  {name}" + (f"  [{first}]" if first else ""))
    print(f"{len(CHANGES)} changes: {len(CHANGES) - len(missed)} caught, {len(missed)} missed.")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
