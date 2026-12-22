"""Check the tests against broken versions of the code.

Each entry in CHANGES below is one deliberate bug. For each, this script copies
the package, the tests and the README into a temporary folder, makes that one
change, and runs the whole test suite there. A change is caught when at least
one test fails. A change no test notices is a gap in the tests.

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

C, X, L, M = "checks.py", "crosscheck.py", "load.py", "__main__.py"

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
     'add("bad-value", label, f"{key} {_shown(target)} is not an integer or a string")', "pass"),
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
     "size = index.sizes.get(image_id) if is_id(image_id) else None",
     "size = index.sizes.get(image_id, (0.0, 0.0)) if is_id(image_id) else None"),
    # Each fix made after that review, undone one at a time.
    ("an id two records share counts as undeclared", C,
     "elif not section.declares(target):", "elif target not in section.by_id:"),
    ("a record missing a key is not declared", C,
     "        elif is_id(record_id):\n            scanned.by_id[record_id] = record",
     "        elif is_id(record_id) and not missing:\n            scanned.by_id[record_id] = record"),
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
    ("a damaged zip is not caught", L, "    except ZIP_ERRORS as exc:", "    except ImportError as exc:"),
    ("an error inside the tool is not caught", M,
     "    except Exception as exc:  # any failure here is a bug in this tool",
     "    except ImportError as exc:  # any failure here is a bug in this tool"),
]


def run_tests(folder):
    """(passed, first failing test) for the test suite in a copy of the repo."""
    result = subprocess.run(
        [sys.executable, "-m", "unittest"],
        cwd=folder,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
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
