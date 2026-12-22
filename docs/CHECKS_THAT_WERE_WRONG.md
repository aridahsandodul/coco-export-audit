# Checks that were wrong

**A check that has never been wrong has never been tested.** This file keeps the ones that were wrong while this tool was built. Every entry is real. There are two so far.

---

## 1. A category looked unused because one of its annotations was broken

**The check:** `unused-category` counted only the annotations that passed every structural check.

**Why it failed:** an annotation that lacked its `area` key, or repeated another annotation's id, was set aside, and its category then looked unused. **One defect produced a second, false finding.**

**How it was caught:** by the hand-made tests, before the first run on real data. Each test changes one thing in a clean export and expects exactly one finding. Two of them got two.

**The fix:** a category counts as used when any annotation record names it, even a record that fails another check. The fix is in `checks.py`, in `_index`.

**The general shape:** a record set aside for one problem silently changes the answer to a different question.

---

## 2. A search reported a write-up missing because it read an old copy

**The check:** before any code, the list of defects this tool must reproduce was checked against the portfolio's own write-ups. A search of a local copy found no write-up of the sixth Roboflow defect, bounding-box area stored as segmentation area.

**Why it failed:** the local copy was 15 commits behind GitHub, and GitHub had the write-up, dated 11 December 2026. **The search was right about the copy and wrong about the record.**

**How it was caught:** a later comparison of the local copy with GitHub showed it 15 commits behind, and the current file on GitHub had the write-up.

**The fix:** the copy was brought up to date. The fixtures here are pinned to commit 3d65e1e, and the tests check each fixture's SHA-256 before using it.

**The general shape:** a negative result about a copy reported as a fact about the source.
