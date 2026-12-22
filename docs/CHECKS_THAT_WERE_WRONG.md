# Checks that were wrong

**A check that has never been wrong has never been tested.** This file keeps the ones that were wrong while this tool was built. Every entry is real. There are five so far.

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

---

## 3. Entry 1's fix reached one check and missed two

**The check:** `bad-reference` and the cross-check read only the records that passed every structural check, the same mistake entry 1 fixed for `unused-category` alone.

**Why it failed:** an image without its `height` key was set aside, so both annotations on it were reported as pointing at an image that "no image has". A category without its `name` turned its annotation into a bad reference and, with `--datumaro`, a count that differed between the two exports. When two images shared an id, an annotation with that id was checked against the first image's size only, and a box that fit the second image was reported as reaching outside the first. **The same move also hid defects:** an annotation whose box was not four numbers, or whose category was not declared, skipped every shape check, and a repeated annotation id stopped every other check on the record.

**How it was caught:** by a read-only review of the code by a second agent, limited to reading files. It listed these cases from the code. Each one cited here was then run and reproduced.

**The fix:** every record that is an object stays in the index. A record with a defect is reported once for that defect and keeps every check that does not need what it lacks. An id counts as declared when any record has it, so a missing key or a repeated id is reported on the record itself, not on everything that points to it. Checks that need to know which record an id means, such as an annotation's image bounds and the cross-check's labels, skip an id that two records share. The fix is in `checks.py` and `crosscheck.py`.

**The general shape:** fixing one instance of a bug is not fixing the class. After a fix, find every other reader of the same data.

---

## 4. Fifteen broken versions passed every test

**The check:** the test suite itself. The README said tolerances were tested at their edges.

**Why it failed:** the same review listed changes to `checks.py` that it expected no test to notice. Fifteen copies of the code, each with one such change, passed all 63 tests: 3 that let NaN, infinity or booleans through as numbers or ids; 1 that checked only the right edge of a box against its image; 7 that made an error branch silent; and 4 that moved a tolerance: the bounds allowance to 0 and to 0.9 pixels, the box-against-shape tolerance to 1.9 and the mask area tolerance to 1.9. **The README's claim held for 2 of the 5 thresholds**, the two area allowances.

**How it was caught:** the review named the gaps from reading the code. A mutation run confirmed them: each changed copy was made in a scratch folder and the full suite run against it.

**The fix:** a test for each of the fifteen, and each threshold is now tested on both sides of its edge. The mutation run was repeated on the fixed code with 38 changed copies: the fifteen, rewritten for the new code; one that reads an unusable image size as 0x0; and 22 that each undo one fix made after the review. Every copy fails at least one of the 104 tests. The script is [tools/mutants.py](../tools/mutants.py), so the run can be repeated.

**The general shape:** a test suite that has never failed against a broken version of the code has not been shown to test anything.

---

## 5. A crash looked like a finding

**The check:** the exit status: 0 for no findings, 1 for findings, 2 for an input that could not be read.

**Why it failed:** Python exits 1 on an error nothing catches. An image width of 10^400, an integer of 401 digits, crashed the number check. An integer of 5,000 digits could not be read at all, and 100,000 nested brackets went past Python's recursion limit. **All three ended in a traceback and exit status 1, the code for findings.** A script that trusted the status would have read a crash as a defective export.

**How it was caught:** the review predicted all three from the code. Running them confirmed each one.

**The fix:** a number too large to use is reported as `bad-value` and the run goes on. An input that cannot be read exits 2 with the reason. Any other error raised while the tool runs exits 3, with a message saying it is a bug in the tool, not a finding about the export. Tests hold each path.

**The general shape:** when a crash and a result share an exit status, the status says nothing.
