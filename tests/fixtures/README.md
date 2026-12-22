# Test fixtures

## Real exports

Copies, byte for byte, of annotation files in the fish annotation portfolio, https://github.com/aridahsandodul/fish-annotation-portfolio, at commit 3d65e1e. `tests/test_known_answers.py` checks each file's SHA-256 before it uses the file.

| File here | Zip in the portfolio | File in the zip | Bytes | SHA-256 |
|---|---|---|---|---|
| `fish_cvat/instances_default.json` | `CVAT exports/cvat_fish_run_2026-08-06_FINAL_COCO.zip` | `annotations/instances_default.json` | 28,015 | `19a3cd218dc05f946f1573fd737ae2b0fe8eabee4205be8bb1fee93147594842` |
| `fish_cvat/default.json` | `CVAT exports/cvat_fish_run_2026-08-06_FINAL_DATUMARO.zip` | `annotations/default.json` | 17,398 | `346eec2c379342ed96f8c5ec54136ff332976b2acc4a31142b2c4c6243806fbc` |
| `fish_roboflow/train/_annotations.coco.json` | `Roboflow export/aquaculture-fish-segmentation.v1i.coco-segmentation.zip` | `train/_annotations.coco.json` | 16,227 | `b55a0946df4520350afe5ba40f02abbc762b04b181fe84f484921c6dac265f05` |
| `fish_roboflow/valid/_annotations.coco.json` | `Roboflow export/aquaculture-fish-segmentation.v1i.coco-segmentation.zip` | `valid/_annotations.coco.json` | 3,414 | `b4f24cd3236e8d4b97eca4e197db1eec01dcd88f7b9d51f60e3720840587b793` |

`.gitattributes` keeps git from changing their line endings, so the hashes hold on every checkout.

**What they contain:** annotations, categories and image records (file names and sizes). No images.

**Licence:** the portfolio's NOTICE says its annotations were created from scratch, and the portfolio releases the material authored for it under the MIT licence. The images these files describe are not included here. They come from UnderWater Fish Detection (Roboflow Universe v6), CC BY 4.0. The Roboflow files keep Roboflow's own `info` and `licenses` blocks unchanged; the `licenses` block names CC BY 4.0.

## Hand-made

`synthetic/clean_coco.json` and `synthetic/clean_datumaro.json` were written for this repository. They describe two 100x80 images: a box and a triangle on `a.jpg`, and a 6-pixel mask on `b.jpg`. Both files are clean. `tests/test_checks.py` changes one thing at a time and expects exactly the finding that change should cause.
