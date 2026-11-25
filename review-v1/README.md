# LaneDiff-Synth and LaneFiLM review package v1

For Professor Yong-Gu Lee. This is a private first review release; v1 names this
package, not a new dataset version. Recovered spatial implementation; the exact historical headline constructor/checkpoint binding remains unresolved.

## What is included

Actual scene JSONs, original reference polylines, source metadata and original
recorded split lists are included. Scene IDs and filenames are preserved.
Source data version: LaneDiff-Synth-v4.3-hard-pilot. Counts: {"train": 10350, "eval": 1080}.
Dataset location was resolved from the selected run configuration, not guessed
from a similarly named folder. `configs/original_run_manifest.json` is unchanged.
`configs/DATA_CONTRACT.json` explains the historical/current metadata mismatch.
No native driving-planner adapters, third-party dataset or pretrained weight is included.

`data/dataset/` contains the scenes and original meta files;
`data/splits/` contains portable lists plus untouched original index lists;
`generator/` contains current/recovered generator candidates with settings and status;
`lanefilm/` contains the loader, field construction, model, training/evaluation sources;
`configs/` contains original records, dependency inventory and explicit review profile.
`MANIFEST.csv` records relative path, byte size and SHA-256 of every payload file
except itself. ZIP integrity and extracted payload hashes are checked separately.

## Open one real scene and trace the code

From this extracted folder, these commands do not depend on the original DGX paths:

```bash
python -B tools/verify_release.py --root .
python -B tools/open_scene.py --root . --out ../review_preview
python -B tools/smoke_scene.py --root . --out ../cpu_smoke
```

Open `../review_preview/scene.html` in a browser. It displays actual source
centerlines, boundaries and the designated reference. `cpu_smoke` contains
`map_13x96x96.npy`, `reference_world_48x2.npy`, `centerline_field.svg` and a status
JSON if the original loader/dependencies worked. The model result is a
random-weight output-shape test, not a planner result. There is no checkpoint,
training, gradient update, generator execution or GPU process interaction.
Map/scene plots are inspection views, not manuscript performance evidence.
To inspect another scene, add `--scene EXACT_SCENE_ID` to `open_scene.py`.

The JSON reference is read by `MultiLaneJsonDataset._expert`; `_lanes`,
`_start_goal`, `_lane_fields` and `_condition_map` build thirteen semantic fields.
`_build_item` yields `[13,96,96]` map and `[48,2]` normalized path. The recovered
`ConditionalUnet1D` consumes `[1,48,2]` noisy paths and the map and predicts
`[1,48,2]` noise. It does not assign physical time. See `lanefilm/READING_TRACE.md`.
The centerline field is Gaussian proximity to stored vertices, sigma 0.8 m.

If dependencies are missing, the dependency-free JSON/preview/hash checks still
work. Read the recorded status rather than assuming the model was tested.
Do not install packages automatically or run a training script to view a scene.

## Generation and historical scope

Read `generator/GENERATION_TRACE.md` and `configs/SOURCE_RECOVERY.json`.
Working filenames mentioning v4.3 can contain later V4.4 code. Version-compatible
Git/audit candidates, if found, are retained with hashes and commits; they are
not certified as the exact producer. Sources are not executed or regenerated.
The original stored geometries/references are the release data.
Training/evaluation entry points are supplied for inspection. Their complete
production execution is untested; a current Spatial V4.4 guard must not be
removed to run V4.3 data. The review profile declares GroupNorm groups=8 as a
reconstruction choice. No unsupported checkpoint has been bundled.

The current-source evaluator's trimmed-P95 heading statistic must not be
silently equated with a historical maximum-based manuscript definition.
SSR, later spatial diagnostics and native simulation scores are distinct.

If a scene referenced a local asset, its bytes are included and the location is
recorded in `data/ASSET_RELOCATIONS.json`. Only copied path strings are relocated;
numeric geometry is unchanged. Unchanged originals of rewritten scenes are
retained in `data/original_scene_bytes/`. Source and portable hashes are separate.
Reference paths embedded in JSON remain embedded; no reconstruction replaces them.

## Checks recorded on the packaging machine

```json
{
  "scene_id": "v43_train_000000",
  "map_check": "PASS_ORIGINAL_LOADER_REAL_SCENE",
  "model_check": "PASS_RANDOM_WEIGHT_CPU_SHAPE_ONLY",
  "optimizer_steps": 0,
  "original_failed_check_preserved": "verification/import_bootstrap_fix1_ni7ym9xv"
}
```

Exact invocations and Python dependency versions are recorded under
`verification/` and `configs/DEPENDENCIES.json`. Original sources are read-only.
The final ZIP is extracted again and all final payload hashes/split identities
are checked. The CPU result from the first extraction applies to the same code,
scene and profile bytes; it is not needlessly rerun after documentation is added.
Read `verification/GAPS.md` for missing files, unresolved source history and
untested stages. This is a review release, not historical certification or
submission/training clearance. No license or public redistribution right is
invented; original license files, when available, are preserved.

## Private GitHub handoff

See `GITHUB_UPLOAD.md`. No repository is created and nothing is pushed by the
packager. Keep the first review private. Review the source/license notes and
size report before deciding how to store the full dataset. Supply the final ZIP
with its receipt/checksum; a Git LFS pointer alone is not the actual dataset.

## Import bootstrap correction

The review helper was corrected on 25 November 2026 to import the packaged core modules before loading the dataset. Current results are in verification/RESULTS.json; the earlier failed check is retained at verification/import_bootstrap_fix1_ni7ym9xv. Original dataset and model source bytes were not changed. This corrected working copy is the GitHub review version; the earlier Downloads ZIP remains unchanged.
