# LaneDiff-Synth and LaneFiLM

LaneDiff-Synth V4.3 is a synthetic driving dataset for spatial route planning. Each scene contains lane geometry, a source and target lane, a start and goal, and a stored reference path. LaneFiLM uses a 13-channel map built from the scene to condition a diffusion denoiser over 48 two-dimensional waypoints.

## Dataset contents

| Split | Scenes | Scenes per class | Scenes per class and construction level |
| --- | ---: | ---: | ---: |
| Train | 10,350 | 690 | 230 |
| Evaluation | 1,080 | 72 | 24 |
| Total | 11,430 | 762 | 254 |

The 15 scenario classes cover lane following, curved obstacle avoidance, lane changes around static or dynamic obstacles, merges, splits, lane drops, cross and T intersections, Y-junction branches, and pedestrian crosswalks. Each class has easy, medium, and hard construction levels. The archived metadata records seed `20260719` for training and `21260722` for evaluation.

Scene JSONs preserve lane centerlines and boundaries, lane IDs and connectivity, and applicable actor and zone annotations. `full_expert_polyline` stores the full reference geometry. `expert_trajectory` and `expert_traj` store the 48-point spatial reference. Coordinates are in scene-frame metres. The recovered model uses these waypoints as a spatial path without a physical time grid.

[Dataset summary](review-v1/data/dataset/meta/dataset_summary.json) · [Training split](review-v1/data/splits/train.jsonl) · [Evaluation split](review-v1/data/splits/eval.jsonl)

## How the dataset was constructed

The recovered V4.3 generator documents the following construction pipeline.

1. **Create the road layout.** Scenario-specific routines build parametric lane centerlines, offset lane boundaries, and connectors for maneuvers such as merges, turns, and splits.
2. **Set the route and scene context.** The scenario routine selects the source and target lanes, constructs the connecting reference, and places any actors or trigger and conflict zones required by the scenario.
3. **Assign the construction level.** The generator computes difficulty from scenario-dependent quantities such as curvature, transition length, branch angle, or clearance. It resamples candidates until the computed level matches the requested level. Depending on the scenario, a primary demand factor can set the level directly.
4. **Write the scene and split records.** The generator resamples the reference to 48 points at equal arc-length intervals, retains the full polyline, checks for exact duplicates, and records scene IDs, levels and file hashes in the manifest.

The archived scene files define the dataset in this repository. The V4.3-compatible generator was recovered from source history. Its exact binding to the original generation run remains unresolved. The working-tree generator under `generator/current/` implements Spatial V4.4 despite its filename.

[Generation trace](review-v1/generator/GENERATION_TRACE.md) · [Recovered V4.3 generator](review-v1/generator/candidate_01/scripts/generate_lanediff_synth_v4_3_hard.py) · [Source provenance](review-v1/configs/SOURCE_RECOVERY.json)

## Source code

| Path | Contents |
| --- | --- |
| [`review-v1/data/dataset/`](review-v1/data/dataset/) | Original scene JSONs, embedded reference paths, and dataset metadata. |
| [`review-v1/generator/`](review-v1/generator/) | Recovered V4.3 generation code, later generator source, and construction trace. |
| [`review-v1/lanefilm/`](review-v1/lanefilm/) | Dataset loader, raster schema, conditional U-Net, and diffusion, training, and evaluation source. |
| [`review-v1/configs/`](review-v1/configs/) | Recorded run configuration, dependency versions, and data/source provenance. |
| [`review-v1/tools/`](review-v1/tools/) | Scene visualization, CPU smoke test, and integrity verification. |
| [`review-v1/MANIFEST.csv`](review-v1/MANIFEST.csv) | Payload paths, byte sizes, and SHA-256 hashes. |

`MultiLaneJsonDataset` converts scene JSON to a `(13, 96, 96)` semantic raster and a separate `(48, 2)` reference path. The recovered `ConditionalUnet1D` encodes route, geometry, and obstacle context and uses feature-wise modulation to predict noise for a noisy waypoint sequence. The recorded CPU smoke test uses randomly initialized weights. Exact historical constructor and checkpoint provenance remains unresolved.

[Loader and model reading order](review-v1/lanefilm/READING_TRACE.md) · [Raster channel schema](review-v1/lanefilm/core/datasets/raster_schema.py) · [Verification scope](review-v1/verification/GAPS.md)

## Get started

With Git, Git LFS, and Python installed, clone the repository and materialize the scene files before running the package checks.

```bash
git clone https://github.com/MI-Hussain/LaneDiff-Synth-LaneFiLM-review.git
cd LaneDiff-Synth-LaneFiLM-review
git lfs pull
python -B review-v1/tools/verify_release.py --root review-v1
python -B review-v1/tools/open_scene.py --root review-v1 \
  --scene v43_eval_010430 --out scene_preview
```

Open `scene_preview/scene.html` to inspect the source lane geometry and stored path. To run the optional CPU loader and untrained denoiser check, use the recorded dependencies.

```bash
python -B review-v1/tools/smoke_scene.py --root review-v1 --out cpu_smoke
```

To exercise the recovered V4.3 generator with NumPy installed, generate a separate example split in a fresh directory. This command produces 45 training and 45 evaluation scenes, with one scene per class and level in each split.

```bash
python review-v1/generator/candidate_01/scripts/generate_lanediff_synth_v4_3_hard.py \
  --out-dir generated-v43-example --train-per-scenario 3 --eval-per-scenario 3 \
  --seed 20260719
```

[Package commands and file layout](review-v1/README.md) · [Recorded dependencies](review-v1/configs/DEPENDENCIES.json)

## Start with one scene

A fixed obstacle lies on the route in this V4.3 example. The left panel shows the original lane vectors, the actor box and the stored reference path in orange. The next two panels show how the translator samples the actor footprint and lane centerlines on the same grid. The orange path comes from the dataset.

![Original lane vectors and stored reference beside the sampled actor footprint and centerline proximity for v43_eval_010430](docs/raster-audit/figures/scene-to-raster.png)

[Browse a scene JSON](examples/) · [See all 13 channels and the rasterization methodology](docs/raster-audit/README.md)

## Initial verification results

| Check | Result |
| --- | --- |
| Scene inventory | 10,350 train and 1,080 evaluation scenes, for 11,430 unique IDs |
| CPU loader and denoiser smoke test | `(13, 96, 96)` raster and `(48, 2)` reference. An untrained denoiser returned noise of shape `(1, 48, 2)`. |
| CPU raster replay | Three scenes reproduced their saved raster and reference arrays exactly. |
| 96 × 96 vertex raster audit | Centerline distance error was 0.250 m median and 0.624 m P95 across 45 scenes. Two of 21 eligible fork cross-sections merged. |

[Package verification record](review-v1/verification/RESULTS.json) · [Audit data and interpretation](docs/raster-audit/README.md#reading-the-geometry-results)

## Vector-to-grid audit results

The recovered V4.3 translator writes a float32 tensor of shape `(13, 96, 96)`. The grid spans approximately **144.437 m × 133.779 m** in scene coordinates. The 96 nodes include both endpoints, so the spacing is **1.520 m along x** and **1.408 m along y**. The dataset covers **15 scenario classes**.

### What the centerline channel preserves

Channel 04 stores proximity to the nearest retained centerline **vertex**, using a Gaussian with σ = 0.8 m. In the controlled example below, a 0.10 m binary stripe falls between grid rows. While the binary tests return 0 at both marked nodes, channel 04 returns **0.678879** at each. That value represents proximity. The stripe width and the proximity response are measured separately.

![Two neighboring grid nodes return zero in the binary stripe test and 0.679 in the recovered centerline field](docs/raster-audit/figures/between-grid-rows.png)

At a real fork (`v43_eval_011154`), the continuous segment-based response between adjacent branch samples dips to **0.503**. The bilinearly queried 96 × 96 vertex raster stays at **0.765** or higher along the same cross-section. At the audit threshold of **0.6065**, the two responses join on the raster. This is a local loss of branch separation even though both branches produce a visible response.

![A real fork at two grid resolutions with the sampled centerline response compared against the continuous segment reference](docs/raster-audit/figures/fork-separation.png)

### Archived audit of 45 scenes

| Grid | Channel 04 distance source | Centerline error median / P95 (m) | Boundary P95 (m) | Lane-width P95 (m) | Merged gates |
| --- | --- | ---: | ---: | ---: | ---: |
| 96 × 96 | Vertex | 0.250 / 0.624 | 3.228 | 1.065 | 2 / 21 |
| 96 × 96 | Segment | 0.231 / 0.615 | 3.228 | 1.065 | 2 / 21 |
| 192 × 192 | Vertex | 0.093 / 0.352 | 3.161 | 0.517 | 1 / 21 |
| 192 × 192 | Segment | 0.073 / 0.315 | 3.161 | 0.517 | 1 / 21 |
| 384 × 384 | Vertex | 0.036 / 0.227 | 1.756 | 0.256 | 0 / 21 |
| 384 × 384 | Segment | 0.018 / 0.158 | 1.756 | 0.256 | 0 / 21 |

Each condition used 207,360 centerline-distance queries, 46,080 boundary distances and 2,316 width queries. Centerline error compares a distance decoded from channel 04 with exact distance to the source segments. Boundary and width use channels 03 and 09/10, respectively. At 96 × 96, both encodings had **0 missing branch endpoints out of 42** at the 21 eligible cross-sections. Switching to segment distance at 96 × 96 affects channel 04 only. It reduces centerline P95 by about 8 mm and leaves the merge count at 2 of 21.

These metrics describe raster fidelity. Vehicle clearance, route following and planner accuracy require separate evaluation. [Full audit CSV](docs/raster-audit/fidelity-summary.csv) · [Fork cross-section data](docs/raster-audit/fork-cross-section.csv)

### Reproduce the verified CPU replay

The companion offline archive `LaneFiLM_Translator_Review_20261204.zip` includes five scene JSONs, sample arrays, the recovered translator, figures and the archived 45-scene results. Run these commands from the extracted archive directory with the dependencies in `requirements.txt` installed. Choose a fresh output directory for each run.

```bash
set -e
sha256sum -c SHA256SUMS.txt
for scene in v43_eval_010430 v43_eval_010835 v43_eval_011213; do
  python -B tools/inspect_scene.py "$scene" --out "replay-$scene"
done
```

All three replays reproduced the saved map and reference arrays with a **maximum absolute difference of 0** in the checked CPU environment. The replay writes a `(13, 96, 96)` raster and a separate `(48, 2)` reference path. The reference is the stored path, and the replay uses no model checkpoint.

The offline archive contains the measurement inputs and protocol in `evidence/FIDELITY_SUMMARY.csv`, `evidence/FROZEN_FIDELITY_PROTOCOL.json` and `evidence/branch_gate_profile.csv`. The repository also includes the [raster audit and channel atlas](docs/raster-audit/README.md).
