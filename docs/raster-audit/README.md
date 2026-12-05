# LaneFiLM raster audit and initial verification

The private review package contains LaneDiff-Synth V4.3 scene vectors, stored reference paths, and a recovered LaneFiLM spatial implementation. It provides evidence for scene loading, raster fidelity and an untrained denoiser shape check.

## From scene vectors to a spatial path representation

1. Read the source and target lanes, lane boundaries, start and goal, and actor footprints from the scene geometry.
2. Evaluate the 13 fields at the 96 × 96 sample nodes. The endpoint-inclusive frame spans about 144.437 m × 133.779 m, with pitches of 1.520 m along x and 1.408 m along y.
3. Keep the scene raster and stored reference path as separate arrays. The reference has 48 two-dimensional waypoints. In the CPU smoke test, the recovered network consumes a noisy path and map conditioning and returns a noise tensor of shape `(1, 48, 2)`.

[Read the loader and denoiser entry points](../../review-v1/lanefilm/READING_TRACE.md)

## Channel atlas

![All 13 LaneFiLM raster channels for a real lane-ending scene. Each panel uses the same scene coordinates.](figures/channel-atlas.png)

*Scene `v43_eval_010835`. Field codes start at zero. Actor occupancy is empty for this example. The signed direction field is active.*

| Group | Channels | Meaning |
| --- | --- | --- |
| Route | 01, 02, 09, 10, 12 | Start and goal Gaussian fields, target and source lane masks, lane-change direction |
| Road geometry | 03–08 | Road support, centerline proximity, boundary proximity, tangent cosine and sine, compressed signed curvature |
| Actor and zone context | 00, 11 | Actor footprint mask, trigger or conflict zone |

## Initial checks

| Check | Observed result | Evidence |
| --- | --- | --- |
| Review dataset splits | 10,350 training scenes and 1,080 evaluation scenes, totaling 11,430 unique IDs | [Package verification](../../review-v1/verification/RESULTS.json) |
| CPU scene and original-loader check | `v43_train_000000` contains three lanes and a 48-point reference. The loader returned a `(13, 96, 96)` raster and a `(48, 2)` reference. | [Package verification](../../review-v1/verification/RESULTS.json) |
| CPU denoiser shape check | A random-weight forward pass returned `(1, 48, 2)` with zero optimizer steps and no checkpoint loaded. | [Package verification](../../review-v1/verification/RESULTS.json) |
| CPU raster and reference replay | `v43_eval_010430`, `v43_eval_010835` and `v43_eval_011213` reproduced their saved raster and reference arrays exactly in the checked environment. | [Replay commands](../../README.md#reproduce-the-verified-cpu-replay) |

## Reading the geometry results

- **Centerline error** compares the distance decoded from channel 04 with exact distance to the source segments. The recovered Gaussian uses the closest retained vertex and σ = 0.8 m. Each grid/encoding condition used 207,360 centerline-distance queries across 45 scenes.
- **Boundary and lane-width errors** use channel 03 and channels 09/10, respectively. Each condition used 46,080 boundary-distance queries and 2,316 width queries. Changing the distance source for channel 04 leaves those other fields fixed at a given resolution.
- **Branch separation** is measured at local cross-sections. At a threshold of 0.6065, there were 21 eligible cross-sections with 42 branch endpoints, 0 missing endpoints at 96 × 96, and 2 merged cross-sections for each 96 × 96 variant. The 192 × 192 and 384 × 384 results use the same physical extent.
- **Observed fork** uses scene `v43_eval_011154` and a local cross-section 10 m along the sibling branches. The continuous segment reference dips to 0.503 between branch centers. The queried 96 × 96 vertex raster reaches a minimum of 0.765, connecting the responses above the threshold. The CSV extends beyond the marked branch centers to show the complete local profile.

[Full archived fidelity data](fidelity-summary.csv) · [Fork cross-section samples](fork-cross-section.csv) · [Resolution comparison in the main README](../../README.md#archived-audit-of-45-scenes)

The raster audit measures representation fidelity. The shape check confirms executable dimensions. Trained planner performance, collision clearance, route compliance and physical feasibility require a verified checkpoint and separate evaluation. See [documented gaps](../../review-v1/verification/GAPS.md).
