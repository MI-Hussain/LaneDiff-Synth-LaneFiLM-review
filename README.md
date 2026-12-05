# LaneDiff-Synth and LaneFiLM

Private first review release for Peer Review. Public release is planned
after peer review. Here v1 names the review package, not a new dataset generation.

- [Complete package and reading guide](review-v1/README.md)
- [Actual JSON scene example for browser inspection](examples/)
- [Verification results](review-v1/verification/RESULTS.json)
- [Generator and trainer recovery status](review-v1/configs/SOURCE_RECOVERY.json)
- [Documented gaps](review-v1/verification/GAPS.md)

The recovered spatial implementation reads 13 semantic fields on a 96 by 96 map
and predicts a spatial path of 48 waypoints. The exact historical headline
constructor/checkpoint binding remains unresolved. No unsupported checkpoint
is included. New smoke-check outputs use random weights, not a trained planner.

## Vector-to-grid audit results

The recovered V4.3 translator writes a float32 tensor of shape `(13, 96, 96)`. The grid spans approximately **144.437 m × 133.779 m** in scene coordinates. The 96 nodes include both endpoints, so the spacing is **1.520 m along x** and **1.408 m along y**. The dataset covers **15 scenario classes**.

### What the centerline channel preserves

Channel 04 stores proximity to the nearest retained centerline **vertex**, using a Gaussian with σ = 0.8 m. In the controlled example from the December 4 report, a 0.10 m binary stripe falls between grid rows. While the binary tests return 0 at both marked nodes, channel 04 returns **0.678879** at each. That value represents proximity. The stripe width and the proximity response are measured separately.

At a real fork (`v43_eval_011154`), the continuous segment-based response between adjacent branch samples dips to **0.503**. The bilinearly queried 96 × 96 vertex raster stays at **0.765** or higher along the same cross-section. At the audit threshold of **0.6065**, the two responses join on the raster. This is a local loss of branch separation even though both branches produce a visible response.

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

These metrics describe raster fidelity. Vehicle clearance, route following and planner accuracy require separate evaluation.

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

For the inputs, figures and detailed measurements, see `LaneFiLM_Vector_To_Grid_Advisor_Report.pdf` dated December 4, 2026, and `evidence/FIDELITY_SUMMARY.csv`, `evidence/FROZEN_FIDELITY_PROTOCOL.json` and `evidence/branch_gate_profile.csv` in the offline archive.

The complete dataset uses Git LFS. After cloning, run `git lfs pull`, enter
`review-v1`, then follow its README. The browser example is for inspection;
use the complete package for relative assets and executable checks.
