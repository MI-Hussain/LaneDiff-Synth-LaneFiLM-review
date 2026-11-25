# LaneDiff-Synth and LaneFiLM

Private first review release for Professor Yong-Gu Lee. Public release is planned
after review. Here v1 names the review package, not a new dataset generation.

- [Complete package and reading guide](review-v1/README.md)
- [Actual JSON scene example for browser inspection](examples/)
- [Verification results](review-v1/verification/RESULTS.json)
- [Generator and trainer recovery status](review-v1/configs/SOURCE_RECOVERY.json)
- [Documented gaps](review-v1/verification/GAPS.md)

The recovered spatial implementation reads 13 semantic fields on a 96 by 96 map
and predicts a spatial path of 48 waypoints. The exact historical headline
constructor/checkpoint binding remains unresolved. No unsupported checkpoint
is included. New smoke-check outputs use random weights, not a trained planner.

The complete dataset uses Git LFS. After cloning, run `git lfs pull`, enter
`review-v1`, then follow its README. The browser example is for inspection;
use the complete package for relative assets and executable checks.
