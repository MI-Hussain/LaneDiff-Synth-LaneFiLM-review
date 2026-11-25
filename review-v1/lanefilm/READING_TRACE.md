# Source reading order

1. `../configs/original_run_manifest.json`: recorded dataset, variant, split
   index lists and relative-start convention. Compare current metadata identity.
2. `core/datasets/multilane_json_dataset.py::MultiLaneJsonDataset`: constructor,
   `_expert`, `_lanes`, `_start_goal`, `_compute_bounds`, `_compute_model_bounds`.
3. `_lane_fields`, `_condition_map`, `_build_item`, `normalize_xy`,
   `world_to_model_xy`, `model_to_world_xy`: source JSON to 13-field map and path.
4. `core/networks/embedUnet.py::ConditionalUnet1D`: route/geometry/obstacle encoders,
   joint per-residual-block FiLM; 3 down and 2 up stages in the reviewed candidate.
5. `core/networks/CNN.py`, `helpers.py`, `core/trainer/` and `core/diffusion/`:
   encoders, residual operations, losses and reverse scheduler.
6. `train/` and `analysis/evaluate_v43_pilot_k1.py`: training and inference/evaluation
   sources. Their presence is not proof of historical binding or an executable
   matching training contract. `../configs/SOURCE_RECOVERY.json` flags versions.

The convenience scripts in `../tools/` are new packaging aids. They are not the
original training implementation and do not alter it. The CPU smoke test uses
the copied loader/model, no checkpoint, no cache and one real extracted scene.
