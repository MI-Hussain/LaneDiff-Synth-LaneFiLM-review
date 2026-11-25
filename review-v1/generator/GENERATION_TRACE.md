# Scene and reference generation

The original scene JSON contains `generation_method`, scenario class, requested
construction level, lane source/target IDs, centerline/boundary polylines,
`full_expert_polyline` and the designated compatibility reference keys.
The unchanged dataset summary records seeds and horizon. Inspect the actual
settings in `../data/dataset/meta/dataset_summary.json` and the preserved run.

`../configs/SOURCE_RECOVERY.json` records whether current sources, local audit
copies or bounded Git history yielded V4.3-compatible generator/trainer text.
`candidate_XX/` sources are recovered candidates, not certified exact producers.
`current/` preserves current generator text, which may instead be V4.4. Inspect
lane construction, reference resampling and finalization/rejection functions.
No source is executed by this package builder; scene geometry is not regenerated.
If the original producer cannot be located, that missing link is documented,
and no bit-for-bit regeneration command is invented.
