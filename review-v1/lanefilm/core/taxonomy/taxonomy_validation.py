from __future__ import annotations
from typing import Any, Mapping
from .scenario_taxonomy import ScenarioTaxonomyEntry

def validate_taxonomy_entry(entry: ScenarioTaxonomyEntry) -> None:
    if entry.status not in {"confirmed","requires_review"}: raise ValueError(f"invalid status: {entry.status}")
    for field in ("code","formal_name","topology","task","actor","context","description","generator_source"):
        if not getattr(entry,field): raise ValueError(f"empty taxonomy field: {field}")

def validate_manifest_record(record: Mapping[str, Any]) -> None:
    required={"sample_path","sample_sha256","legacy_scenario_name","taxonomy_version","scenario_code","road_topology","ego_task","interaction_actor","traffic_context","difficulty","functional_scenario_id","logical_scenario_id","concrete_scenario_id","split","local_index"}
    missing=required-set(record)
    if missing: raise ValueError(f"taxonomy manifest record missing {sorted(missing)}")
    if record["split"] not in {"train","eval"}: raise ValueError("split must be train or eval")
