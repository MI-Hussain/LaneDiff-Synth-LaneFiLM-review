"""Typed access to the compositional scenario taxonomy overlay."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import hashlib, json
import yaml

DEFAULT_TAXONOMY = Path(__file__).resolve().parents[2] / "configs/scenario_taxonomy_v1.yaml"

class UnknownScenarioError(KeyError): pass

@dataclass(frozen=True)
class ScenarioTaxonomyEntry:
    legacy_scenario_name: str; code: str; formal_name: str; topology: str
    task: str; actor: str; context: str; description: str
    generator_source: str; status: str

def load_taxonomy(path: str | Path = DEFAULT_TAXONOMY) -> dict[str, ScenarioTaxonomyEntry]:
    raw=yaml.safe_load(Path(path).read_text())
    return {name: ScenarioTaxonomyEntry(legacy_scenario_name=name, **entry) for name,entry in raw["legacy_scenarios"].items()}

def lookup_legacy_scenario(name: str, taxonomy: Mapping[str, ScenarioTaxonomyEntry] | None=None, *, allow_unknown: bool=False) -> ScenarioTaxonomyEntry | None:
    value=(taxonomy or load_taxonomy()).get(name)
    if value is None and not allow_unknown: raise UnknownScenarioError(f"legacy scenario {name!r} is absent from scenario_taxonomy_v1")
    return value

def build_functional_scenario_id(entry: ScenarioTaxonomyEntry) -> str: return f"F-{entry.code}"
def build_logical_scenario_id(entry: ScenarioTaxonomyEntry, difficulty: str) -> str: return f"L-{entry.code}-{difficulty.upper()}"
def build_concrete_scenario_id(dataset: str, split: str, local_index: int, sample_sha256: str) -> str:
    token=f"{dataset}|{split}|{local_index}|{sample_sha256}".encode()
    return "C-"+hashlib.sha256(token).hexdigest()[:24]
