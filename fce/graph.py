from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple, Optional
import os, json, gzip

@dataclass
class Entity:
    """
    Frequency-derived entity.
    Only score/selection signal is frequency.
    """
    eid: int
    layer: int
    freq: int
    tokens: List[str]
    length: int

def _save_json_gz(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)

def _load_json_gz(path: str) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

def save_artifacts(out_dir: str, config: Dict[str, Any], entities: List[Entity], next_counts: Dict[str, Dict[str, int]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)

    _save_json_gz(os.path.join(out_dir, "entities.json.gz"), [asdict(e) for e in entities])
    _save_json_gz(os.path.join(out_dir, "next_counts.json.gz"), next_counts)

def load_artifacts(artifacts_dir: str) -> tuple[Dict[str, Any], List[Entity], Dict[str, Dict[str, int]]]:
    with open(os.path.join(artifacts_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    raw_entities = _load_json_gz(os.path.join(artifacts_dir, "entities.json.gz"))
    entities = [Entity(**r) for r in raw_entities]
    next_counts = _load_json_gz(os.path.join(artifacts_dir, "next_counts.json.gz"))
    return config, entities, next_counts

def build_entity_index(entities: List[Entity]) -> Dict[Tuple[str, ...], int]:
    idx: Dict[Tuple[str, ...], int] = {}
    for e in entities:
        idx[tuple(e.tokens)] = e.eid
    return idx
