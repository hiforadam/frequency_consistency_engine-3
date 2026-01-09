from __future__ import annotations
from typing import Dict, List
from .graph import load_artifacts

def summarize(artifacts_dir: str, top: int = 40) -> str:
    config, entities, next_counts = load_artifacts(artifacts_dir)

    by_layer: Dict[int, List] = {}
    for e in entities:
        by_layer.setdefault(e.layer, []).append(e)
    for k in by_layer:
        by_layer[k].sort(key=lambda x: x.freq, reverse=True)

    lines = []
    lines.append("CONFIG:")
    for k in sorted(config.keys()):
        lines.append(f"  {k}: {config[k]}")
    lines.append("")
    for layer in sorted(by_layer.keys()):
        lines.append(f"TOP ENTITIES - LAYER {layer}:")
        for e in by_layer[layer][:top]:
            seq = " ".join(e.tokens)
            lines.append(f"  eid={e.eid:<7} freq={e.freq:<7} len={e.length:<3}  {seq[:140]}")
        lines.append("")
    return "\n".join(lines)
