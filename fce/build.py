from __future__ import annotations
from typing import Dict, List, Tuple, Iterable, Any, Optional
import json
from collections import Counter, defaultdict

from .tokenize import tokenize
from .graph import Entity, save_artifacts

def read_jsonl_texts(path: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                yield obj["text"]

class TrieNode:
    __slots__ = ("children", "eid")
    def __init__(self):
        self.children = {}
        self.eid = None

def build_trie(entities: List[Entity], max_len: int) -> TrieNode:
    root = TrieNode()
    for e in entities:
        if e.length > max_len:
            continue
        node = root
        for t in e.tokens:
            node = node.children.setdefault(t, TrieNode())
        node.eid = e.eid
    return root

def symbolize_with_fallback(tokens: List[str], trie: TrieNode, max_len: int, tok_eid: Dict[Tuple[str, ...], int]) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    i = 0
    n = len(tokens)
    while i < n:
        node = trie
        best_eid = None
        best_j = i
        j = i
        while j < n and (j - i) < max_len:
            t = tokens[j]
            if t not in node.children:
                break
            node = node.children[t]
            j += 1
            if node.eid is not None:
                best_eid = node.eid
                best_j = j
        if best_eid is None:
            # fallback to unigram entity (must exist if token passes min_freq; else treat as literal single token id if present)
            best_eid = tok_eid.get((tokens[i],))
            if best_eid is None:
                # token below min_freq: keep it as a raw unigram surrogate by skipping symbolization (rare tokens)
                # We map it to a synthetic negative id local to this doc; it won't form new entities but preserves segmentation.
                best_eid = -1
            best_j = i + 1
        out.append((best_eid, i, best_j))
        i = best_j
    return out

def build_graph_frequency_loop(
    corpus_path: str,
    out_dir: str,
    min_freq: int = 3,
    max_layers: int = 6,
    max_entity_len: int = 32,
    max_new_entities_per_layer: int = 20000,
    max_docs: Optional[int] = None,
) -> Dict[str, Any]:
    # Load corpus tokenized
    corpus_tokens: List[List[str]] = []
    docs = 0
    total_tokens = 0
    for text in read_jsonl_texts(corpus_path):
        docs += 1
        if max_docs is not None and docs > max_docs:
            break
        toks = tokenize(text)
        if toks:
            corpus_tokens.append(toks)
            total_tokens += len(toks)
    if not corpus_tokens:
        raise ValueError("Corpus produced no tokens. Check input format and tokenizer.")

    # Layer 0: unigram entities by frequency only
    unigram = Counter()
    for doc in corpus_tokens:
        unigram.update(doc)

    items = sorted(unigram.items(), key=lambda x: (-x[1], x[0]))
    entities: List[Entity] = []
    seq_to_eid: Dict[Tuple[str, ...], int] = {}
    next_counts: Dict[str, Dict[str, int]] = {}

    eid = 0
    for tok, f in items:
        if f < min_freq:
            continue
        entities.append(Entity(eid=eid, layer=0, freq=int(f), tokens=[tok], length=1))
        seq_to_eid[(tok,)] = eid
        next_counts[str(eid)] = {}
        eid += 1

    # next-token counts for unigrams
    for doc in corpus_tokens:
        for i in range(len(doc) - 1):
            a, b = doc[i], doc[i+1]
            ea = seq_to_eid.get((a,))
            if ea is None:
                continue
            d = next_counts[str(ea)]
            d[b] = d.get(b, 0) + 1

    # Loop: symbolize -> adjacent symbol concatenation -> count frequency -> keep frequent -> repeat
    for layer in range(1, max_layers + 1):
        trie = build_trie(entities, max_len=max_entity_len)

        cand_freq = Counter()                 # seq(tuple tokens) -> freq
        cand_next = defaultdict(Counter)      # seq -> next_token -> count

        for doc in corpus_tokens:
            sym = symbolize_with_fallback(doc, trie, max_len=max_entity_len, tok_eid=seq_to_eid)
            # Build new entities only from valid ids (>=0), to avoid rare-token synthetic ids
            for i in range(len(sym) - 1):
                eid_a, start_a, end_a = sym[i]
                eid_b, start_b, end_b = sym[i+1]
                if eid_a < 0 or eid_b < 0:
                    continue
                start = start_a
                end = end_b
                seq = tuple(doc[start:end])
                if len(seq) < 2 or len(seq) > max_entity_len:
                    continue
                if seq in seq_to_eid:
                    continue
                cand_freq[seq] += 1
                if end < len(doc):
                    cand_next[seq][doc[end]] += 1

        candidates = [(seq, f) for seq, f in cand_freq.items() if f >= min_freq]
        candidates.sort(key=lambda x: x[1], reverse=True)
        if max_new_entities_per_layer and max_new_entities_per_layer > 0:
            candidates = candidates[:max_new_entities_per_layer]

        if not candidates:
            break

        added = 0
        for seq, f in candidates:
            if seq in seq_to_eid:
                continue
            entities.append(Entity(eid=eid, layer=layer, freq=int(f), tokens=list(seq), length=len(seq)))
            seq_to_eid[seq] = eid
            next_counts[str(eid)] = dict(cand_next.get(seq, {}))
            eid += 1
            added += 1

        if added == 0:
            break

    config = {
        "created_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "corpus_path": corpus_path,
        "min_freq": min_freq,
        "max_layers": max_layers,
        "max_entity_len": max_entity_len,
        "max_new_entities_per_layer": max_new_entities_per_layer,
        "max_docs": max_docs,
        "docs_used": len(corpus_tokens),
        "total_tokens": total_tokens,
        "num_entities": len(entities),
    }
    save_artifacts(out_dir, config=config, entities=entities, next_counts=next_counts)
    return config
