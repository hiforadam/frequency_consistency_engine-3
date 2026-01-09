from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import math, random

from .tokenize import tokenize, detokenize
from .graph import load_artifacts, build_entity_index

def softmax(scores: List[float], temperature: float) -> List[float]:
    if not scores:
        return []
    t = max(temperature, 1e-6)
    m = max(scores)
    exps = [math.exp((s - m) / t) for s in scores]
    z = sum(exps)
    if z <= 0:
        return [1.0 / len(scores)] * len(scores)
    return [e / z for e in exps]

def generate(
    artifacts_dir: str,
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.9,
    top_k: int = 80,
    seed: int = 42,
    repeat_window: int = 48,
    repeat_penalty: float = 1.6,
    trigram_penalty: float = 2.8,
) -> str:
    """
    Frequency-only generation:
    - Backoff on the LONGEST suffix entity found.
    - Sample next token from its next-token frequency table.
    - Backoff to shorter entities, then unigrams.

    Repetition controls are also frequency-based (local freq in sliding window).
    """
    config, entities, next_counts = load_artifacts(artifacts_dir)
    rng = random.Random(seed)

    seq_to_eid = build_entity_index(entities)
    max_len = max((e.length for e in entities), default=1)

    unigram_counts: Dict[str, int] = {}
    for e in entities:
        if e.layer == 0 and e.length == 1:
            unigram_counts[e.tokens[0]] = e.freq

    out = tokenize(prompt)
    if not out:
        out = [max(unigram_counts.items(), key=lambda x: x[1])[0]] if unigram_counts else ["the"]

    recent = out[-repeat_window:] if repeat_window and repeat_window > 0 else []
    recent_counts: Dict[str, int] = {}
    for t in recent:
        recent_counts[t] = recent_counts.get(t, 0) + 1
    seen_trigrams = set()
    if len(out) >= 3:
        for i in range(len(out) - 2):
            seen_trigrams.add((out[i], out[i+1], out[i+2]))

    def pick_next(cand_counts: Dict[str, int]) -> str:
        # convert to scored list with repetition penalties
        items = sorted(cand_counts.items(), key=lambda x: x[1], reverse=True)
        if top_k and top_k > 0:
            items = items[:top_k]
        prev2 = out[-2] if len(out) >= 2 else None
        prev1 = out[-1] if len(out) >= 1 else None

        toks = []
        scores = []
        for tok, c in items:
            s = math.log(c + 1)
            rc = recent_counts.get(tok, 0)
            if rc > 0 and repeat_penalty > 0:
                s -= repeat_penalty * math.log(1 + rc)
            if trigram_penalty > 0 and prev2 is not None and prev1 is not None:
                if (prev2, prev1, tok) in seen_trigrams:
                    s -= trigram_penalty
            toks.append(tok)
            scores.append(s)

        probs = softmax(scores, temperature=temperature)
        r = rng.random()
        acc = 0.0
        for tok, p in zip(toks, probs):
            acc += p
            if r <= acc:
                return tok
        return toks[-1]

    for _ in range(max_new_tokens):
        cand_counts = None
        max_ctx = min(max_len, len(out))
        for L in range(max_ctx, 0, -1):
            seq = tuple(out[-L:])
            eid = seq_to_eid.get(seq)
            if eid is None:
                continue
            nc = next_counts.get(str(eid))
            if nc:
                cand_counts = nc
                break

        if not cand_counts:
            cand_counts = unigram_counts

        nxt = pick_next(cand_counts)
        out.append(nxt)

        if repeat_window and repeat_window > 0:
            recent.append(nxt)
            recent_counts[nxt] = recent_counts.get(nxt, 0) + 1
            if len(recent) > repeat_window:
                old = recent.pop(0)
                recent_counts[old] -= 1
                if recent_counts[old] <= 0:
                    del recent_counts[old]

        if len(out) >= 3:
            seen_trigrams.add((out[-3], out[-2], out[-1]))

    return detokenize(out)
