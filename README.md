# Frequency Consistency Engine (FCE) — Single-Metric Loop

This version matches the requirement precisely:

- **Only one seed metric exists:** `freq(token)`
- A **single loop** generates new entities from the corpus, then computes **frequency again** for those entities.
- No hand-written secondary metrics (no PMI, no entropy, no stability heuristics, no custom feature types).

## Corpus format
JSONL:
```json
{"text": "some text"}
```

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Build
```bash
python main.py build --corpus /path/to/corpus.jsonl --out artifacts \
  --min_freq 3 --max_layers 6 --max_entity_len 32 --max_new_entities_per_layer 20000
```

### What the loop does
- Layer 0: unigram entities (tokens), counted by frequency.
- Layer k>=1:
  1) Greedy symbolization using all known entities (structure only).
  2) Create new entities from **adjacent symbols** (concatenate their underlying token sequences).
  3) Count entity frequency.
  4) Keep entities that meet `min_freq`, sorted by frequency; repeat.

## Generate (token-by-token)
```bash
python main.py generate --artifacts artifacts --prompt "Large language models" \
  --max_new_tokens 120 --temperature 0.9 --top_k 80 --seed 42 \
  --repeat_window 48 --repeat_penalty 1.6 --trigram_penalty 2.8
```

Generation uses only frequency backoff:
- pick the longest suffix entity available, sample from its next-token frequency table
- back off to shorter entities, then unigrams

Repetition controls are also frequency-based (local frequency in a sliding window).

## Analyze
```bash
python main.py analyze --artifacts artifacts --top 40
```

## Artifacts
- config.json
- entities.json.gz
- next_counts.json.gz
