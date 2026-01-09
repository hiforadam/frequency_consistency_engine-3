#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, sys, json
from fce.build import build_graph_frequency_loop
from fce.generate import generate
from fce.analyze import summarize

def main():
    p = argparse.ArgumentParser(description="FCE: single-metric frequency loop (freq(token) -> freq(entities) -> ...)")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build artifacts using ONLY frequency in a self-generating loop")
    b.add_argument("--corpus", required=True, help="Path to JSONL corpus with {'text': ...}")
    b.add_argument("--out", default="artifacts", help="Output artifacts directory")
    b.add_argument("--min_freq", type=int, default=3, help="Min frequency threshold (the ONLY metric)")
    b.add_argument("--max_layers", type=int, default=6, help="Max derived layers")
    b.add_argument("--max_entity_len", type=int, default=32, help="Max entity length in base tokens")
    b.add_argument("--max_new_entities_per_layer", type=int, default=20000, help="Cap new entities per layer (frequency-sorted)")
    b.add_argument("--max_docs", type=int, default=None, help="Optional cap on documents (debug)")

    g = sub.add_parser("generate", help="Generate token-by-token using ONLY frequency backoff")
    g.add_argument("--artifacts", required=True, help="Artifacts directory")
    g.add_argument("--prompt", required=True, help="Prompt text")
    g.add_argument("--max_new_tokens", type=int, default=120)
    g.add_argument("--temperature", type=float, default=0.9)
    g.add_argument("--top_k", type=int, default=80)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--repeat_window", type=int, default=48)
    g.add_argument("--repeat_penalty", type=float, default=1.6)
    g.add_argument("--trigram_penalty", type=float, default=2.8)

    a = sub.add_parser("analyze", help="Print summary of artifacts")
    a.add_argument("--artifacts", required=True, help="Artifacts directory")
    a.add_argument("--top", type=int, default=40)

    args = p.parse_args()

    if args.cmd == "build":
        if not os.path.exists(args.corpus):
            print(f"ERROR: corpus not found: {args.corpus}", file=sys.stderr)
            sys.exit(1)
        cfg = build_graph_frequency_loop(
            corpus_path=args.corpus,
            out_dir=args.out,
            min_freq=args.min_freq,
            max_layers=args.max_layers,
            max_entity_len=args.max_entity_len,
            max_new_entities_per_layer=args.max_new_entities_per_layer,
            max_docs=args.max_docs,
        )
        print("OK. Built artifacts:")
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
        return

    if args.cmd == "generate":
        text = generate(
            artifacts_dir=args.artifacts,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            repeat_window=args.repeat_window,
            repeat_penalty=args.repeat_penalty,
            trigram_penalty=args.trigram_penalty,
        )
        print(text)
        return

    if args.cmd == "analyze":
        print(summarize(args.artifacts, top=args.top))
        return

if __name__ == "__main__":
    main()
