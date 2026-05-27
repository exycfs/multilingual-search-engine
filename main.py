#!/usr/bin/env python3
"""Multilingual Search Engine - Cross-lingual semantic search."""
import argparse
from search_engine import SearchEngine

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--query", required=True)
    p.add_argument("--lang", default="en")
    p.add_argument("--top-k", type=int, default=10)
    args = p.parse_args()
    engine = SearchEngine()
    results = engine.search(args.query, lang=args.lang, top_k=args.top_k)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['score']:.3f}] {r['title']}")
        print(f"   {r['snippet'][:100]}...")

if __name__ == "__main__":
    main()
