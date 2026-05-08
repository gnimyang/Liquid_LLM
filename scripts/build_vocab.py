from __future__ import annotations

import argparse
from pathlib import Path

from liquid_lm.tokenizer import SimpleTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a vocabulary file for the liquid language model.")
    parser.add_argument("--input", required=True, help="Path to a plain text corpus.")
    parser.add_argument("--output", required=True, help="Where to save vocab.json")
    parser.add_argument("--tokenizer", choices=["char", "word"], default="word")
    parser.add_argument("--min_freq", type=int, default=1)
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    tokenizer = SimpleTokenizer.build_from_text(text, mode=args.tokenizer, min_freq=args.min_freq)
    tokenizer.save(args.output)
    print(f"Saved vocabulary to {args.output}")
    print(f"Tokenizer mode: {args.tokenizer}")
    print(f"Vocab size: {tokenizer.vocab_size}")


if __name__ == "__main__":
    main()
