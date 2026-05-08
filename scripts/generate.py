from __future__ import annotations

import argparse
import json

import torch

from liquid_lm.model import LiquidLanguageModel
from liquid_lm.tokenizer import SimpleTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained liquid language model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    tokenizer = SimpleTokenizer.from_file(args.vocab)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = checkpoint["config"]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = LiquidLanguageModel(
        vocab_size=checkpoint["vocab_size"],
        block_size=cfg["block_size"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        num_blocks=cfg["num_blocks"],
        refinement_steps=cfg["refinement_steps"],
        ffn_hidden=cfg["ffn_hidden"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt, add_bos=True, add_eos=False)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    text = tokenizer.decode(out[0].tolist())
    print(text)


if __name__ == "__main__":
    main()
