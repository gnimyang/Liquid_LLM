# State-Evolving Liquid LM

This subproject implements the idea from `A One-Layer Dynamic Neuron Network for Replacing Depth with Temporal Evolution` in an LLM-style codebase.

Instead of relying on many static Transformer layers, the model keeps the causal attention backbone but replaces static `Q/K/V/FFN` projections with state-evolving liquid operators. Each operator maintains an internal dynamical state and is repeatedly updated during refinement steps, so part of the effective depth is transferred from spatial stacking to temporal evolution.

This implementation now follows the practical liquid-network direction from the reference `drone_causality` codebase: it uses a CfC-style closed-form state update rather than an explicit integral solver. In other words, it borrows the liquid neuron idea, but avoids the computationally expensive continuous-time numerical integration described in the Word draft.

## Project layout

```text
liquid_llm/
├── README.md
├── requirements.txt
├── configs
│   └── tiny_liquid_lm.json
├── scripts
│   ├── build_vocab.py
│   ├── train.py
│   └── generate.py
└── src
    └── liquid_lm
        ├── __init__.py
        ├── config.py
        ├── data.py
        ├── model.py
        └── tokenizer.py
```

## Core idea

For a standard Transformer block:

- `Q = X W_q`
- `K = X W_k`
- `V = X W_v`
- `FFN(X) = W_2 sigma(W_1 X)`

all matrices are static after training.

In this implementation, each projection becomes a liquid operator:

- it has a learnable base projection,
- an internal state `s_t`,
- an input-conditioned closed-form update,
- and a state-dependent output modulation that changes the operator response at every refinement step.

Concretely, the state update is closer to the reference paper's CfC implementation:

- concatenate current input summary and current state,
- pass them through a small backbone,
- produce two candidate responses and one interpolation gate,
- update the operator state by closed-form interpolation,
- use the updated state to modulate the projection output.

The model therefore performs:

1. token relation modeling with causal self-attention,
2. operator evolution with liquid projections,
3. repeated refinement inside each block.

This means the project keeps the "liquid" behavior, but not the expensive integral-style implementation.

## Standard Transformer vs One-Layer Liquid LLM

![Standard Transformer vs Liquid LLM](/Users/nb/Documents/科研项目/one_scan/liquid_llm/assets/standard_vs_liquid_llm.svg)

The point of the comparison is:

- standard Transformer depth comes from stacking many decoder blocks
- our model keeps a single decoder block and reuses it through temporal refinement

## Standard Decoder Block vs Dynamic Liquid Block

```mermaid
flowchart TB
    classDef embed fill:#dbeafe,stroke:#2563eb,color:#111827;
    classDef attn fill:#fde68a,stroke:#d97706,color:#111827;
    classDef norm fill:#e5e7eb,stroke:#6b7280,color:#111827;
    classDef ffn fill:#fecaca,stroke:#dc2626,color:#111827;
    classDef out fill:#dcfce7,stroke:#16a34a,color:#111827;
    classDef loop fill:#ede9fe,stroke:#7c3aed,color:#111827;

    subgraph B1["Standard Transformer Decoder Block"]
        A1["Input"]:::embed --> N11["Add & Norm"]:::norm
        N11 --> AT1["Masked Multi-Head Attention\nQ/K/V/O = static linear"]:::attn
        AT1 --> N12["Add & Norm"]:::norm
        N12 --> FF1["FFN\nLinear -> GELU -> Linear"]:::ffn
        FF1 --> O1["Output"]:::out
    end

    subgraph B2["Our Dynamic Liquid Block"]
        A2["Input"]:::embed --> N21["Add & Norm"]:::norm
        N21 --> AT2["Masked Multi-Head Attention\nQ/K/V/O = liquid CfC projections"]:::attn
        AT2 --> N22["Gated Add & Norm"]:::loop
        N22 --> FF2["FFN\nLiquid Linear -> GELU -> Liquid Linear"]:::ffn
        FF2 --> N23["Gated Add & Norm"]:::loop
        N23 --> R2{"Refinement < N ?"}:::loop
        R2 -- "Yes" --> N21
        R2 -- "No" --> O2["Output"]:::out
    end
```

This preserves the familiar Transformer block format:

- attention sublayer
- FFN sublayer
- normalization and residual pathway

while making both attention projections and FFN projections state-evolving.

## Attention and FFN Replacement

```mermaid
flowchart LR
    classDef attn fill:#fde68a,stroke:#d97706,color:#111827;
    classDef ffn fill:#fecaca,stroke:#dc2626,color:#111827;
    classDef loop fill:#ede9fe,stroke:#7c3aed,color:#111827;
    classDef out fill:#dcfce7,stroke:#16a34a,color:#111827;

    subgraph A["Attention Submodule"]
        X1["Token States X"] --> Q["Liquid Q"]:::attn
        X1 --> K["Liquid K"]:::attn
        X1 --> V["Liquid V"]:::attn
        Q --> SDPA["Scaled Dot-Product Attention"]:::attn
        K --> SDPA
        V --> SDPA
        SDPA --> O["Liquid O"]:::attn
        O --> Y1["Attention Output"]:::out
    end

    subgraph F["FFN Submodule"]
        X2["Token States X"] --> U["Liquid Linear 1"]:::ffn
        U --> G["GELU"]:::ffn
        G --> D["Dropout"]:::ffn
        D --> W["Liquid Linear 2"]:::ffn
        W --> Y2["FFN Output"]:::out
    end
```

Inside the dynamic block:

- `Wq, Wk, Wv, Wo` become liquid CfC-style projections
- both FFN linear mappings become liquid CfC-style projections

## Large-Model Parameter Scale Contrast

![Parameter Scale Contrast](/Users/nb/Documents/科研项目/one_scan/liquid_llm/assets/parameter_scale_comparison.svg)

This is the intended large-model story:

- a liquid block is individually heavier than a single standard Transformer block
- but real frontier LLMs become enormous because they stack many large blocks or use very large MoE capacity
- the one-layer dynamic design is meant to target that deep-model regime

## Install

```bash
cd /Users/nb/Documents/科研项目/one_scan/liquid_llm
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data preparation

Prepare a plain text corpus, for example:

```text
data/corpus.txt
```

Then build a vocabulary:

```bash
PYTHONPATH=src python scripts/build_vocab.py \
  --input data/corpus.txt \
  --output data/vocab.json \
  --tokenizer word \
  --min_freq 1
```

Supported tokenization modes:

- `char`: character-level
- `word`: regex wordpiece-like splitting with punctuation retained

## Train

```bash
PYTHONPATH=src python scripts/train.py \
  --config configs/tiny_liquid_lm.json \
  --train_text data/corpus.txt \
  --vocab data/vocab.json \
  --output_dir runs/tiny_liquid_lm
```

Training outputs:

- `runs/tiny_liquid_lm/checkpoints/best.pt`
- `runs/tiny_liquid_lm/checkpoints/last.pt`
- `runs/tiny_liquid_lm/train_config.json`
- `runs/tiny_liquid_lm/metrics.jsonl`

## Generate

```bash
PYTHONPATH=src python scripts/generate.py \
  --checkpoint runs/tiny_liquid_lm/checkpoints/best.pt \
  --vocab data/vocab.json \
  --prompt "The dynamic neuron network" \
  --max_new_tokens 80 \
  --temperature 0.9 \
  --top_k 30
```

## Default config

The provided config is intentionally small so the full pipeline can run on a single GPU or CPU for smoke testing. You can scale up:

- `d_model`
- `num_heads`
- `num_blocks`
- `refinement_steps`
- `ffn_hidden`

## Recommended GitHub upload contents

- source code in `src/liquid_lm`
- runnable scripts in `scripts`
- config in `configs`
- this README
- optionally one tiny demo corpus and one example `vocab.json`

## Notes

- This is a research starter implementation, not a production-scale pretraining stack.
- The code is written in PyTorch to make later integration with existing LLM training workflows easier.
- The liquid state is maintained inside projection operators, aligning with the paper's hypothesis that semantic computation can emerge from operator evolution rather than only from deep static stacking.
- The liquid update is intentionally implemented with a CfC-style closed-form rule inspired by the reference paper code, so it is much more practical than an explicit ODE/integral solver for LLM experiments.
