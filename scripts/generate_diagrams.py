from __future__ import annotations

from pathlib import Path


OUT = Path("/Users/nb/Documents/科研项目/one_scan/liquid_llm/assets/standard_vs_liquid_llm.svg")


W = 1800
H = 980


def rect(x, y, w, h, fill, text_lines, cls="box", text_cls="label", rx=14):
    lines = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" ry="{rx}" class="{cls}" fill="{fill}"/>'
    ]
    if isinstance(text_lines, str):
        text_lines = [text_lines]
    base_y = y + h / 2 - (len(text_lines) - 1) * 13
    for i, line in enumerate(text_lines):
        cls_name = text_cls if i == 0 else "small"
        lines.append(
            f'<text x="{x + w/2}" y="{base_y + i*26}" text-anchor="middle" class="{cls_name}">{line}</text>'
        )
    return "\n".join(lines)


def line(x1, y1, x2, y2, dashed=False):
    cls = "arrow dashed" if dashed else "arrow"
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}"/>'


def poly(points, dashed=False):
    pts = " ".join(f"{x},{y}" for x, y in points)
    cls = "arrow dashed" if dashed else "arrow"
    return f'<polyline points="{pts}" class="{cls}"/>'


def block(x, y, w, h, title, attention_sub, ffn_sub, gated=False):
    lines = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" ry="18" class="outer" fill="#f8fafc"/>',
        f'<text x="{x + w/2}" y="{y + 34}" text-anchor="middle" class="label">{title}</text>',
        rect(x + 28, y + 52, w - 56, 50, "#e5e7eb", "Add &amp; Norm", text_cls="small"),
        rect(x + 28, y + 118, w - 56, 82, "#fde68a", attention_sub, text_cls="small"),
        rect(x + 28, y + 216, w - 56, 50, "#ede9fe" if gated else "#e5e7eb",
             "Gated Add &amp; Norm" if gated else "Add &amp; Norm", text_cls="small"),
        rect(x + 28, y + 282, w - 56, 82, "#fecaca", ffn_sub, text_cls="small"),
    ]
    return "\n".join(lines)


svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <style>
    .title {{ font: 700 34px Arial, sans-serif; fill: #111827; }}
    .subtitle {{ font: 700 24px Arial, sans-serif; fill: #1f2937; }}
    .label {{ font: 600 18px Arial, sans-serif; fill: #111827; }}
    .small {{ font: 500 15px Arial, sans-serif; fill: #1f2937; }}
    .box {{ stroke: #475569; stroke-width: 2.2; fill: white; }}
    .outer {{ stroke: #94a3b8; stroke-width: 2.5; fill: white; }}
    .arrow {{ stroke: #475569; stroke-width: 3; fill: none; marker-end: url(#arrow); }}
    .dashed {{ stroke-dasharray: 10 8; }}
  </style>
  <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/>
  </marker>
</defs>
<rect width="{W}" height="{H}" fill="#f8fafc"/>
<text x="{W/2}" y="54" text-anchor="middle" class="title">Standard Deep Transformer LLM vs One-Layer Dynamic Liquid LLM</text>

<rect x="40" y="90" width="820" height="840" rx="22" ry="22" class="outer" fill="#ffffff"/>
<text x="450" y="128" text-anchor="middle" class="subtitle">Standard Deep Decoder-Only Transformer</text>

{rect(90, 170, 220, 64, "#dbeafe", "Input Tokens")}
{rect(90, 280, 190, 68, "#dbeafe", "Token Embedding", text_cls="small")}
{rect(320, 280, 190, 68, "#dbeafe", "Positional Encoding", text_cls="small")}
{rect(205, 390, 190, 50, "#e5e7eb", "Add", text_cls="small")}

{block(70, 480, 280, 390, "Decoder Block 1", ["Masked Multi-Head", "Attention"], ["Feed-Forward", "Network"], gated=False)}
{rect(390, 585, 120, 140, "#f1f5f9", "...")}
{block(550, 480, 250, 390, "Decoder Block N", ["Masked Multi-Head", "Attention"], ["Feed-Forward", "Network"], gated=False)}
{rect(120, 895, 160, 56, "#dcfce7", "LM Head")}
{rect(470, 895, 280, 56, "#dcfce7", "Next-Token Output")}

{line(200, 234, 200, 280)}
{poly([(200, 348), (200, 370), (250, 370), (250, 390)])}
{poly([(415, 348), (415, 370), (350, 370), (350, 390)])}
{line(300, 440, 300, 480)}
{line(350, 655, 390, 655)}
{line(510, 655, 550, 655)}
{line(690, 870, 690, 895)}
{line(280, 923, 470, 923)}

<rect x="900" y="90" width="860" height="840" rx="22" ry="22" class="outer" fill="#ffffff"/>
<text x="1330" y="128" text-anchor="middle" class="subtitle">Our One-Layer Dynamic Liquid LLM</text>

{rect(950, 170, 220, 64, "#dbeafe", "Input Tokens")}
{rect(950, 280, 190, 68, "#dbeafe", "Token Embedding", text_cls="small")}
{rect(1180, 280, 190, 68, "#dbeafe", "Positional Encoding", text_cls="small")}
{rect(1065, 390, 190, 50, "#e5e7eb", "Add", text_cls="small")}

{block(940, 480, 350, 390, "One Dynamic Liquid Block",
       ["Masked Multi-Head Attention", "Q / K / V / O = Liquid CfC"],
       ["Feed-Forward Network", "Liquid Linear - GELU - Liquid Linear"],
       gated=True)}
{rect(1380, 560, 300, 110, "#ede9fe", ["Temporal Refinement", "Reuse the same block", "for N refinement steps"], text_cls="label")}
{rect(1310, 895, 160, 56, "#dcfce7", "LM Head")}
{rect(1490, 895, 220, 56, "#dcfce7", "Next-Token Output")}

{line(1060, 234, 1060, 280)}
{poly([(1060, 348), (1060, 370), (1110, 370), (1110, 390)])}
{poly([(1275, 348), (1275, 370), (1210, 370), (1210, 390)])}
{line(1160, 440, 1160, 480)}
{line(1470, 923, 1490, 923)}
{poly([(1260, 806), (1330, 806), (1330, 505), (1180, 505)], dashed=True)}
<text x="1325" y="495" text-anchor="middle" class="small">repeat</text>

<text x="{W/2}" y="958" text-anchor="middle" class="small">Left: depth is created by stacking Decoder Block 1 ... Decoder Block N. Right: one block is reused, while attention and FFN projections evolve through temporal refinement.</text>
</svg>'''

OUT.write_text(svg, encoding="utf-8")
print(f"wrote {OUT}")
