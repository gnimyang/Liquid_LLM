from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUT = Path("/Users/nb/Documents/科研项目/one_scan/liquid_llm/assets/liquid_llm_diagrams.pptx")


COLORS = {
    "bg": RGBColor(248, 250, 252),
    "panel": RGBColor(255, 255, 255),
    "panel_line": RGBColor(148, 163, 184),
    "text": RGBColor(17, 24, 39),
    "blue": RGBColor(219, 234, 254),
    "gray": RGBColor(229, 231, 235),
    "yellow": RGBColor(253, 230, 138),
    "red": RGBColor(254, 202, 202),
    "green": RGBColor(220, 252, 231),
    "purple": RGBColor(237, 233, 254),
    "line": RGBColor(71, 85, 105),
}


def add_textbox(slide, left, top, width, height, text, font_size=18, bold=False, color=None, align=PP_ALIGN.CENTER):
    shape = slide.shapes.add_textbox(left, top, width, height)
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    font = run.font
    font.size = Pt(font_size)
    font.bold = bold
    font.color.rgb = color or COLORS["text"]
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return shape


def add_box(slide, left, top, width, height, text_lines, fill, line=COLORS["line"], font_size=16, bold=True, radius=True):
    kind = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(1.8)
    tf = shape.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    if isinstance(text_lines, str):
        text_lines = [text_lines]
    for i, line_text in enumerate(text_lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = line_text
        font = run.font
        font.size = Pt(font_size if i == 0 else max(font_size - 2, 11))
        font.bold = bold if i == 0 else False
        font.color.rgb = COLORS["text"]
    return shape


def add_panel(slide, left, top, width, height, title):
    panel = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, left, top, width, height)
    panel.fill.solid()
    panel.fill.fore_color.rgb = COLORS["panel"]
    panel.line.color.rgb = COLORS["panel_line"]
    panel.line.width = Pt(2)
    add_textbox(slide, left, top + Inches(0.05), width, Inches(0.35), title, font_size=22, bold=True)
    return panel


def add_arrow(slide, x1, y1, x2, y2):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    line.line.color.rgb = COLORS["line"]
    line.line.width = Pt(2.25)
    line.line.end_arrowhead = True
    return line


def add_elbow(slide, x1, y1, x2, y2):
    line = slide.shapes.add_connector(MSO_CONNECTOR.ELBOW, x1, y1, x2, y2)
    line.line.color.rgb = COLORS["line"]
    line.line.width = Pt(2.25)
    line.line.end_arrowhead = True
    return line


def build_slide_1(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = COLORS["bg"]
    add_textbox(slide, Inches(0.2), Inches(0.15), Inches(12.9), Inches(0.45),
                "Standard Deep Transformer LLM vs One-Layer Dynamic Liquid LLM", font_size=26, bold=True)

    add_panel(slide, Inches(0.2), Inches(0.8), Inches(6.2), Inches(6.4), "Standard Deep Decoder-Only Transformer")
    add_panel(slide, Inches(6.7), Inches(0.8), Inches(6.4), Inches(6.4), "Our One-Layer Dynamic Liquid LLM")

    # Left side
    add_box(slide, Inches(0.55), Inches(1.3), Inches(1.6), Inches(0.55), "Input Tokens", COLORS["blue"])
    add_box(slide, Inches(0.55), Inches(2.0), Inches(1.35), Inches(0.55), "Token Embedding", COLORS["blue"], font_size=14)
    add_box(slide, Inches(2.05), Inches(2.0), Inches(1.35), Inches(0.55), "Positional Encoding", COLORS["blue"], font_size=14)
    add_box(slide, Inches(1.35), Inches(2.75), Inches(1.2), Inches(0.42), "Add", COLORS["gray"], font_size=14)

    add_box(slide, Inches(0.42), Inches(3.35), Inches(1.95), Inches(2.6), "Decoder Block 1", RGBColor(248, 250, 252), font_size=16)
    add_box(slide, Inches(0.67), Inches(3.8), Inches(1.45), Inches(0.38), "Add & Norm", COLORS["gray"], font_size=13)
    add_box(slide, Inches(0.67), Inches(4.28), Inches(1.45), Inches(0.56), ["Masked Multi-Head", "Attention"], COLORS["yellow"], font_size=13)
    add_box(slide, Inches(0.67), Inches(4.94), Inches(1.45), Inches(0.38), "Add & Norm", COLORS["gray"], font_size=13)
    add_box(slide, Inches(0.67), Inches(5.42), Inches(1.45), Inches(0.56), ["Feed-Forward", "Network"], COLORS["red"], font_size=13)

    add_box(slide, Inches(2.65), Inches(4.1), Inches(0.85), Inches(1.2), "...", RGBColor(241, 245, 249), font_size=20)

    add_box(slide, Inches(3.75), Inches(3.35), Inches(1.95), Inches(2.6), "Decoder Block N", RGBColor(248, 250, 252), font_size=16)
    add_box(slide, Inches(4.0), Inches(3.8), Inches(1.45), Inches(0.38), "Add & Norm", COLORS["gray"], font_size=13)
    add_box(slide, Inches(4.0), Inches(4.28), Inches(1.45), Inches(0.56), ["Masked Multi-Head", "Attention"], COLORS["yellow"], font_size=13)
    add_box(slide, Inches(4.0), Inches(4.94), Inches(1.45), Inches(0.38), "Add & Norm", COLORS["gray"], font_size=13)
    add_box(slide, Inches(4.0), Inches(5.42), Inches(1.45), Inches(0.56), ["Feed-Forward", "Network"], COLORS["red"], font_size=13)

    add_box(slide, Inches(4.25), Inches(6.25), Inches(1.0), Inches(0.45), "LM Head", COLORS["green"], font_size=14)
    add_box(slide, Inches(1.0), Inches(6.25), Inches(1.8), Inches(0.45), "Next-Token Output", COLORS["green"], font_size=14)

    add_arrow(slide, Inches(1.35), Inches(1.85), Inches(1.35), Inches(2.0))
    add_elbow(slide, Inches(1.2), Inches(2.55), Inches(1.95), Inches(2.96))
    add_elbow(slide, Inches(2.72), Inches(2.55), Inches(1.95), Inches(2.96))
    add_arrow(slide, Inches(1.95), Inches(3.17), Inches(1.95), Inches(3.35))
    add_arrow(slide, Inches(2.37), Inches(4.7), Inches(2.65), Inches(4.7))
    add_arrow(slide, Inches(3.5), Inches(4.7), Inches(3.75), Inches(4.7))
    add_arrow(slide, Inches(4.73), Inches(5.95), Inches(4.73), Inches(6.25))
    add_arrow(slide, Inches(4.25), Inches(6.47), Inches(2.8), Inches(6.47))

    # Right side
    add_box(slide, Inches(7.15), Inches(1.3), Inches(1.6), Inches(0.55), "Input Tokens", COLORS["blue"])
    add_box(slide, Inches(7.15), Inches(2.0), Inches(1.35), Inches(0.55), "Token Embedding", COLORS["blue"], font_size=14)
    add_box(slide, Inches(8.65), Inches(2.0), Inches(1.35), Inches(0.55), "Positional Encoding", COLORS["blue"], font_size=14)
    add_box(slide, Inches(7.95), Inches(2.75), Inches(1.2), Inches(0.42), "Add", COLORS["gray"], font_size=14)

    add_box(slide, Inches(7.0), Inches(3.35), Inches(2.75), Inches(2.95), "One Dynamic Liquid Block", RGBColor(248, 250, 252), font_size=16)
    add_box(slide, Inches(7.3), Inches(3.8), Inches(2.15), Inches(0.38), "Add & Norm", COLORS["gray"], font_size=13)
    add_box(slide, Inches(7.3), Inches(4.28), Inches(2.15), Inches(0.66), ["Masked Multi-Head Attention", "Q / K / V / O = Liquid CfC"], COLORS["yellow"], font_size=13)
    add_box(slide, Inches(7.3), Inches(5.04), Inches(2.15), Inches(0.38), "Gated Add & Norm", COLORS["purple"], font_size=13)
    add_box(slide, Inches(7.3), Inches(5.52), Inches(2.15), Inches(0.66), ["Feed-Forward Network", "Liquid Linear - GELU - Liquid Linear"], COLORS["red"], font_size=13)

    add_box(slide, Inches(10.15), Inches(4.1), Inches(2.2), Inches(0.95),
            ["Temporal Refinement", "Reuse the same block", "for N refinement steps"], COLORS["purple"], font_size=16)

    add_box(slide, Inches(10.4), Inches(6.25), Inches(1.0), Inches(0.45), "LM Head", COLORS["green"], font_size=14)
    add_box(slide, Inches(11.55), Inches(6.25), Inches(1.35), Inches(0.45), "Next-Token Output", COLORS["green"], font_size=14)

    add_arrow(slide, Inches(7.95), Inches(1.85), Inches(7.95), Inches(2.0))
    add_elbow(slide, Inches(7.82), Inches(2.55), Inches(8.55), Inches(2.96))
    add_elbow(slide, Inches(9.32), Inches(2.55), Inches(8.55), Inches(2.96))
    add_arrow(slide, Inches(8.55), Inches(3.17), Inches(8.55), Inches(3.35))
    add_arrow(slide, Inches(9.15), Inches(6.18), Inches(10.4), Inches(6.47))
    add_arrow(slide, Inches(11.4), Inches(6.47), Inches(11.55), Inches(6.47))
    add_elbow(slide, Inches(9.45), Inches(5.85), Inches(9.1), Inches(4.0))
    add_textbox(slide, Inches(9.55), Inches(3.95), Inches(0.6), Inches(0.25), "repeat", font_size=12, bold=False)

    add_textbox(slide, Inches(1.25), Inches(7.45), Inches(10.7), Inches(0.35),
                "Left: depth comes from stacking Decoder Block 1 ... Decoder Block N. Right: one block is reused and evolves through temporal refinement.",
                font_size=15, bold=False, color=COLORS["text"])


def build_slide_2(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = COLORS["bg"]
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12.0), Inches(0.45),
                "Large-Model Parameter Scale Contrast", font_size=28, bold=True)

    add_textbox(slide, Inches(0.5), Inches(0.75), Inches(3.5), Inches(0.35), "Our qwen-like one-layer liquid LLM", font_size=18, bold=True, align=PP_ALIGN.LEFT)
    add_box(slide, Inches(0.5), Inches(1.1), Inches(1.0), Inches(0.7), ["2.80B", "params"], RGBColor(139, 92, 246), font_size=18)
    add_textbox(slide, Inches(1.7), Inches(1.25), Inches(2.5), Inches(0.45), "~5.21 GiB FP16", font_size=16, bold=False, align=PP_ALIGN.LEFT)

    add_textbox(slide, Inches(0.5), Inches(2.2), Inches(3.0), Inches(0.35), "Qwen3-235B-A22B active scale", font_size=18, bold=True, align=PP_ALIGN.LEFT)
    add_box(slide, Inches(0.5), Inches(2.55), Inches(5.2), Inches(0.7), ["22B active params", "about 7.9x larger"], RGBColor(245, 158, 11), font_size=18)

    add_textbox(slide, Inches(0.5), Inches(3.7), Inches(3.0), Inches(0.35), "Qwen2.5-72B dense scale", font_size=18, bold=True, align=PP_ALIGN.LEFT)
    add_box(slide, Inches(0.5), Inches(4.05), Inches(6.2), Inches(0.7), ["72B params", "about 25.7x larger"], RGBColor(34, 197, 94), font_size=18)

    add_textbox(slide, Inches(0.5), Inches(5.2), Inches(3.4), Inches(0.35), "Qwen3-235B-A22B total scale", font_size=18, bold=True, align=PP_ALIGN.LEFT)
    add_box(slide, Inches(0.5), Inches(5.55), Inches(7.2), Inches(0.7), ["235B total params", "about 84x larger"], RGBColor(239, 68, 68), font_size=18)

    add_textbox(slide, Inches(0.5), Inches(6.8), Inches(11.6), Inches(0.8),
                "Interpretation: a liquid block is individually heavier than one standard Transformer block, but a one-layer dynamic design can still be much smaller than real frontier-scale dense or MoE LLMs because those systems stack many large blocks or activate huge expert capacity.",
                font_size=16, bold=False, align=PP_ALIGN.LEFT)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    build_slide_1(prs)
    build_slide_2(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
