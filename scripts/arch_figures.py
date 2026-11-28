"""Write the three architecture diagrams used in the report as SVG files.

    python3 scripts/arch_figures.py OUT_DIR
"""

import math
import sys
from pathlib import Path

FONT = 'font-family="Helvetica, Arial, sans-serif"'
INK, MUTED = "#1c1c1c", "#52514e"
STYLES = {  # fill, stroke, dash
    "plain": ("#f6f6f4", "#8a8a85", ""),
    "history": ("#e9f1fc", "#2a78d6", ' stroke-dasharray="5 3"'),
    "across": ("#fdefe8", "#d95926", ' stroke-dasharray="5 3"'),
    "io": ("#ffffff", "#52514e", ""),
    "token": ("#ffffff", "#8a8a85", ""),
}


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Canvas:
    def __init__(self, width, height, tag):
        self.width, self.height, self.tag, self.parts = width, height, tag, []

    def box(self, x, y, w, h, lines, kind="plain", size=10.5, bold=True, stroke_width=1.3):
        fill, stroke, dash = STYLES[kind]
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"{dash}/>')
        step = size + 3.5
        first = y + h / 2 - (len(lines) - 1) * step / 2 + size * 0.35
        for k, line in enumerate(lines):
            weight = ' font-weight="600"' if bold and k == 0 else ""
            self.parts.append(f'<text x="{x + w / 2}" y="{first + k * step:.1f}" text-anchor="middle" font-size="{size}"{weight} fill="{INK}" {FONT}>{esc(line)}</text>')

    def text(self, x, y, lines, size=9.5, anchor="start", color=MUTED, weight=None):
        if isinstance(lines, str):
            lines = [lines]
        for k, line in enumerate(lines):
            extra = f' font-weight="{weight}"' if weight else ""
            self.parts.append(f'<text x="{x}" y="{y + k * (size + 3.5):.1f}" text-anchor="{anchor}" font-size="{size}"{extra} fill="{color}" {FONT}>{esc(line)}</text>')

    def arrow(self, x1, y1, x2, y2, color="#52514e", dash=False):
        d = ' stroke-dasharray="4 3"' if dash else ""
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.3"{d} marker-end="url(#ah{self.tag})"/>')

    def path(self, d, color="#52514e", dash=True):
        extra = ' stroke-dasharray="4 3"' if dash else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{extra} marker-end="url(#ah{self.tag})"/>')

    def line(self, x1, y1, x2, y2, color="#c3c2b7", width=1):
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')

    def svg(self):
        marker = (f'<defs><marker id="ah{self.tag}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                  f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#52514e"/></marker></defs>')
        return (f'<svg viewBox="0 0 {self.width} {self.height}" width="100%" xmlns="http://www.w3.org/2000/svg">'
                + marker + "".join(self.parts) + "</svg>")


def figure_1():
    c = Canvas(700, 606, 1)
    c.box(150, 18, 200, 56, ["Features x_i", "61 numbers: 57 cross-sectional ranks", "and 4 market-wide values"], "plain")
    c.box(370, 18, 200, 56, ["History S_i", "60 days x 8 channels", "GRU and transformer variants only"], "history")
    c.box(370, 104, 200, 62, ["History encoder", "GRU or temporal transformer", "(Figure 2) gives u_i, 64 numbers"], "history")
    c.box(150, 198, 420, 46, ["Concatenate: c_i = [ x_i ; u_i ]", "125 numbers (61 for the MLP variants, which have no history)"], "plain")
    c.box(190, 276, 340, 58, ["Body, same weights for every stock", "Linear 125 to 256, GELU, dropout, Linear 256 to 128, GELU, dropout", "gives g_i, 128 numbers"], "plain", size=10)
    c.box(150, 370, 420, 76, ["Attention across stocks (Figure 3)", "the g_i of all N stocks in the cross-section attend to each other", "one transformer layer, 4 heads, gives h_i, 128 numbers"], "across")
    c.box(190, 482, 340, 48, ["Head: linear layer, 128 to 2", "forecasts of the 1-day and 5-day standardised excess return"], "plain", size=10)
    c.box(150, 560, 420, 40, ["Loss: squared error on the known targets", "Trading score: the 1-day output"], "io", size=10)
    c.arrow(250, 74, 250, 198)
    c.arrow(470, 74, 470, 104)
    c.arrow(470, 166, 470, 198)
    c.arrow(360, 244, 360, 276)
    c.arrow(360, 334, 360, 370)
    c.arrow(360, 446, 360, 482)
    c.arrow(360, 530, 360, 560)
    c.path("M 530 305 L 612 305 L 612 506 L 530 506", dash=True)
    c.text(618, 392, ["variants", "without", "attention", "across stocks", "skip it:", "h_i = g_i"], size=9)
    c.line(138, 104, 138, 334, "#8a8a85", 1.5)
    c.text(130, 205, ["Each stock is", "processed on", "its own, with", "the same weights", "for every stock"], size=9, anchor="end")
    c.line(138, 370, 138, 446, "#d95926", 1.5)
    c.text(130, 400, ["Stocks of one", "cross-section", "interact here"], size=9, anchor="end", color="#d95926")
    c.line(138, 482, 138, 530, "#8a8a85", 1.5)
    c.text(130, 503, ["Each stock", "on its own"], size=9, anchor="end")
    c.text(150, 10, "Blue dashed: only in the GRU and transformer variants.  Orange dashed: only in the two attention-across-stocks variants.", size=8.5)
    return c.svg()


def figure_2():
    c = Canvas(700, 420, 2)
    c.text(10, 20, "GRU history encoder", size=11, color=INK, weight="600")
    c.text(10, 34, "2 layers of 64 units, dropout 0.2 between them", size=9)
    c.text(368, 20, "Temporal transformer history encoder", size=11, color=INK, weight="600")
    c.text(368, 34, "attention across the 60 days of one stock", size=9)
    c.line(350, 12, 350, 410)

    xs, w = [18, 83, 148, 213, 278], 52
    names = ["s_1", "s_2", "...", "s_59", "s_60"]
    c.text(18, 46, "day inputs, 8 numbers each", size=8.5)
    for rows, label, y in ((0, "day inputs, 8 numbers each", 50), (1, "GRU layer 1", 112), (2, "GRU layer 2", 172)):
        for x, name in zip(xs, names):
            if name == "...":
                c.text(x + w / 2, y + 20, "...", size=14, anchor="middle", color=INK)
            else:
                c.box(x, y, w, 30, [name if rows == 0 else f"GRU {rows}"], "token" if rows == 0 else "history", size=10, bold=False)
        if rows:
            for a, b in zip(xs[:-1], xs[1:]):
                c.arrow(a + w, y + 15, b, y + 15)
    for x, name in zip(xs, names):
        if name != "...":
            c.arrow(x + w / 2, 80, x + w / 2, 112)
            c.arrow(x + w / 2, 142, x + w / 2, 172)
    c.arrow(xs[-1] + w / 2, 202, xs[-1] + w / 2, 244)
    c.box(206, 244, 130, 36, ["u_i, 64 numbers", "last step (today so far)"], "plain", size=9.5)
    c.text(18, 316, ["Reads the 60 days in order; the hidden state carries information forward.",
                     "Only the output at the last step, today so far, is kept as the summary u_i."], size=9)

    xt, wt = [368, 433, 498, 563, 628], 52
    c.text(366, 52, "day inputs s_t, 8 numbers", size=8.5)
    for x, name in zip(xt, names):
        if name == "...":
            c.text(x + wt / 2, 84, "...", size=14, anchor="middle", color=INK)
        else:
            c.box(x, 62, wt, 30, [name], "token", size=10, bold=False)
    c.arrow(524, 92, 524, 112)
    c.box(368, 112, 312, 34, ["Linear 8 to 64, plus a learned position vector p_t"], "history", size=10, bold=False)
    c.arrow(524, 146, 524, 166)
    for x, name in zip(xt, names):
        if name == "...":
            c.text(x + wt / 2, 188, "...", size=14, anchor="middle", color=INK)
        else:
            c.box(x, 166, wt, 30, ["z_" + name[2:]], "token", size=10, bold=False)
    c.arrow(524, 196, 524, 214)
    c.box(368, 214, 312, 92, ["2 layers, each:", "LayerNorm, attention over the 60 days (4 heads of 16), add",
                              "LayerNorm, feed-forward 64 to 128 to 64, add", "every day attends to all 60 days of the same stock"], "history", size=9.5)
    c.arrow(524, 306, 524, 326)
    for x, name in zip(xt, names):
        if name == "...":
            c.text(x + wt / 2, 348, "...", size=14, anchor="middle", color=INK)
        else:
            c.box(x, 326, wt, 30, ["z'_" + name[2:]], "token", size=10, bold=False, stroke_width=2.2 if name == "s_60" else 1.3)
    c.arrow(xt[-1] + wt / 2, 356, xt[-1] + wt / 2, 376)
    c.box(530, 376, 150, 36, ["u_i, 64 numbers", "output at day 60 (today)"], "plain", size=9.5)
    c.text(366, 396, ["Histories shorter", "than 60 days are", "zero-padded"], size=8.5)
    return c.svg()


def figure_3():
    c = Canvas(700, 484, 3)
    steps = [
        (18, 46, ["Tokens G: one row of 128 numbers per stock", "g_1, ..., g_N of one cross-section (N up to about 300)"]),
        (90, 34, ["LayerNorm gives G-hat"]),
        (150, 60, ["Queries, keys, values for each of 4 heads", "Q = G-hat W_Q,  K = G-hat W_K,  V = G-hat W_V", "each head: N rows of 32 numbers, same W for all stocks"]),
        (236, 60, ["Attention weights per head", "A = softmax( Q K^T / sqrt(32) )", "N x N, padded slots masked, each row sums to 1"]),
        (322, 60, ["Mix the values and join the 4 heads", "G' = G + [ A1 V1 , ... , A4 V4 ] W_O", "residual: each stock keeps its own vector"]),
        (408, 60, ["Feed-forward block", "H = G' + FFN( LayerNorm(G') )", "FFN: 128 to 256 to 128 with ReLU; row i of H is h_i"]),
    ]
    for y, h, lines in steps:
        c.box(15, y, 330, h, lines, "across" if y in (150, 236, 322) else "plain", size=10, bold=True)
    for (y, h, _), (y2, _, _) in zip(steps[:-1], steps[1:]):
        c.arrow(180, y + h, 180, y2)

    c.text(380, 24, "Attention weights A for one head (illustrative, not measured)", size=10.5, color=INK, weight="600")
    n, cell, gx, gy = 8, 30, 420, 78
    labels = ["1", "2", "3", "i", "", "", "", "N"]
    c.text(gx + n * cell / 2, 60, "stock j being read (key)", size=9, anchor="middle")
    for k, name in enumerate(["1", "2", "3", "4", "...", "", "", "N"]):
        c.text(gx + k * cell + cell / 2, 72, name, size=8.5, anchor="middle")
    raw = [[math.exp(1.8 * math.sin(1.3 * i + 2.1 * j + 0.5)) for j in range(n)] for i in range(n)]
    for i in range(n):
        total = sum(raw[i])
        c.text(gx - 8, gy + i * cell + cell / 2 + 3, labels[i], size=8.5, anchor="end")
        for j in range(n):
            share = raw[i][j] / total
            alpha = min(1.0, share * 4.2)
            c.parts.append(f'<rect x="{gx + j * cell}" y="{gy + i * cell}" width="{cell}" height="{cell}" fill="#d95926" fill-opacity="{alpha:.2f}" stroke="#e1e0d9" stroke-width="1"/>')
    c.parts.append(f'<rect x="{gx}" y="{gy + 3 * cell}" width="{n * cell}" height="{cell}" fill="none" stroke="#1c1c1c" stroke-width="2"/>')
    c.text(gx - 40, gy + n * cell / 2 - 14, ["stock i", "reading", "(query)"], size=8.5, anchor="middle")
    c.text(380, 346, ["Row i (outlined): how much stock i takes from each stock j.",
                      "Its new vector is the weighted average of all stocks' value",
                      "vectors using this row, added to its own vector."], size=9.5)
    c.text(380, 398, ["The weights come only from how similar the stocks' vectors are.",
                      "There is no ticker, sector or correlation input, and no ordering",
                      "of stocks, so the result does not depend on how they are listed."], size=9.5)
    return c.svg()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, build in (("fig1.svg", figure_1), ("fig2.svg", figure_2), ("fig3.svg", figure_3)):
        (out / name).write_text(build())
    print("wrote figures to", out)
