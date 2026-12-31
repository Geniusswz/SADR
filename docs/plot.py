"""Build the README's paired comparison plot using only the released aggregate CSV."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parent
with (root.parent / "results/contrasts.csv").open(encoding="utf8") as f:
    data = {
        (r["dataset"], r["contrast"]): r
        for r in csv.DictReader(f)
        if r["metric"] == "AP"
    }

labels = [
    ("Measured vs. interpolated block", "SADR-Near - SADR-Near-IDW"),
    ("Add a block to planes", "SADR - SADR-Wide"),
    ("Add planes to a block", "SADR - SADR-Near"),
]
colors = {"Pulpy3D": "#007e78", "ToothFairy3 S": "#be5a18"}


def x(val):
    return 516 + val * 38


def marker(px, py, color, diamond):
    if diamond:
        return f'<path d="M{px:.2f} {py - 7}l7 7 -7 7 -7 -7Z" fill="{color}"/>'
    return f'<circle cx="{px:.2f}" cy="{py}" r="6.5" fill="{color}"/>'


svg = [
    """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="395" viewBox="0 0 1200 395" role="img" aria-labelledby="title">
<title id="title">Paired differences in thin-pulp AP with case-level 95% bootstrap intervals</title>
<rect width="1200" height="395" rx="15" fill="#f4f8fa"/>
<g font-family="Arial, Helvetica, sans-serif" fill="#142d41">
<text x="30" y="43" font-size="24" font-weight="bold">Thin-pulp AP difference</text>
<text x="1168" y="43" text-anchor="end" font-size="19" font-weight="bold">pp [95% CI]</text>"""
]
for j, (name, color) in enumerate(colors.items()):
    px = 435 + 165 * j
    svg.append(marker(px, 36, color, j))
    svg.append(f'<text x="{px + 16}" y="43" font-size="20">{name}</text>')
for i in range(-4, 11, 2):
    shade = "#647e8d" if i == 0 else "#d3dfe5"
    svg.append(f'<path d="M{x(i)} 67V331" stroke="{shade}" stroke-width="1.3"/>')
    svg.append(
        f'<text x="{x(i)}" y="360" text-anchor="middle" font-size="18">{i}</text>'
    )
for i, (label, key) in enumerate(labels):
    cy = 109 + 90 * i
    svg.append(f'<text x="30" y="{cy + 7}" font-size="20">{label}</text>')
    if i < 2:
        svg.append(f'<path d="M30 {cy + 45}H1170" stroke="#d3dfe5"/>')
    for j, (name, color) in enumerate(colors.items()):
        row = data[name, key]
        v, lo, hi = (float(row[k]) for k in ("estimate", "lower95", "upper95"))
        y = cy - 16 + j * 32
        svg.append(
            f'<path d="M{x(lo):.2f} {y}H{x(hi):.2f} M{x(lo):.2f} {y - 6}v12 M{x(hi):.2f} {y - 6}v12" stroke="{color}" stroke-width="2.7"/>'
        )
        svg.append(marker(x(v), y, color, j))
        value = f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace("-", "−")
        svg.append(
            f'<text x="1168" y="{y + 7}" text-anchor="end" fill="{color}" font-size="20" font-weight="bold">{value}</text>'
        )
svg.append(
    '<text x="630" y="385" text-anchor="middle" font-size="17">Percentage points</text></g></svg>'
)
(root / "assets" / "effects.svg").write_text("\n".join(svg) + "\n", encoding="utf8")
