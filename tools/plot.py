"""Render the 80 measured rounds as a GitHub-compatible SVG, using only Python."""
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.study import SUMMARY, summarize

OUTPUT = Path(__file__).resolve().parents[1] / "docs/rollouts.svg"


def render(study):
    total = summarize(study)
    rows = study["rounds"]
    focus = rows[44]
    threshold = 20
    ink, sub, teal, amber = "#132e42", "#415d71", "#167c77", "#e89732"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 424" role="img" '
        'aria-labelledby="title desc">',
        '<title id="title">F160 · Mixed groups per rollout</title>',
        '<desc id="desc">Teal shows effective groups from the initial queue. '
        'Gold shows additional effective groups contributed by replenishment. '
        'All 80 rounds reach the minimum of 20 groups.</desc>',
        '<rect width="1160" height="424" fill="#f6f8fa" rx="14"/>',
        '<g font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">',
    ]

    def text(x, y, label, size=16, color=sub, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                   f'font-size="{size}" font-weight="{weight}">{label}</text>')

    def rect(x, y, w, h, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    def rule(x1, x2, y, color):
        svg.append(f'<path d="M{x1} {y}H{x2}" stroke="{color}" stroke-width="1"/>')

    text(34, 41, "F160   /   Mixed groups per rollout", 23, ink, 700)
    text(1124, 40, f'{total["refill_rounds"]} of {len(rows)} rounds needed replenishment',
         18, ink, 600, "end")
    rect(35, 63, 13, 13, teal)
    text(57, 75, f'Initial queue  ·  {total["main_mixed"]:,}')
    rect(245, 63, 13, 13, amber)
    text(267, 75, f'From replenishment  ·  {total["extra_mixed"]}')
    text(1124, 75, '1 group = 4 answers with at least one correct and one wrong', anchor="end")
    for y in (0, 10, 20, 30):
        pos = 310 - 6 * y
        text(52, pos + 5, y, 15, sub, anchor="end")
        rule(62, 1105, pos, "#d8e1e6")
    for r in rows:
        i, n, bonus = r["rollout"], r["main_mixed"], r["extra_mixed"]
        x = 64 + (i - 1) * 13
        svg.append(f'<g><title>Round {i}: {n} + {bonus} = {n + bonus}</title>')
        rect(x, 310 - n * 6, 10, n * 6, teal)
        if bonus:
            rect(x, 310 - (n + bonus) * 6, 10, bonus * 6, amber)
        if i in (1, 45) or i % 10 == 0:
            text(x + 5, 334, i, 15, ink if i == 45 else sub, 700 if i == 45 else 400, "middle")
        svg.append("</g>")
    y = 310 - threshold * 6
    svg.append(f'<path d="M62 {y}H1105" stroke="{ink}" stroke-width="1.6" stroke-dasharray="5 4"/>')
    rule(35, 1124, 353, "#d8e1e6")
    text(35, 392, "ROUND 45", 16, ink, 700)
    text(146, 392, f'{focus["main_mixed"]} mixed groups fell below {threshold}. '
         f'Sampling {focus["extra"]} more questions added {focus["extra_mixed"]} mixed groups.', 18, ink)
    text(1124, 392, f'{focus["main_mixed"] + focus["extra_mixed"]} groups used', 18, teal, 700, "end")
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(render(json.loads(SUMMARY.read_bytes())), encoding="utf8", newline="\n")
