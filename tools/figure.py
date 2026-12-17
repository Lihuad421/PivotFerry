"""Render the documented development trajectory and held-out success counts."""

import json
import math
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parents[1]
study = json.loads((root / "evidence/contact/summary.json").read_text())["results"]
demo = json.loads((root / "pivotferry/recorded.json").read_text())["brake"]
drawing = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 542" role="img">',
    "<title>PushT positions from the recorded replay and held-out study results</title>",
    '<rect width="1140" height="542" rx="16" fill="#faf7ef"/>',
    '<g font-family="Arial, Helvetica, sans-serif">',
]
ink = "#242535"
gray = "#595e6e"
blue = "#2348ae"
orange = "#b54018"
teal = "#08695e"


def text(x, y, s, n=16, color=ink, bold=False, anchor="start"):
    drawing.append(
        f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
        f'font-size="{n}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
    )


def line(x, y, xx, yy, color, w=1):
    drawing.append(
        f'<path stroke="{color}" stroke-width="{w}" d="M{x} {y}L{xx} {yy}" stroke-linecap="round"/>'
    )


def block(x, y, pose, goal=False):
    cx, cy, a = pose
    fill = "#cae8de" if goal else "#f7a478"
    stroke = teal if goal else orange
    dash = 'stroke-dasharray="7 4"' if goal else ""
    drawing.append(
        f'<path d="M-60 0H60V30H15V120H-15V30H-60Z" fill="{fill}" fill-opacity=".85" '
        f'stroke="{stroke}" stroke-width="2.4" {dash} transform="translate({x + cx * 0.49:.3f} {y + cy * 0.49:.3f}) '
        f'rotate({math.degrees(a):.3f}) scale(.49)"/>'
    )


text(32, 39, "PIVOTFERRY    /    PUSH-T", 14, orange, True)
text(32, 80, "Plan the push and the stopping point", 30, ink, True)
text(32, 112, "Development replay    /    switch fault, seed 441", 16, gray)
text(603, 112, "Held-out starts    /    128 per regime", 16, gray)
frames = demo["frames"]
for col, tick in enumerate((0, 32, 70, len(frames))):
    x = 32 + 260 * (col % 2)
    y = 132 + 174 * (col // 2)
    drawing.append(
        f'<rect x="{x}" y="{y}" width="244" height="159" rx="9" fill="white" stroke="#dedbd1"/>'
    )
    text(x + 13, y + 23, f"t = {tick}", 14, gray, True)
    sequence = [frames[0]["before"], *[item["after"] for item in frames[:tick]]]
    tx, ty = x + 36, y - 38
    block(tx, ty, (256, 256, math.pi / 4), True)
    block(tx, ty, sequence[-1][2:])
    points = " ".join(f"{tx + s[0] * 0.49:.1f},{ty + s[1] * 0.49:.1f}" for s in sequence[-25:])
    if tick:
        drawing.append(
            f'<polyline fill="none" points="{points}" stroke="{blue}" stroke-width="2" opacity=".6"/>'
        )
    px, py = sequence[-1][:2]
    drawing.append(
        f'<circle r="7.3" cx="{tx + px * 0.49}" cy="{ty + py * 0.49}" fill="{blue}" stroke="white"/>'
    )
text(32, 505, "Pusher", 15, blue, True)
text(121, 505, "Movable block", 15, orange, True)
text(275, 505, "Target", 15, teal, True)
line(568, 104, 568, 498, "#d6d3c8")
for j, (regime, title) in enumerate(
    (("clean", "Clean"), ("lag", "Fixed lag"), ("switch", "Switch + outage"))
):
    y = 149 + j * 115
    text(603, y, title, 18, ink, True)
    for i, (key, label, color) in enumerate(
        (("flow", "Single", gray), ("endpoint18", "Endpoint 18", blue), ("brake", "Brake", teal))
    ):
        row = study[regime]["arms"][key]
        cy = y + 24 + 24 * i
        text(603, cy + 5, label, 15, color)
        line(728, cy, 1041, cy, "#e4e3da", 10)
        line(728, cy, 728 + 313 * row["success"], cy, color, 10)
        text(1102, cy + 5, row["successes"], 16, color, True, "end")
text(603, 505, "Success count at 300 steps or earlier", 15, gray)
drawing.append("</g></svg>")
(root / "evidence/control.svg").write_text("\n".join(drawing) + "\n", encoding="utf8", newline="\n")
