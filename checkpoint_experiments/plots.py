"""Dependency-free editable SVG figures; raw data are exported separately."""

from html import escape
from pathlib import Path

import numpy as np


def text(x, y, value, size=13):
    return f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="{size}">{escape(str(value))}</text>'


def save(path, body, width, height):
    Path(path).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>{body}</svg>',
        encoding="utf-8",
    )


def curve(path, xs, ys, title, xlabel, ylabel):
    low, high = min(ys), max(ys)
    margin = max((high - low) * 0.15, 0.01)
    low, high = low - margin, high + margin
    body = text(65, 30, title, 17) + text(280, 345, xlabel) + text(12, 60, ylabel)
    for step in range(6):
        value = low + (high - low) * step / 5
        y = 290 - 230 * step / 5
        body += f'<path d="M 70 {y} H 575" stroke="#dddddd"/>' + text(
            10, y + 4, f"{value:.3f}", 11
        )
    points = []
    for i, (xvalue, yvalue) in enumerate(zip(xs, ys)):
        x = 85 + i * 470 / max(1, len(xs) - 1)
        y = 290 - (yvalue - low) / (high - low) * 230
        points.append(f"{x},{y}")
        body += f'<circle cx="{x}" cy="{y}" r="4" fill="#2463aa"/>' + text(
            x - 8, 315, xvalue
        )
    body += f'<polyline points="{" ".join(points)}" fill="none" stroke="#2463aa" stroke-width="2"/>'
    save(path, body, 610, 365)


def heatmap(path, matrix, rows, columns, title):
    values = np.asarray(matrix, dtype=float)
    cell = 32
    left = min(400, max(140, max((len(str(row)) for row in rows), default=0) * 8))
    width, height = max(600, left + len(columns) * cell + 30), 150 + len(rows) * cell
    body = text(15, 25, title, 16)
    maximum = max(float(values.max()), 1e-9)
    for column, label in enumerate(columns):
        x = left + column * cell + 15
        body += f'<text transform="translate({x},100) rotate(-55)" font-family="sans-serif" font-size="10">{escape(str(label))}</text>'
    for r, label in enumerate(rows):
        body += text(8, 128 + r * cell, label, 11)
        for c in range(len(columns)):
            value = float(values[r, c])
            shade = int(245 - 175 * value / maximum)
            body += f'<rect x="{left + c * cell}" y="{108 + r * cell}" width="31" height="31" fill="rgb({shade},{shade},245)"><title>{value:.6f}</title></rect>'
            if len(columns) <= 12:
                body += text(left + c * cell + 2, 127 + r * cell, f"{value:.2f}", 9)
    save(path, body, width, height)
