"""Shapes and words to draw over the screen, or to put into an app as a picture. panel.swift draws them.

A step of the planner: "draw KIND COLOR NUMBERS [WORDS]", such as "draw rect brown 300 500 400 300". Places go from 0 to
1000 to the right and down.
"""

import math
import re

COLORS = {"red": 0xE5484D, "orange": 0xF5803E, "yellow": 0xFFD43B, "green": 0x38A169, "blue": 0x3B82F6, "purple": 0x8B5CF6,
          "pink": 0xF472B6, "brown": 0x9C6B4A, "black": 0x1A1A1A, "white": 0xFFFFFF, "gray": 0x9CA3AF, "grey": 0x9CA3AF,
          "lightblue": 0x93C5FD, "darkgreen": 0x276749, "tan": 0xE0C097, "gold": 0xD4A017}
NUMBERS = {"rect": 4, "oval": 4, "box": 4, "ring": 4, "line": 4, "arrow": 4, "text": 3, "note": 2}  # shape and path: any even number
MOST, WORDS = 80, 400  # shapes in a drawing, characters in a text
KINDS = ('"draw rect COLOR X Y W H", "draw oval COLOR X Y W H" (filled), "draw box COLOR X Y W H", "draw ring COLOR X Y W H" (only the edge), '
         '"draw line COLOR X Y X2 Y2", "draw arrow COLOR X Y X2 Y2" (points at X2 Y2), "draw shape COLOR X Y X Y X Y ..." (filled, any corners), '
         '"draw path COLOR X Y X Y ..." (an open curve), "draw text COLOR X Y SIZE WORDS", "draw note COLOR X Y WORDS" (a card with words on it). '
         f"COLOR: {', '.join(COLORS)} or #rrggbb")


PEN_KINDS = ('"draw line black X Y X2 Y2", "draw path black X Y X Y ..." (an open curve), "draw shape black X Y X Y X Y ..." (corners, closed), '
             '"draw box black X Y W H", "draw ring black X Y W H" (an oval)')


def parse(what: str, size: tuple[int, int] = (1000, 1000)) -> dict:
    """{"kind", "color", "at", "text"} with places from 0 to 1000. size: what the numbers go up to. ValueError when it is no shape."""
    kind, color, *rest = what.split() + [""] * 2
    if color.lower() in COLORS:
        rgb = COLORS[color.lower()]
    elif re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        rgb = int(color[1:], 16)
    else:
        raise ValueError(what)
    rest = [word for word in rest if word]
    if kind in ("shape", "path"):
        count = len(rest)
        if count % 2 or not (6 if kind == "shape" else 4) <= count <= 120:
            raise ValueError(what)
    else:
        count = NUMBERS.get(kind, 0)
    if not count or len(rest) < count or (kind in ("text", "note")) != (len(rest) > count):
        raise ValueError(what)
    at = [float(word.strip(",")) for word in rest[:count]]
    scaled = [n * 1000 / size[i % 2] for i, n in enumerate(at)]
    if not all(-500 <= n <= 1500 for n in scaled):  # also refuses nan
        raise ValueError(what)
    text = " ".join(rest[count:])
    if not text.isprintable() or len(text) > WORDS:
        raise ValueError(what)
    return {"kind": kind, "color": rgb, "at": [round(n, 1) for n in scaled], "text": text}


def lines(shape: dict) -> list[list[float]]:
    """The strokes of a pen that draw it: each x y x y ..., from 0 to 1000. Only edges, and no words."""
    kind, at = shape["kind"], shape["at"]
    if kind in ("text", "note"):
        return []
    if kind in ("rect", "box"):
        x, y, wide, high = at
        out = [[x, y, x + wide, y, x + wide, y + high, x, y + high, x, y]]
    elif kind in ("oval", "ring"):
        x, y, wide, high = at
        round_ = [math.tau * n / 24 for n in range(25)]
        out = [[n for a in round_ for n in (x + wide / 2 * (1 + math.cos(a)), y + high / 2 * (1 + math.sin(a)))]]
    elif kind == "shape":
        out = [at + at[:2]]
    elif kind == "path" and len(at) > 4:  # as panel.swift has it: through the middles, bent by the points
        p = list(zip(at[::2], at[1::2]))
        here, curve = p[0], [*p[0]]
        for n in range(1, len(p) - 1):
            bend, to = p[n], p[n + 1] if n == len(p) - 2 else tuple((a + b) / 2 for a, b in zip(p[n], p[n + 1]))
            for t in (0.25, 0.5, 0.75, 1):
                curve += [(1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c for a, b, c in zip(here, bend, to)]
            here = to
        out = [curve]
    else:
        out = [at]
    if kind == "arrow":
        x, y, x2, y2 = at
        way = math.atan2(y2 - y, x2 - x)
        out.append([n for turn in (2.6, 0, -2.6) for n in (
            (x2 + 32 * math.cos(way + turn), y2 + 32 * math.sin(way + turn)) if turn else (x2, y2))])
    # Off the window's edge, which would resize it. In pieces, so that a long one can be stopped.
    out = [[round(min(990, max(10, n)), 1) for n in line] for line in out]
    return [line[i : i + 50] for line in out for i in range(0, len(line) - 2, 48)]
