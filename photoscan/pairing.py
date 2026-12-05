"""Match each front with its back by where it lies on the glass.

"inplace" (default): you flip each photo over where it lies, like turning a
page. Its back then sits in the same spot, so centres match. Its picture is a
mirror image of the front, which is why sizes are compared with width and
height possibly swapped too.

"mirror": you lift all photos together and flip the whole group over left to
right (like turning a book page with all photos on it). Then a photo that was
near the left edge ends up near the right edge, so x is mirrored across the bed.
"""
from __future__ import annotations

import itertools
import math

from .detect import Region

MAX_CENTER_DIST_IN = 1.5


def _cost(f: dict, b: dict, bed_w_in: float, mode: str) -> float:
    bx = bed_w_in - b["cx"] if mode == "mirror" else b["cx"]
    d = math.hypot(f["cx"] - bx, f["cy"] - b["cy"])
    fs = sorted((f["width"], f["height"]))
    bs = sorted((b["width"], b["height"]))
    size = abs(fs[0] - bs[0]) + abs(fs[1] - bs[1])
    return d + 0.5 * size


def pair(
    fronts: list[Region],
    front_dpi: float,
    backs: list[Region],
    back_dpi: float,
    bed_w_in: float,
    mode: str = "inplace",
) -> list[tuple[int | None, int | None, float | None]]:
    """Return (front_index, back_index, cost) triples, unmatched ones with None.

    Order follows the fronts (reading order), with unmatched backs at the end.
    """
    F = [r.in_inches(front_dpi) for r in fronts]
    B = [r.in_inches(back_dpi) for r in backs]
    cost = [[_cost(f, b, bed_w_in, mode) for b in B] for f in F]

    best: dict[int, int] = {}
    if F and B:
        n, m = len(F), len(B)
        if max(n, m) <= 8:
            # Exhaustive search for the assignment with lowest total cost.
            best_total = math.inf
            if n <= m:
                for perm in itertools.permutations(range(m), n):
                    t = sum(min(cost[i][perm[i]], MAX_CENTER_DIST_IN * 2) for i in range(n))
                    if t < best_total:
                        best_total, best = t, {i: perm[i] for i in range(n)}
            else:
                for perm in itertools.permutations(range(n), m):
                    t = sum(min(cost[perm[j]][j], MAX_CENTER_DIST_IN * 2) for j in range(m))
                    if t < best_total:
                        best_total, best = t, {perm[j]: j for j in range(m)}
        else:
            used: set[int] = set()
            cells = sorted((cost[i][j], i, j) for i in range(n) for j in range(m))
            for c, i, j in cells:
                if i not in best and j not in used:
                    best[i] = j
                    used.add(j)
        best = {i: j for i, j in best.items() if cost[i][j] <= MAX_CENTER_DIST_IN}

    out: list[tuple[int | None, int | None, float | None]] = []
    for i in range(len(F)):
        j = best.get(i)
        out.append((i, j, round(cost[i][j], 3) if j is not None else None))
    used_b = set(best.values())
    for j in range(len(B)):
        if j not in used_b:
            out.append((None, j, None))
    return out
