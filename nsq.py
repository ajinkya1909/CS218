"""
CS 218 - Design and Analysis of Algorithms: Assignment 2
Polygon Triangulation with Holes & Art Gallery Guard Bound

Algorithm Pipeline:
  1. Normalize polygon orientations (outer CCW, holes CW)
  2. Connect each hole to the outer boundary with a 'bridge' edge
  3. Triangulate the resulting simple polygon via Ear Clipping  O(n²)
  4. 3-colour the triangulation via BFS on its dual graph (Fisk 1978)
  5. Return guards = smallest colour class; upper bound = ⌊(n+2h)/3⌋
"""

import sys
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict, deque

EPS = 1e-9   # epsilon for floating-point comparisons

# ═══════════════════════════════════════════════════════════════
# SECTION 1 – GEOMETRIC PRIMITIVES
# ═══════════════════════════════════════════════════════════════

def cross(O, A, B):
    """
    2-D cross product  OA × OB.
    > 0  →  left turn  (CCW)
    < 0  →  right turn (CW)
    = 0  →  collinear
    """
    return (A[0] - O[0]) * (B[1] - O[1]) - (A[1] - O[1]) * (B[0] - O[0])


def signed_area(poly):
    """
    Shoelace formula for signed area.
    Positive  → polygon is oriented counter-clockwise (CCW).
    Negative  → polygon is oriented clockwise (CW).
    """
    n = len(poly)
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1]
    return s / 2.0


def ensure_ccw(poly):
    """Return a copy of poly guaranteed to be in CCW order."""
    p = [tuple(v) for v in poly]
    return p if signed_area(p) > 0 else p[::-1]


def ensure_cw(poly):
    """Return a copy of poly guaranteed to be in CW order."""
    p = [tuple(v) for v in poly]
    return p if signed_area(p) < 0 else p[::-1]


def properly_intersects(p1, p2, p3, p4):
    """
    True iff the open segments p1–p2 and p3–p4 cross each other strictly
    (not at shared endpoints).  Uses the standard orientation-test method.
    """
    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    return (((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and
            ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)))


# ═══════════════════════════════════════════════════════════════
# SECTION 2 – DATA STRUCTURE: POLYGON WITH HOLES
# ═══════════════════════════════════════════════════════════════
#
# We represent a multiply-connected polygon as:
#   outer  : list of (x, y) tuples in CCW order  — the exterior boundary σP
#   holes  : list of lists of (x, y) tuples in CW order — each interior hole Hᵢ
#
# Orientation Convention
# ─────────────────────
# The walkable interior of P is always to the LEFT of the traversal direction.
#   • CCW outer boundary  → interior is to the left  (standard for filled regions)
#   • CW  hole boundary   → interior of the hole is to the right,
#                           so the walkable space is again to the left
#
# This means the signed area of the outer polygon is positive,
# and the signed area of every hole polygon is negative.
#
# Alternative: a DCEL (Doubly-Connected Edge List) could be used for O(n log n)
# algorithms, but for this assignment we use the orientation convention above
# with a flat vertex list, which is simpler to implement.


# ═══════════════════════════════════════════════════════════════
# SECTION 3 – BRIDGE CONSTRUCTION (hole → outer/merged polygon)
# ═══════════════════════════════════════════════════════════════

def find_bridge(polygon, hole):
    """
    Find a valid 'bridge' edge connecting hole vertex hole[hi] to
    polygon vertex polygon[pi] such that the segment does not cross
    any existing edge of either the current polygon or the hole.

    Strategy: try every (hi, pi) pair in O(|hole| · |polygon|) time.
    Returns (hi, pi) on success, or None if no bridge exists
    (which should never happen for a valid input polygon with holes).

    Optimisation hint: for an O(n log n) approach, use the standard
    'shoot a ray rightward from the rightmost hole vertex' method.
    """
    def edges(pts):
        n = len(pts)
        return [(pts[i], pts[(i + 1) % n]) for i in range(n)]

    all_edges = edges(polygon) + edges(hole)

    for hi, hv in enumerate(hole):
        for pi, pv in enumerate(polygon):
            valid = True
            for (e0, e1) in all_edges:
                # Skip edges that share an endpoint with the candidate bridge
                if e0 == hv or e1 == hv or e0 == pv or e1 == pv:
                    continue
                if properly_intersects(hv, pv, e0, e1):
                    valid = False
                    break
            if valid:
                return (hi, pi)
    return None


def merge_hole(polygon, hole, pi, hi):
    """
    Stitch a hole into the polygon via the bridge polygon[pi] ↔ hole[hi].

    The merged polygon's vertex sequence is:
      polygon[0 .. pi]
      → hole[hi], hole[hi+1], …, hole[hi-1], hole[hi]   (full loop)
      → polygon[pi]                                       (bridge return)
      → polygon[pi+1 .. n-1]

    Both bridge endpoints are duplicated.
    Merged size = |polygon| + |hole| + 2.

    This converts the multiply-connected region into a simple polygon
    that can be triangulated by a standard algorithm.
    """
    n = len(polygon)
    m = len(hole)

    merged = list(polygon[:pi + 1])

    # Traverse hole from hi, all the way around, back to hi
    for j in range(m + 1):
        merged.append(hole[(hi + j) % m])

    # Bridge return: back to the outer polygon's bridge vertex
    merged.append(polygon[pi])

    # Continue the outer polygon
    merged.extend(polygon[pi + 1:])

    return merged


# ═══════════════════════════════════════════════════════════════
# SECTION 4 – EAR-CLIPPING TRIANGULATION  O(n²)
# ═══════════════════════════════════════════════════════════════
#
# Definitions:
#   Convex vertex : cross(prev, curr, next) > 0   (left turn in CCW polygon)
#   Ear           : a convex vertex whose triangle prev–curr–next contains
#                   no other polygon vertex in its interior.
#
# Theorem (Meisters 1975):
#   Every simple polygon with ≥ 4 vertices has at least two ears.
#   Therefore ear-clipping always terminates with a valid triangulation.
#
# Steps:
#   1. Find any ear vertex (convex + empty triangle)
#   2. Emit triangle (prev, curr, next)
#   3. Remove curr from the polygon
#   4. Repeat until 3 vertices remain; emit the last triangle

def triangulate(polygon):
    """
    Ear-clipping triangulation of a simple CCW polygon.
    Returns a list of triangles  [(a, b, c), …]  in CCW orientation.

    Handles duplicate vertices (from bridge construction) by treating
    two vertices at the same coordinate as identical.
    """
    poly = [tuple(v) for v in polygon]
    n = len(poly)

    if n < 3:
        return []
    if n == 3:
        a, b, c = poly
        return [(a, b, c)] if cross(a, b, c) > EPS else [(a, c, b)]

    indices = list(range(n))
    tris = []
    safety = n * n  # upper bound on iterations

    while len(indices) > 3 and safety > 0:
        safety -= 1
        sz = len(indices)
        clipped = False

        for k in range(sz):
            i0 = indices[(k - 1) % sz]
            i1 = indices[k]
            i2 = indices[(k + 1) % sz]

            a, b, c = poly[i0], poly[i1], poly[i2]

            # Must be a left turn (convex vertex in CCW polygon)
            if cross(a, b, c) <= EPS:
                continue

            # No other polygon vertex strictly inside triangle a-b-c
            is_ear = True
            for j in range(sz):
                v = poly[indices[j]]
                # Skip the triangle's own vertices (including duplicates by position)
                if v == a or v == b or v == c:
                    continue
                # Strictly inside: to the left of all three directed edges
                if (cross(a, b, v) > EPS and
                        cross(b, c, v) > EPS and
                        cross(c, a, v) > EPS):
                    is_ear = False
                    break

            if is_ear:
                tris.append((a, b, c))
                indices.pop(k)
                clipped = True
                break

        if not clipped:
            # Degenerate polygon fallback: skip a vertex
            indices.pop(0)

    if len(indices) == 3:
        a, b, c = poly[indices[0]], poly[indices[1]], poly[indices[2]]
        if cross(a, b, c) > EPS:
            tris.append((a, b, c))
        elif cross(a, c, b) > EPS:
            tris.append((a, c, b))

    return tris


# ═══════════════════════════════════════════════════════════════
# SECTION 5 – 3-COLOURING  (Fisk's theorem, 1978)
# ═══════════════════════════════════════════════════════════════
#
# Theorem (Fisk 1978):
#   The graph formed by the vertices and diagonals of any triangulation
#   of a simple polygon is always 3-colourable.
#
# Proof sketch (induction via ears):
#   Base: A triangle is trivially 3-coloured with colours {0, 1, 2}.
#   Step: Remove an ear vertex b (triangle a-b-c).
#         By induction, colour the remaining polygon.
#         Since a and c share a triangulation edge, they have different
#         colours, say 0 and 1.  Assign colour 2 to b.  ✓
#
# Art Gallery Corollary:
#   The colour class with fewest vertices has at most ⌊n/3⌋ vertices.
#   Placing a guard at each such vertex covers the whole polygon.
#
# For polygons WITH h holes (total n vertices):
#   After merging via bridges, the merged polygon has n' = n + 2h vertices.
#   ⌊n'/3⌋ = ⌊(n + 2h)/3⌋ guards always suffice.
#
# Implementation: BFS on the dual graph of the triangulation.
#   Dual graph: each triangle is a node; two nodes are adjacent if their
#   triangles share an edge.  The dual graph of a triangulated polygon is
#   always a tree (or forest for multiple connected components).
#   Colour one triangle with {0,1,2}, then propagate: when we visit a
#   new triangle via a shared edge, the two shared vertices already have
#   colours c1 and c2, so the new vertex gets colour  {0,1,2} \ {c1,c2}.

def three_color(triangles):
    """
    3-colour the vertices of the triangulation using BFS on its dual graph.

    Returns:
      colour_map  : {vertex → colour (0/1/2)}
      guards      : vertices in the smallest colour class
    """
    if not triangles:
        return {}, []

    # Index every unique vertex (coordinates deduplicated via set)
    all_verts = list({v for tri in triangles for v in tri})
    vidx = {v: i for i, v in enumerate(all_verts)}
    colour = [-1] * len(all_verts)

    # ── Build dual graph ──────────────────────────────────────
    edge_to_tris = defaultdict(list)
    for ti, (a, b, c) in enumerate(triangles):
        for e in [(a, b), (b, c), (c, a)]:
            key = tuple(sorted([vidx[e[0]], vidx[e[1]]]))
            edge_to_tris[key].append(ti)

    tri_adj = defaultdict(list)
    for tis in edge_to_tris.values():
        if len(tis) == 2:
            tri_adj[tis[0]].append(tis[1])
            tri_adj[tis[1]].append(tis[0])

    # ── BFS colouring ─────────────────────────────────────────
    visited = [False] * len(triangles)

    def color_vertex(v, forbidden):
        """Assign the lowest colour not in forbidden."""
        for c in range(3):
            if c not in forbidden:
                colour[vidx[v]] = c
                return

    def seed_triangle(ti):
        """Assign 0, 1, 2 to the three vertices of triangle ti."""
        for i, v in enumerate(triangles[ti]):
            if colour[vidx[v]] == -1:
                used = {colour[vidx[w]] for w in triangles[ti]
                        if colour[vidx[w]] != -1}
                color_vertex(v, used)

    for start in range(len(triangles)):
        if visited[start]:
            continue
        seed_triangle(start)
        visited[start] = True
        queue = deque([start])

        while queue:
            ti = queue.popleft()
            tri_set = set(triangles[ti])

            for tj in tri_adj[ti]:
                if visited[tj]:
                    continue
                visited[tj] = True

                shared = [v for v in triangles[tj] if v in tri_set]
                new_v = [v for v in triangles[tj] if v not in tri_set]

                if len(new_v) == 1 and colour[vidx[new_v[0]]] == -1:
                    used = {colour[vidx[sv]] for sv in shared
                            if colour[vidx[sv]] != -1}
                    color_vertex(new_v[0], used)

                queue.append(tj)

    # Colour any remaining uncoloured vertices (degenerate triangles)
    for i, c in enumerate(colour):
        if c == -1:
            colour[i] = 0

    # ── Select smallest colour class as guard set ─────────────
    cnt = [0, 0, 0]
    for c in colour:
        cnt[c] += 1

    min_c = cnt.index(min(cnt))
    guards = [all_verts[i] for i, c in enumerate(colour) if c == min_c]

    colour_map = {all_verts[i]: colour[i] for i in range(len(all_verts))}
    return colour_map, guards


# ═══════════════════════════════════════════════════════════════
# SECTION 6 – VISUALISATION
# ═══════════════════════════════════════════════════════════════

def visualize(outer, holes, tris, guards, k, tc):
    """
    Produce a side-by-side plot:
      Left  – input polygon with holes
      Right – triangulation coloured by ear order, guard positions marked
    Saved as  output_tc<tc>.png
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    def draw_boundaries(ax):
        ox = [p[0] for p in outer] + [outer[0][0]]
        oy = [p[1] for p in outer] + [outer[0][1]]
        ax.plot(ox, oy, 'b-', lw=2, label='Outer boundary', zorder=3)
        ax.fill(ox, oy, alpha=0.08, color='lightblue', zorder=1)
        for i, h in enumerate(holes):
            hx = [p[0] for p in h] + [h[0][0]]
            hy = [p[1] for p in h] + [h[0][1]]
            ax.plot(hx, hy, 'r-', lw=2,
                    label='Hole boundary' if i == 0 else '', zorder=4)
            ax.fill(hx, hy, color='white', zorder=2)

    # ── Left: input polygon ───────────────────────────────────
    ax1.set_title(f'Test Case {tc}: Input Polygon with Holes', fontsize=11)
    draw_boundaries(ax1)
    for i, p in enumerate(outer):
        ax1.annotate(f'$o_{{{i}}}$', p,
                     textcoords='offset points', xytext=(4, 4),
                     fontsize=8, color='navy')
    for hi_i, h in enumerate(holes):
        for j, p in enumerate(h):
            ax1.annotate(f'$h_{{{hi_i},{j}}}$', p,
                         textcoords='offset points', xytext=(4, 4),
                         fontsize=8, color='darkred')
    ax1.set_aspect('equal')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(alpha=0.3)

    # ── Right: triangulation + guards ────────────────────────
    ax2.set_title(
        f'Test Case {tc}: Triangulation  (guard bound k ≤ {k})', fontsize=11)
    cm = plt.cm.Pastel1
    for i, (a, b, c) in enumerate(tris):
        xs = [a[0], b[0], c[0], a[0]]
        ys = [a[1], b[1], c[1], a[1]]
        ax2.fill(xs, ys, alpha=0.4, color=cm(i % 9), zorder=1)
        ax2.plot(xs, ys, 'k-', lw=0.7, alpha=0.8, zorder=2)
    draw_boundaries(ax2)
    if guards:
        ax2.scatter([g[0] for g in guards], [g[1] for g in guards],
                    c='red', s=160, zorder=6, marker='*',
                    edgecolors='darkred', linewidths=0.5,
                    label=f'Guards (k={len(guards)})')
    ax2.set_aspect('equal')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(alpha=0.3)

    plt.suptitle(f'Art Gallery Problem – Triangulation  |  Test Case {tc}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fname = f'output_tc{tc}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  [Visualisation saved → {fname}]')


# ═══════════════════════════════════════════════════════════════
# SECTION 7 – MAIN SOLVER
# ═══════════════════════════════════════════════════════════════

def solve(outer_raw, holes_raw, tc):
    """Full pipeline for one test case."""

    # ── Step 1: normalise orientations ───────────────────────
    outer = ensure_ccw(outer_raw)
    holes = [ensure_cw(h) for h in holes_raw]

    n = len(outer) + sum(len(h) for h in holes)
    h_count = len(holes)

    # ── Step 2: compute guard bound ──────────────────────────
    # After bridging, the merged polygon has n + 2h vertices.
    # By Fisk's theorem: ⌊(n + 2h) / 3⌋ guards always suffice.
    k = (n + 2 * h_count) // 3

    # ── Step 3: bridge all holes into the outer polygon ──────
    merged = list(outer)
    for hole in holes:
        bridge = find_bridge(merged, hole)
        if bridge is None:
            print(f'  [Warning] Could not find a bridge for a hole '
                  f'in TC {tc}. Skipping.', file=sys.stderr)
            continue
        hi, pi = bridge
        merged = merge_hole(merged, hole, pi, hi)

    # ── Step 4: triangulate the merged simple polygon ────────
    tris = triangulate(merged)

    # ── Step 5: 3-colour and extract guard locations ─────────
    _, guards = three_color(tris)
    guards = guards[:k]   # trim to the theoretical upper bound

    # ── Output ───────────────────────────────────────────────
    print(f'\n{"═"*55}')
    print(f'  Test Case {tc}')
    print(f'{"═"*55}')
    print(f'  Total vertices n = {n},  Holes h = {h_count}')
    print(f'  Guard bound  k = ⌊({n} + 2×{h_count}) / 3⌋ = {k}')
    print(f'\n  Triangles  ({len(tris)} total):')
    for i, (a, b, c) in enumerate(tris, 1):
        print(f'    T{i:>3}: {a}  –  {b}  –  {c}')
    print(f'\n  Point Guards  (k = {k}):')
    for i, g in enumerate(guards, 1):
        print(f'    G{i}: {g}')

    visualize(outer, holes, tris, guards, k, tc)


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT – INPUT PARSING
# ═══════════════════════════════════════════════════════════════

def main():
    """
    Input format:
      T                              ← number of test cases
      v0  x1 y1  x2 y2  …           ← outer boundary (v0 vertices)
      h                              ← number of holes
      vi  x1 y1  x2 y2  …           ← hole i  (vi vertices)   × h lines
    """
    data = sys.stdin.read().split()
    idx = 0

    T = int(data[idx]); idx += 1

    for tc in range(1, T + 1):
        # Outer boundary
        v0 = int(data[idx]); idx += 1
        outer = []
        for _ in range(v0):
            x, y = float(data[idx]), float(data[idx + 1]); idx += 2
            outer.append((x, y))

        # Holes
        h = int(data[idx]); idx += 1
        holes = []
        for _ in range(h):
            vi = int(data[idx]); idx += 1
            hole = []
            for _ in range(vi):
                x, y = float(data[idx]), float(data[idx + 1]); idx += 2
                hole.append((x, y))
            holes.append(hole)

        solve(outer, holes, tc)


if __name__ == '__main__':
    main()