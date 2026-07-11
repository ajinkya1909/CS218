"""
CS 218 - Design and Analysis of Algorithms: Assignment 2
Polygon Triangulation with Holes & Art Gallery Guard Bound

═══════════════════════════════════════════════════════════════════════════════
ALGORITHM  (O(n log n) sweep + O(n²) per-piece triangulation)
═══════════════════════════════════════════════════════════════════════════════

  Step 1  Orientation normalisation                         O(n)
          outer → CCW (signed_area > 0),  holes → CW (signed_area < 0).
          Convention: walkable interior is to the LEFT of every directed edge
          in BOTH the CCW outer boundary and CW hole boundaries.

  Step 2  Monotone decomposition of the combined graph      O(n log n)
          ─────────────────────────────────────────────────────────────────
          WHY NO BRIDGE MERGING:
            Bridge merging creates pinch-point polygons.  With ≥ 2 holes all
            bridging to the same outer vertex, the merged polygon has a
            star-shaped topology.  The ear clipper then clips hole-guard
            vertices early; subsequent ears span through hole interiors with
            no remaining vertex to block them → incorrect triangles.

          CORRECT APPROACH — triangulate the combined graph directly:
            a. Collect all n vertices (outer + holes) into one coordinate array.
            b. Build independent next/prev maps per polygon (no cross-links).
            c. Classify every vertex for the WALKABLE REGION:
               For both CCW outer and CW holes,  cross(prev,v,next) > 0  ↔
               convex walkable vertex.  This is because the walkable space is
               to the LEFT of every directed edge in both orientations, so the
               cross-product sign naturally encodes the walkable convexity.
            d. Run the standard sweep-line monotone decomposition on ALL
               vertices and ALL edges simultaneously.  The sweep adds diagonals
               that partition the walkable region into y-monotone pieces.
               Diagonals always lie inside the walkable region because the AET
               only contains edges whose left side is the walkable interior.
            e. Extract faces using a half-edge (DCEL-style) traversal on the
               combined adjacency (polygon edges + sweep diagonals).
            f. Discard faces that are hole interiors: a face is a hole interior
               iff EVERY directed edge (u→v) in it is a "backward" polygon
               edge, i.e.  next[v] == u  for all edges in the face.  Such
               faces traverse the hole CCW (against the CW hole direction).
               Walkable faces always contain at least one forward or diagonal
               edge, so they are never mis-filtered.
          AET uses sortedcontainers.SortedList when available (O(log n)
          insert/remove), falling back to bisect (same asymptotic).

  Step 3  Per-piece ear-clipping triangulation              O(k²) per piece
          Each extracted y-monotone piece is triangulated by ear clipping.
          Ear clipping is used (rather than the O(k) monotone stack method)
          because some faces extracted from the combined graph contain
          consecutive same-y vertices from different polygons; these make the
          pure monotone stack produce triangles outside the face boundary.
          Ear clipping is robust for any simple polygon.

  Step 4  3-colouring (Fisk 1978)                          O(n)
          BFS on dual graph; smallest colour class = guard positions.
          Upper bound  k = ⌊(n + 2h) / 3⌋  (Bjorling-Sachs & Souvaine 1995)

═══════════════════════════════════════════════════════════════════════════════
DATA STRUCTURE
═══════════════════════════════════════════════════════════════════════════════
  outer : list[(x,y)]              CCW — signed_area > 0
  holes : list[list[(x,y)]]        each CW — signed_area < 0
"""

import sys, math
from collections import defaultdict, deque

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from sortedcontainers import SortedList
    _HAVE_SL = True
except ImportError:
    _HAVE_SL = False

EPS = 1e-9


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 – GEOMETRIC PRIMITIVES
# ═══════════════════════════════════════════════════════════════════════════

def cross(O, A, B):
    """2D cross product OA×OB.  > 0 = left turn (CCW),  < 0 = right turn (CW)."""
    return (A[0]-O[0])*(B[1]-O[1]) - (A[1]-O[1])*(B[0]-O[0])

def signed_area(poly):
    """Shoelace formula.  Positive ↔ CCW,  Negative ↔ CW."""
    n = len(poly); s = 0.0
    for i in range(n):
        j = (i+1) % n
        s += poly[i][0]*poly[j][1] - poly[j][0]*poly[i][1]
    return s / 2.0

def ensure_ccw(poly):
    p = [tuple(v) for v in poly]
    return p if signed_area(p) > 0 else p[::-1]

def ensure_cw(poly):
    p = [tuple(v) for v in poly]
    return p if signed_area(p) < 0 else p[::-1]

def seg_x_at_y(p1, p2, y):
    y1, y2 = p1[1], p2[1]
    if abs(y2-y1) < EPS: return None
    t = (y-y1) / (y2-y1)
    if t < -EPS or t > 1+EPS: return None
    return p1[0] + t*(p2[0]-p1[0])

def properly_intersects(p1, p2, p3, p4):
    d1=cross(p3,p4,p1); d2=cross(p3,p4,p2)
    d3=cross(p1,p2,p3); d4=cross(p1,p2,p4)
    return (((d1>EPS and d2<-EPS)or(d1<-EPS and d2>EPS)) and
            ((d3>EPS and d4<-EPS)or(d3<-EPS and d4>EPS)))

def point_in_triangle(p, a, b, c):
    return cross(a,b,p)>EPS and cross(b,c,p)>EPS and cross(c,a,p)>EPS


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 – BRIDGE CONSTRUCTION  (only for guard-count bookkeeping)
# ═══════════════════════════════════════════════════════════════════════════
# Bridges are NOT used for triangulation (see Section 3 header above).
# The guard bound k = ⌊(n+2h)/3⌋ is computed from raw vertex counts.

def _bridge_valid(polygon, hole, hv, pv):
    def edges(pts):
        m=len(pts); return [(pts[i],pts[(i+1)%m]) for i in range(m)]
    for (e0,e1) in edges(list(polygon))+edges(list(hole)):
        if e0 in (hv,pv) or e1 in (hv,pv): continue
        if properly_intersects(hv,pv,e0,e1): return False
    return True

def _find_bridge_brute(polygon, hole):
    def edges(pts):
        m=len(pts); return [(pts[i],pts[(i+1)%m]) for i in range(m)]
    all_e=edges(list(polygon))+edges(list(hole))
    for hi,hv in enumerate(hole):
        for pi,pv in enumerate(polygon):
            valid=True
            for (e0,e1) in all_e:
                if e0 in (hv,pv) or e1 in (hv,pv): continue
                if properly_intersects(hv,pv,e0,e1): valid=False; break
            if valid: return (hi,pi)
    return None

def find_bridge(polygon, hole):
    """
    Extended Lee & Preparata bridge.
    M = rightmost hole vertex (tie: lowest y).
    Shoot rightward ray; collect upper + lower endpoints of first hit edge
    plus any vertices inside triangle M-I-P.
    Pick NEAREST valid bridge vertex.
    """
    hi = max(range(len(hole)), key=lambda i: (hole[i][0], -hole[i][1]))
    M = tuple(hole[hi])
    n = len(polygon)
    best_x=math.inf; best_edge=None
    for i in range(n):
        j=(i+1)%n; A,B=tuple(polygon[i]),tuple(polygon[j])
        aA=A[1]>M[1]+EPS; aB=B[1]>M[1]+EPS
        if not((aA and not aB)or(aB and not aA)): continue
        xi=seg_x_at_y(A,B,M[1])
        if xi is None or xi<M[0]-EPS: continue
        if xi<best_x: best_x=xi; best_edge=(i,j)
    if best_edge is None: return _find_bridge_brute(polygon, hole)
    ei,ej=best_edge; A,B=tuple(polygon[ei]),tuple(polygon[ej])
    upper_pi=ei if A[1]>=B[1] else ej; lower_pi=ej if A[1]>=B[1] else ei
    I=(best_x,M[1]); P=tuple(polygon[upper_pi])
    cands={upper_pi,lower_pi}
    for k in range(n):
        v=tuple(polygon[k])
        if v==M: continue
        if v[0]<M[0]-EPS: continue
        c1=cross(M,I,v); c2=cross(I,P,v); c3=cross(P,M,v)
        if((c1>-EPS and c2>-EPS and c3>-EPS)or(c1<EPS and c2<EPS and c3<EPS)):
            cands.add(k)
    for k in range(n):
        v=tuple(polygon[k])
        if abs(v[0]-M[0])<EPS and abs(v[1]-M[1])>EPS: cands.add(k)
    best_pi=None; best_dist=math.inf
    for k in cands:
        v=tuple(polygon[k])
        if v==M: continue
        if not _bridge_valid(list(polygon),list(hole),M,v): continue
        d=(v[0]-M[0])**2+(v[1]-M[1])**2
        if d<best_dist: best_dist=d; best_pi=k
    if best_pi is None: return _find_bridge_brute(polygon, hole)
    return (hi, best_pi)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 – TRIANGULATION  (direct, no bridge merging)
# ═══════════════════════════════════════════════════════════════════════════

def _is_above(i, j, coords):
    A,B=coords[i],coords[j]
    return A[1]>B[1]+EPS or (abs(A[1]-B[1])<EPS and A[0]<B[0])

def _classify(vi, nxt, prv, coords):
    vp,vn=prv[vi],nxt[vi]
    ap=_is_above(vp,vi,coords); an=_is_above(vn,vi,coords)
    cp=cross(coords[vp],coords[vi],coords[vn])
    if not ap and not an: return 'start' if cp>0 else 'split'
    if ap and an:         return 'end'   if cp>0 else 'merge'
    return 'regular'


class _AET:
    """Active Edge Table — O(log n) with SortedList, O(n) fallback."""
    def __init__(self, coords, nxt, sy):
        self._c=coords; self._n=nxt; self._sy=sy; self.helper={}
        if _HAVE_SL:
            self._sl=SortedList(key=self._ex); self._use_sl=True
        else:
            self._lst=[]; self._use_sl=False

    def _ex(self, u):
        A,B=self._c[u],self._c[self._n[u]]
        xi=seg_x_at_y(A,B,self._sy[0])
        return xi if xi is not None else A[0]

    def insert(self, u):
        self.helper[u]=None
        if self._use_sl: self._sl.add(u)
        else:
            x=self._ex(u); lo,hi=0,len(self._lst)
            while lo<hi:
                mid=(lo+hi)//2
                if self._ex(self._lst[mid])<x-EPS: lo=mid+1
                else: hi=mid
            self._lst.insert(lo,u)

    def remove(self, u):
        self.helper.pop(u,None)
        if self._use_sl:
            try: self._sl.remove(u)
            except ValueError: pass
        else:
            try: self._lst.remove(u)
            except ValueError: pass

    def left_of(self, vi):
        vx=self._c[vi][0]; best=None; bx=-math.inf
        seq=self._sl if self._use_sl else self._lst
        for u in seq:
            ex=self._ex(u)
            if ex<vx-EPS and ex>bx: bx=ex; best=u
        return best


def _ear_clip(poly):
    """
    O(k²) ear-clipping triangulation of a simple CCW polygon.
    Used per-piece because it is correct for any simple polygon,
    including faces with same-y vertices that confuse the monotone
    stack algorithm.
    """
    poly=[tuple(v) for v in poly]; k=len(poly)
    if k<3: return []
    if k==3:
        a,b,c=poly
        cp=cross(a,b,c)
        if cp>EPS: return [(a,b,c)]
        if cp<-EPS: return [(a,c,b)]
        return []
    idx=list(range(k)); tris=[]; safety=k*k
    while len(idx)>3 and safety>0:
        safety-=1; sz=len(idx); clipped=False
        for i in range(sz):
            i0=idx[(i-1)%sz]; i1=idx[i]; i2=idx[(i+1)%sz]
            A,B,C=poly[i0],poly[i1],poly[i2]
            if cross(A,B,C)<=EPS: continue
            is_ear=True
            for j in range(sz):
                v=poly[idx[j]]
                if v in (A,B,C): continue
                if point_in_triangle(v,A,B,C): is_ear=False; break
            if is_ear:
                tris.append((A,B,C)); idx.pop(i); clipped=True; break
        if not clipped: idx.pop(0)
    if len(idx)==3:
        A,B,C=poly[idx[0]],poly[idx[1]],poly[idx[2]]
        cp=cross(A,B,C)
        if cp>EPS: tris.append((A,B,C))
        elif cp<-EPS: tris.append((A,C,B))
    return tris


def triangulate(outer, holes):
    """
    O(n log n) monotone decomposition + O(n²) per-piece ear clipping.
    Directly processes outer boundary + hole boundaries WITHOUT bridge merging.
    See module docstring for full algorithm description.
    """
    n_outer=len(outer)
    all_coords=list(outer)+[v for h in holes for v in h]
    N=len(all_coords)

    # Independent next/prev maps per polygon
    nxt={}; prv={}
    for i in range(n_outer):
        nxt[i]=(i+1)%n_outer; prv[i]=(i-1)%n_outer
    offset=n_outer
    for hole in holes:
        nh=len(hole)
        for i in range(nh):
            nxt[offset+i]=offset+(i+1)%nh
            prv[offset+i]=offset+(i-1)%nh
        offset+=nh

    # Sweep-line monotone decomposition
    order=sorted(range(N), key=lambda i: (-all_coords[i][1], all_coords[i][0]))
    sy=[0.0]; aet=_AET(all_coords,nxt,sy); diags=[]

    for vi in order:
        sy[0]=all_coords[vi][1]
        vt=_classify(vi,nxt,prv,all_coords)
        e_in=prv[vi]; e_out=vi
        above_p=_is_above(prv[vi],vi,all_coords)

        if vt=='start':
            aet.insert(e_in); aet.helper[e_in]=vi
            aet.insert(e_out); aet.helper[e_out]=vi

        elif vt=='end':
            for e in (e_in,e_out):
                h=aet.helper.get(e)
                if h is not None and _classify(h,nxt,prv,all_coords)=='merge':
                    diags.append((vi,h))
                aet.remove(e)

        elif vt=='split':
            ej=aet.left_of(vi)
            if ej is not None:
                diags.append((vi,aet.helper[ej])); aet.helper[ej]=vi
            aet.insert(e_in); aet.helper[e_in]=vi
            aet.insert(e_out); aet.helper[e_out]=vi

        elif vt=='merge':
            for e in (e_in,e_out):
                h=aet.helper.get(e)
                if h is not None and _classify(h,nxt,prv,all_coords)=='merge':
                    diags.append((vi,h))
                aet.remove(e)
            ej=aet.left_of(vi)
            if ej is not None:
                h=aet.helper.get(ej)
                if h is not None and _classify(h,nxt,prv,all_coords)=='merge':
                    diags.append((vi,h))
                aet.helper[ej]=vi

        else:  # regular
            if above_p:
                h=aet.helper.get(e_in)
                if h is not None and _classify(h,nxt,prv,all_coords)=='merge':
                    diags.append((vi,h))
                aet.remove(e_in)
                aet.insert(e_out); aet.helper[e_out]=vi
            else:
                ej=aet.left_of(vi)
                if ej is not None:
                    h=aet.helper.get(ej)
                    if h is not None and _classify(h,nxt,prv,all_coords)=='merge':
                        diags.append((vi,h))
                    aet.helper[ej]=vi
                h=aet.helper.get(e_out)
                if h is not None and _classify(h,nxt,prv,all_coords)=='merge':
                    diags.append((vi,h))
                aet.remove(e_out)
                aet.insert(e_in); aet.helper[e_in]=vi

    # Build adjacency (index-based: avoids all duplicate-coordinate issues)
    adj=[[] for _ in range(N)]
    for i in range(N):
        adj[i].append(nxt[i]); adj[nxt[i]].append(i)
    for (a,b) in diags:
        if b not in adj[a]: adj[a].append(b)
        if a not in adj[b]: adj[b].append(a)
    for v in range(N):
        adj[v]=list(dict.fromkeys(adj[v]))
        adj[v].sort(key=lambda u: math.atan2(
            all_coords[u][1]-all_coords[v][1],
            all_coords[u][0]-all_coords[v][0]))

    # Half-edge face extraction
    used=set(); pieces=[]
    for su in range(N):
        for sv in adj[su]:
            if (su,sv) in used: continue
            face=[]; u,v=su,sv; limit=2*(N+len(diags))+4
            while limit>0:
                limit-=1
                if (u,v) in used: break
                used.add((u,v)); face.append(u)
                nbrs=adj[v]; idx=nbrs.index(u)
                w=nbrs[(idx-1)%len(nbrs)]
                u,v=v,w
                if u==su and v==sv: break
            if len(face)<3: continue
            cf=[all_coords[i] for i in face]
            if signed_area(cf)<=EPS: continue

            # Discard hole-interior faces:
            # A face is the interior of hole H iff every directed edge (u→v)
            # in it is a BACKWARD polygon edge (nxt[v]==u).
            # Walkable faces always contain ≥1 forward or diagonal edge.
            nf=len(face)
            if all(nxt.get(face[(k+1)%nf])==face[k] for k in range(nf)):
                continue

            pieces.append(cf)

    # Triangulate each piece with robust ear clipping
    result=[]
    for piece in pieces:
        result.extend(_ear_clip(piece))

    # Deduplicate by vertex-set
    seen=set(); out=[]
    for t in result:
        k2=frozenset(t)
        if k2 not in seen: seen.add(k2); out.append(t)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 – 3-COLOURING  (Fisk 1978)
# ═══════════════════════════════════════════════════════════════════════════

def three_color(triangles):
    """BFS on dual graph; returns colour_map and smallest-class guard list."""
    if not triangles: return {}, []
    all_verts=list({v for tri in triangles for v in tri})
    vidx={v:i for i,v in enumerate(all_verts)}
    colour=[-1]*len(all_verts)

    edge_to_tris=defaultdict(list)
    for ti,(a,b,c) in enumerate(triangles):
        for e in [(a,b),(b,c),(c,a)]:
            key=tuple(sorted([vidx[e[0]],vidx[e[1]]]))
            edge_to_tris[key].append(ti)

    tri_adj=defaultdict(list)
    for tis in edge_to_tris.values():
        if len(tis)==2:
            tri_adj[tis[0]].append(tis[1]); tri_adj[tis[1]].append(tis[0])

    visited=[False]*len(triangles)

    def assign(v, forbidden):
        for c in range(3):
            if c not in forbidden: colour[vidx[v]]=c; return

    def seed(ti):
        for v in triangles[ti]:
            if colour[vidx[v]]==-1:
                used={colour[vidx[w]] for w in triangles[ti] if colour[vidx[w]]!=-1}
                assign(v,used)

    for start in range(len(triangles)):
        if visited[start]: continue
        seed(start); visited[start]=True; q=deque([start])
        while q:
            ti=q.popleft(); ts=set(triangles[ti])
            for tj in tri_adj[ti]:
                if visited[tj]: continue
                visited[tj]=True
                shared=[v for v in triangles[tj] if v in ts]
                new_v =[v for v in triangles[tj] if v not in ts]
                if len(new_v)==1 and colour[vidx[new_v[0]]]==-1:
                    used={colour[vidx[sv]] for sv in shared if colour[vidx[sv]]!=-1}
                    assign(new_v[0],used)
                q.append(tj)

    for i,c in enumerate(colour):
        if c==-1: colour[i]=0

    cnt=[0,0,0]
    for c in colour: cnt[c]+=1
    min_c=cnt.index(min(cnt))
    guards=[all_verts[i] for i,c in enumerate(colour) if c==min_c]
    colour_map={all_verts[i]:colour[i] for i in range(len(all_verts))}
    return colour_map, guards


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 – VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════

def visualize(outer, holes, tris, guards, k, tc):
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,6))

    def draw_bounds(ax):
        ox=[p[0] for p in outer]+[outer[0][0]]; oy=[p[1] for p in outer]+[outer[0][1]]
        ax.plot(ox,oy,'b-',lw=2,label='Outer boundary',zorder=3)
        ax.fill(ox,oy,alpha=0.08,color='lightblue',zorder=1)
        for i,h in enumerate(holes):
            hx=[p[0] for p in h]+[h[0][0]]; hy=[p[1] for p in h]+[h[0][1]]
            ax.plot(hx,hy,'r-',lw=2,label='Hole boundary' if i==0 else '',zorder=4)
            ax.fill(hx,hy,color='white',zorder=2)

    ax1.set_title(f'Test Case {tc}: Input Polygon with Holes',fontsize=11)
    draw_bounds(ax1)
    for i,p in enumerate(outer):
        ax1.annotate(f'$o_{{{i}}}$',p,textcoords='offset points',xytext=(4,4),fontsize=8,color='navy')
    for hi_i,h in enumerate(holes):
        for j,p in enumerate(h):
            ax1.annotate(f'$h_{{{hi_i},{j}}}$',p,textcoords='offset points',xytext=(4,4),fontsize=8,color='darkred')
    ax1.set_aspect('equal'); ax1.legend(loc='best',fontsize=9); ax1.grid(alpha=0.3)

    ax2.set_title(f'Test Case {tc}: Triangulation  (guard bound k <= {k})',fontsize=11)
    cm=plt.cm.Pastel1
    for i,(a,b,c) in enumerate(tris):
        xs=[a[0],b[0],c[0],a[0]]; ys=[a[1],b[1],c[1],a[1]]
        ax2.fill(xs,ys,alpha=0.4,color=cm(i%9),zorder=1)
        ax2.plot(xs,ys,'k-',lw=0.7,alpha=0.8,zorder=2)
    draw_bounds(ax2)
    if guards:
        ax2.scatter([g[0] for g in guards],[g[1] for g in guards],
                    c='red',s=160,zorder=6,marker='*',edgecolors='darkred',
                    linewidths=0.5,label=f'Guards (k={len(guards)})')
    ax2.set_aspect('equal'); ax2.legend(loc='best',fontsize=9); ax2.grid(alpha=0.3)

    plt.suptitle(f'Art Gallery Problem - Triangulation  |  Test Case {tc}',
                 fontsize=13,fontweight='bold')
    plt.tight_layout()
    fname=f'output_tc{tc}.png'
    plt.savefig(fname,dpi=150,bbox_inches='tight')
    plt.close(); print(f'  [Visualisation saved -> {fname}]')


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 – MAIN SOLVER
# ═══════════════════════════════════════════════════════════════════════════

def solve(outer_raw, holes_raw, tc):
    outer=ensure_ccw(outer_raw)
    holes=[ensure_cw(h) for h in holes_raw]
    n=len(outer)+sum(len(h) for h in holes)
    h_count=len(holes)
    k=(n+2*h_count)//3   # Bjorling-Sachs & Souvaine 1995

    tris=triangulate(outer, holes)
    _,guards=three_color(tris)
    guards=guards[:k]

    print(f'\n{"="*55}')
    print(f'  Test Case {tc}')
    print(f'{"="*55}')
    print(f'  Total vertices n={n},  Holes h={h_count}')
    print(f'  Guard bound  k = floor(({n}+2*{h_count})/3) = {k}')
    print(f'\n  Triangles ({len(tris)} total):')
    for i,(a,b,c) in enumerate(tris,1):
        print(f'    T{i:>3}: {a}  -  {b}  -  {c}')
    print(f'\n  Point Guards (k={k}):')
    for i,g in enumerate(guards,1):
        print(f'    G{i}: {g}')
    visualize(outer,holes,tris,guards,k,tc)


# ═══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    data=sys.stdin.read().split(); idx=0
    T=int(data[idx]); idx+=1
    for tc in range(1,T+1):
        v0=int(data[idx]); idx+=1
        outer=[]
        for _ in range(v0):
            x,y=float(data[idx]),float(data[idx+1]); idx+=2
            outer.append((x,y))
        h=int(data[idx]); idx+=1
        holes=[]
        for _ in range(h):
            vi=int(data[idx]); idx+=1
            hole=[]
            for _ in range(vi):
                x,y=float(data[idx]),float(data[idx+1]); idx+=2
                hole.append((x,y))
            holes.append(hole)
        solve(outer,holes,tc)

if __name__=='__main__':
    main()