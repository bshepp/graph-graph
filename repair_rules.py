"""
Wave 12: can a rule with no memory do what `disloc`'s credit does?

`disloc` keeps the plane by pairing every degree-7 cone point with a degree-5
point, but its credit is a conservation law written into the rule by hand. Two
variants of `relief` are tested here that keep no record of past events; each
reads only the present degrees near the node that acts (`sheet_growth.py`):

  bind   compensate: a boundary node at degree 5 closes early while one of its
         closed neighbours is a degree-7 node with no closed degree-5 neighbour
         (`bind1`: the same, reading its own neighbours only; `bindc`: the 7
         counts as unpaired while its cluster of touching 5s and 7s holds
         more 7s than 5s)
  zip    remove: a boundary node that has reached degree 7 closes by merging
         its two link ends into one node instead of joining them, when the
         merged node would have degree at most 7. Two adjacent capped boundary
         nodes are what one lattice site filled twice looks like; the merge
         undoes the double filling, and the node closes at degree 6.

Every count is tracked exactly, event by event, without touching the random
stream. Nothing here uses a coordinate.

Pre-registration: docs/superpowers/specs/2026-12-18-wave12-preregistration.md

Usage:
    python repair_rules.py --validate
    python repair_rules.py --pilot zip:0.5:1:65536:0 bind:0.5:1:65536:0 \
        [--seed 9000] [--seeds 4] [--jobs 8]         (never registered)
    python repair_rules.py --scan [--jobs 32] [--resume CSV]
    python repair_rules.py --read results/repair_rules_w12_TIMESTAMP.csv
"""

import argparse
import csv
import math
import multiprocessing as mp
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse.csgraph import dijkstra

from boundary_law import grid, headroom_gb, law_ratios
from sheet_growth import _closable, compact, grow_sheet, to_csr

CAP = 6
BASE = 2 ** 14                 # where the flat coefficient b0 is read
ZIPS = ('zip', 'zipbind')

# (variant, beta, seed, n_max, rate, stop_first). With stop_first = 1 a growth
# stops at its first failure: a dead pair, or for a zip variant a cone point.
Spec = Tuple[str, float, int, int, float, int]

# Registered growths (frozen by the pre-registration)
SEEDS_FLAT = range(1300, 1308)
SEEDS_HAZARD = range(1400, 1432)
W12_FLAT: List[Spec] = (
    [('zip', 0.75, s, 2 ** 22, 1.0, 0) for s in SEEDS_FLAT] +
    [('zip', b, s, 2 ** 20, 1.0, 0) for b in (0.5, 1.0) for s in SEEDS_FLAT] +
    [(v, b, s, 2 ** 20, 1.0, 0) for v in ('bind', 'bindc', 'disloc')
     for b in (0.5, 0.75, 1.0) for s in SEEDS_FLAT] +
    [('relief', b, s, 2 ** 20, 1.0, 0) for b in (0.75, 1.0) for s in SEEDS_FLAT] +
    [('bind1', 0.5, s, 2 ** 16, 1.0, 0) for s in SEEDS_FLAT])
W12_HAZARD: List[Spec] = [
    ('zip', b, s, cap, 1.0, 1)
    for b, cap in ((0.3125, 2 ** 19), (0.375, 2 ** 19), (0.4375, 2 ** 20), (0.5, 2 ** 20),
                   (0.5625, 2 ** 21), (0.625, 2 ** 21))
    for s in SEEDS_HAZARD]


class Tracker:
    """Exact running counts: live nodes N, boundary edges B, closed degree-5 and
    degree-7 nodes, merges, and the integrals of the net cone count n."""

    def __init__(self, marks: Sequence[int]):
        self.marks = list(marks)
        self.next = 0
        self.N, self.B = 3, 3
        self.seven = self.five = self.zips = 0
        self.int_n = 0             # integral of n dN
        self.int_q = 0.0           # integral of n / B dN
        self.rows: List[Tuple] = []

    def __call__(self, kind: str, nodes: Tuple[int, ...], adj) -> bool:
        net = self.seven - self.five
        if kind == 'attach':
            self.int_n += net
            self.int_q += net / self.B
            self.N += 1
            self.B += 1
            if self.next < len(self.marks) and self.N == self.marks[self.next]:
                self.next += 1
                self.rows.append((self.N, self.B, self.five, self.seven, self.int_n,
                                  self.int_q, self.zips))
        elif kind == 'zip':            # one node fewer, two boundary edges fewer
            self.int_n -= net
            self.int_q -= net / self.B
            self.N -= 1
            self.B -= 2
            self.zips += 1
        else:
            self.B -= 1
            d = len(adj[nodes[0]])
            if d == CAP + 1:
                self.seven += 1
            elif d == CAP - 1:
                self.five += 1
        return False


def dead_pair(adj, nodes: Tuple[int, ...]) -> bool:
    """Has this closure or merge left two neighbouring boundary nodes both at
    degree 7? Each then blocks the other's closure, and nothing can change
    either again: a dead corner of the `relief` family (found in `disloc`,
    wave 11). Only the nodes that just gained an edge need checking."""
    for y in nodes[1:]:
        if len(adj[y]) >= CAP + 1:
            for z in adj[y]:
                if len(adj[z]) >= CAP + 1 and len(adj[y] & adj[z]) == 1:
                    return True
    return False


def audit_graph(adj) -> Dict[str, int]:
    """Counts read from the finished graph: boundary edges, closed 5s and 7s, and
    whether it is a triangulated disc (Euler characteristic 1, every edge in one
    or two triangles, sum over the boundary of (4 - degree) = 6 + 7s - 5s)."""
    n = len(adj)
    on_b = np.zeros(n, dtype=bool)
    b = tri = bad = 0
    for u in range(n):
        for v in adj[u]:
            if u < v:
                t = len(adj[u] & adj[v])
                tri += t
                if t == 1:
                    on_b[u] = on_b[v] = True
                    b += 1
                elif t != 2:
                    bad += 1
    deg = np.fromiter((len(s) for s in adj), dtype=np.int64, count=n)
    i5 = int((~on_b & (deg == CAP - 1)).sum())
    i7 = int((~on_b & (deg == CAP + 1)).sum())
    other = int((~on_b & ((deg < CAP - 1) | (deg > CAP + 1))).sum())
    edges = int(deg.sum()) // 2
    orphans = pending = 0              # closed 7s with no closed 5 beside them
    for x in np.nonzero(~on_b & (deg == CAP + 1))[0].tolist():
        if not any(deg[y] == CAP - 1 and not on_b[y] for y in adj[x]):
            if any(on_b[y] for y in adj[x]):
                pending += 1           # a neighbour is still on the boundary
            else:
                orphans += 1           # every neighbour has closed: unpaired for good
    capped = np.nonzero(on_b & (deg >= CAP))[0].tolist()
    dead = sum(1 for x in capped if _closable(adj, x, CAP, CAP + 1) is None)
    pairs = sum(1 for x in capped if len(adj[x]) >= CAP + 1 for z in adj[x]
                if z > x and len(adj[z]) >= CAP + 1 and len(adj[x] & adj[z]) == 1)
    disc = (n - edges + tri // 3 == 1 and bad == 0 and other == 0
            and int((4 - deg[on_b]).sum()) == 6 + i7 - i5)
    return {'B': b, 'i5': i5, 'i7': i7, 'disc': int(disc), 'dead': dead, 'pairs': pairs,
            'orphans': orphans, 'pending': pending, 'max_deg': int(deg.max())}


def grow_one(spec: Spec) -> Dict:
    """Grow one sheet with exact tracking and check the tracking against the graph."""
    variant, beta, seed, n_max, rate, stop_first = spec
    random.seed(seed)
    np.random.seed(seed)
    zipv = variant in ZIPS
    tr = Tracker(grid(n_max))
    fail = {'N': -1, 'kind': '', 'dead': -1}
    falls: List[str] = []
    ecc: List[Tuple[int, float]] = []

    def on_event(kind, nodes, adj):
        tr(kind, nodes, adj)
        if kind == 'attach':           # an attachment never raises a node past the cap
            return False
        dead = fail['dead'] < 0 and dead_pair(adj, nodes)
        if dead:
            fail['dead'] = tr.N
        cone = zipv and kind == 'close' and len(adj[nodes[0]]) == CAP + 1
        if cone and len(falls) < 40:   # the merge was refused: link-end degrees before it
            falls.append(f"{tr.N}:{len(adj[nodes[1]]) - 1}+{len(adj[nodes[2]]) - 1}")
        if fail['N'] < 0 and (cone or dead):
            fail['N'], fail['kind'] = tr.N, ('cone' if cone else 'dead')
        return bool(stop_first and fail['N'] >= 0)

    def on_ck(n, adj):
        d0 = dijkstra(to_csr(compact(adj)), indices=0, unweighted=True)
        ecc.append((n, float(d0[np.isfinite(d0)].max())))

    t0 = time.time()
    raw = grow_sheet(n_max, CAP, beta, seed, checkpoints=[2 ** k for k in range(12, 40)],
                     on_checkpoint=on_ck, on_event=on_event, variant=variant, rate=rate)
    adj = compact(raw)
    g = audit_graph(adj)
    stopped = int(bool(stop_first) and fail['N'] >= 0)
    return {'variant': variant, 'beta': beta, 'seed': seed, 'n_max': n_max, 'rate': rate,
            'stop_first': stop_first, 'n_end': len(adj), 'stopped': stopped,
            'stalled': int(len(adj) < n_max and not stopped),
            'valid': int(g['disc'] and (tr.N, tr.B, tr.five, tr.seven) ==
                         (len(adj), g['B'], g['i5'], g['i7'])
                         and (g['pairs'] > 0) == (fail['dead'] >= 0)),
            'B_end': g['B'], 'i5': g['i5'], 'i7': g['i7'], 'zips': tr.zips,
            'first_fail': fail['N'], 'fail_kind': fail['kind'], 'first_dead': fail['dead'],
            'dead_end': g['dead'], 'pairs_end': g['pairs'], 'max_deg': g['max_deg'],
            'orphans': g['orphans'], 'pending': g['pending'],
            'ecc': ' '.join(f"{n}:{e:.0f}" for n, e in ecc),
            'falls': ' '.join(falls),
            'track': ' '.join(f"{N}:{B}/{f}/{s}/{i}/{q:.6f}/{z}"
                              for N, B, f, s, i, q, z in tr.rows),
            'seconds': round(time.time() - t0)}


def parse_track(s: str) -> Dict[int, Tuple[float, ...]]:
    """N -> (B, closed 5s, closed 7s, integral of n dN, integral of n/B dN, merges)."""
    return {int(t.split(':')[0]): tuple(float(x) for x in t.split(':')[1].split('/'))
            for t in s.split()}


def flat_reading(r: Dict, t: Dict, size: int) -> Tuple[str, float]:
    """The per-growth reading of waves 6, 9 and 10 at `size` (a power of two):
    B/sqrt(N) there over its value four octaves earlier, and the exponent of the
    centre's eccentricity over the last octave."""
    ecc = {int(x.split(':')[0]): float(x.split(':')[1]) for x in r['ecc'].split()}
    if size not in t or size // 16 not in t or size not in ecc or size // 2 not in ecc:
        return 'short', float('nan')
    ratio = (t[size][0] / math.sqrt(size)) / (t[size // 16][0] / math.sqrt(size // 16))
    e = math.log(ecc[size] / ecc[size // 2]) / math.log(2)
    if 0.85 <= ratio <= 1.15 and 0.40 <= e <= 0.60:
        return 'flat', ratio
    if ratio > 1.3 or e < 0.35:
        return 'crossed', ratio
    return 'neither', ratio


def leftover_scaling(t: Dict, hi: int) -> Tuple[float, float]:
    """Late over early value of the leftover per node and per boundary edge, each
    averaged over the growth: early is [hi/16, hi/4], late is [hi/4, hi]. A
    leftover proportional to the area gives (1, 2); to the boundary, (0.5, 1)."""
    def per_node(lo, up):
        return 2 * (t[up][3] - t[lo][3]) / (up * up - lo * lo)

    def per_edge(lo, up):
        return (t[up][4] - t[lo][4]) / (up - lo)
    a, b, c = hi // 16, hi // 4, hi
    en, ee = per_node(a, b), per_edge(a, b)
    return (per_node(b, c) / en if en > 0 else float('nan'),
            per_edge(b, c) / ee if ee > 0 else float('nan'))


def hazard(rows: List[Dict]) -> Dict[str, float]:
    """Constant-hazard estimate from growths stopped at their first failure (or
    censored at n_max): failures per node grown, with an exact Poisson interval."""
    from scipy.stats import chi2
    d = sum(r['stopped'] for r in rows)
    exposure = sum(r['n_end'] for r in rows)
    zips = sum(r['zips'] for r in rows)
    lo = chi2.ppf(0.025, 2 * d) / 2 if d else 0.0
    hi = chi2.ppf(0.975, 2 * d + 2) / 2
    return {'d': d, 'exposure': exposure, 'h': d / exposure, 'h_lo': lo / exposure,
            'h_hi': hi / exposure, 'z': zips / exposure,
            'cone': sum(r['fail_kind'] == 'cone' for r in rows),
            'dead': sum(r['fail_kind'] == 'dead' for r in rows)}


def slope_fit(betas: Sequence[float], counts: Sequence[float],
              exposure: Sequence[float]) -> Tuple[float, float]:
    """Poisson regression of counts on beta with log exposure as offset:
    ln(rate) = a + s beta. Returns (s, its standard error, a)."""
    x = np.asarray(betas, float)
    y = np.asarray(counts, float)
    off = np.log(np.asarray(exposure, float))
    X = np.column_stack([np.ones_like(x), x])
    w = np.array([math.log(max(y.sum(), 0.5) / np.exp(off).sum()), 0.0])
    for _ in range(100):
        mu = np.exp(X @ w + off)
        H = X.T @ (X * mu[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    mu = np.exp(X @ w + off)
    cov = np.linalg.inv(X.T @ (X * mu[:, None]))
    return float(w[1]), float(math.sqrt(cov[1, 1])), float(w[0])


def weibull_shape(rows: List[Dict]) -> float:
    """Maximum-likelihood Weibull shape of the size at first failure, growths that
    reached their cap counted as censored. 1 is a constant hazard per node."""
    t = np.array([r['n_end'] for r in rows], float)
    f = np.array([r['stopped'] for r in rows], bool)
    if f.sum() < 5:
        return float('nan')
    lt = np.log(t / t.max())

    def g(k):
        w = np.exp(k * lt)
        return (w * lt).sum() / w.sum() - 1 / k - lt[f].mean()
    lo, hi = 0.05, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def read(rows: List[Dict]) -> None:
    """Wave 12 frozen readings (see the pre-registration)."""
    rows = sorted(rows, key=lambda r: (r['stop_first'], r['variant'], r['beta'], r['rate'],
                                       r['seed']))
    main = [r for r in rows if r['variant'] != 'bind1']      # bind1 is read in W12-d
    good = [r for r in main if r['valid'] and not r['stalled']]
    print(f"gate 1 (no stall, a disc, tracked counts equal the graph's): "
          f"{len(good)}/{len(main)} -> {'PASS' if len(good) == len(main) else 'FAIL'}")
    for r in main:
        if not (r['valid'] and not r['stalled']):
            print(f"  unread: {r['variant']} beta {r['beta']} seed {r['seed']} "
                  f"(valid {r['valid']}, stalled {r['stalled']}, N {r['n_end']})")
    cells: Dict[Tuple, List[Dict]] = {}
    for r in good:
        cells.setdefault((r['stop_first'], r['variant'], r['beta'], r['rate'], r['n_max']),
                         []).append(r)

    def name(v, b, rate):
        return f"{v} beta {b}{'' if rate == 1 else f' rate {rate:g}'}"

    print("\nW12-a flat or crossed (ratio = B/sqrt(N) over its value four octaves earlier)")
    control = None
    for key, rs in cells.items():
        stop, v, b, rate, n_max = key
        if stop:
            continue
        ts = [parse_track(r['track']) for r in rs]
        for size in sorted({min(n_max, 2 ** 20), n_max}):
            fr = [flat_reading(r, t, size) for r, t in zip(rs, ts)]
            k = [f[0] for f in fr]
            nf, nc = k.count('flat'), k.count('crossed')
            need = math.ceil(0.75 * len(rs))
            verdict = 'FLAT' if nf >= need else 'CROSSED' if nc >= need else 'UNDECIDED'
            if (v, b, size) == ('relief', 1.0, 2 ** 20):
                control = verdict
            net = np.array([t[size][2] - t[size][1] for t in ts])
            ratio = np.array([f[1] for f in fr])
            print(f"  {name(v, b, rate)} at N = {size} (n = {len(rs)}): flat {nf} / neither "
                  f"{k.count('neither')} / crossed {nc} -> {verdict}; ratio "
                  f"{np.nanmean(ratio):.3f} [{np.nanmin(ratio):.3f}, {np.nanmax(ratio):.3f}]; "
                  f"7s {np.mean([t[size][2] for t in ts]):.1f}, net {net.mean():.1f} "
                  f"[{net.min():.0f}, {net.max():.0f}]; merges "
                  f"{np.mean([t[size][5] for t in ts]):.0f}")
        print(f"      to the end: growths with a dead pair "
              f"{sum(r['first_dead'] >= 0 for r in rs)}/{len(rs)}, blocked nodes at the end "
              f"{sum(r['dead_end'] for r in rs)}")

    print(f"  gate 2 (relief beta 1.0 reads CROSSED at 2^20): {control}"
          f"{'' if control == 'CROSSED' else ' -> W12-a is UNREAD'}")

    print("\nW12-b what stays unpaired, and how it scales with size")
    leak: Dict[str, List[Tuple]] = {}
    for key, rs in cells.items():
        stop, v, b, rate, n_max = key
        if stop or v not in ('bind', 'bindc', 'disloc'):
            continue
        ts = [parse_track(r['track']) for r in rs]
        i7 = sum(r['i7'] for r in rs)
        frac = sum(r['i7'] - r['i5'] for r in rs) / i7 if i7 else float('nan')
        sc = np.array([leftover_scaling(t, n_max) for t in ts])
        ok = np.isfinite(sc).all(axis=1)
        if ok.sum() < math.ceil(0.75 * len(rs)):
            pn = pe = float('nan')
            verdict = 'UNREAD'
        else:
            pn, pe = float(sc[ok, 0].mean()), float(sc[ok, 1].mean())
            if abs(math.log(pn)) < abs(math.log(pe)):
                verdict = 'AREA' if 0.7 <= pn <= 1.4 else 'NEITHER'
            else:
                verdict = 'BOUNDARY' if 0.7 <= pe <= 1.4 else 'NEITHER'
        line = (f"  {name(v, b, rate)}: net unpaired {frac:.4f} of {i7} cones; late / early "
                f"per node {pn:.2f}, per boundary edge {pe:.2f} -> {verdict}")
        if v in ('bind', 'bindc'):
            orphans = sum(r['orphans'] for r in rs)
            settled = i7 - sum(r['pending'] for r in rs)
            leak.setdefault(v, []).append((b, orphans, settled))
            line += (f"; unpaired for good {orphans} of {settled} settled cones "
                     f"({orphans / settled:.4f})")
        print(line)
    for v, pts in leak.items():
        use = [x for x in sorted(pts) if x[1] >= 5]
        if len({x[0] for x in use}) < 2:
            print(f"  {v}: fewer than two betas with five cones unpaired for good; no slope")
            continue
        sl, el, _ = slope_fit([x[0] for x in use], [x[1] for x in use], [x[2] for x in use])
        print(f"  {v}: slope of ln(fraction unpaired for good) on beta {sl:.2f} +- {el:.2f} "
              f"over beta {use[0][0]}-{use[-1][0]} -> "
              f"{'FALLS WITH BETA' if sl + 2 * el < 0 else 'NO TREND' if abs(sl) <= 2 * el else 'RISES'}")

    print("\nW12-c first failure of zip: failures per node grown")
    fit: Dict[str, List[Tuple]] = {}
    for key, rs in cells.items():
        stop, v, b, rate, n_max = key
        if not stop:
            continue
        hz = hazard(rs)
        fit.setdefault(v, []).append((b, hz))
        print(f"  {v} beta {b} (n = {len(rs)}, cap {n_max}): {hz['d']} failed ({hz['cone']} "
              f"cone, {hz['dead']} dead pair), {hz['exposure']:.3g} nodes grown; hazard "
              f"{hz['h']:.3e} [{hz['h_lo']:.2e}, {hz['h_hi']:.2e}]; merges per node "
              f"{hz['z']:.3e}; failures per merge "
              f"{hz['d'] / max(1, hz['z'] * hz['exposure']):.2e}; Weibull shape "
              f"{weibull_shape(rs):.2f}")
    for v, pts in fit.items():
        pts = sorted(pts)
        use = [(b, hz) for b, hz in pts if hz['d'] >= 5]
        cones = sum(hz['cone'] for _, hz in pts)
        fails = sum(hz['d'] for _, hz in pts)
        print(f"  {v}: {cones}/{fails} first failures are cones (refused merges)")
        if len(use) < 3:
            print(f"  {v}: fewer than three betas with five failures; no slope")
            continue
        bs = [b for b, _ in use]
        ex = [hz['exposure'] for _, hz in use]
        sh, eh, ah = slope_fit(bs, [hz['d'] for _, hz in use], ex)
        sz, ez, _ = slope_fit(bs, [hz['z'] * hz['exposure'] for _, hz in use], ex)
        order = sh / sz
        print(f"  {v}: slope of ln(hazard) on beta {sh:.2f} +- {eh:.2f} over beta "
              f"{bs[0]}-{bs[-1]}; of ln(merges per node) {sz:.2f} +- {ez:.2f}; ratio "
              f"{order:.2f} -> "
              f"{'HIGHER ORDER' if order > 2.5 else 'SECOND ORDER' if order > 1.5 else 'FIRST ORDER'}")
        print("  " + v + ": extrapolated size at which one failure is expected (not observed): "
              + ", ".join(f"beta {b:g}: 2^{-(ah + sh * b) / math.log(2):.1f}"
                          for b in (0.75, 1.0, 1.5, 2.0)))

    short = [r for r in rows if r['variant'] == 'bind1']
    if short:
        print("\nW12-d bind1 (reads one hop): does it over-pair?")
        over = [r for r in short if r['i5'] > 1.1 * r['i7']]
        print(f"  5s exceed 7s by more than 10% in {len(over)}/{len(short)} -> "
              f"{'OVER-PAIRS' if len(over) >= math.ceil(0.75 * len(short)) else 'DOES NOT OVER-PAIR'}"
              f"; 5s per 7 overall "
              f"{sum(r['i5'] for r in short) / max(1, sum(r['i7'] for r in short)):.2f}; closed "
              f"up (stalled below the cap) {sum(r['stalled'] for r in short)}/{len(short)}; "
              f"sizes reached {sorted(r['n_end'] for r in short)}; not a disc "
              f"{sum(1 - r['valid'] for r in short)}")

    print("\nDescriptive: the wave 11 history law at the final size (observed / predicted)")
    for key, rs in cells.items():
        stop, v, b, rate, n_max = key
        if stop:
            continue
        ts = [{N: x[:5] for N, x in parse_track(r['track']).items()} for r in rs]
        res = law_ratios(ts, n_max, BASE)
        q = res['history']
        print(f"  {name(v, b, rate)}: history {q.mean():.3f} [{q.min():.3f}, {q.max():.3f}], "
              f"flat law {res['flat'].mean():.3f}, b0 {res['b0']:.3f}")
    print("\nDescriptive: refused merges (size:link-end degrees), first few")
    for key, rs in cells.items():
        if key[1] in ZIPS:
            f = ' '.join(r['falls'] for r in rs if r['falls']).split()
            if f:
                kinds: Dict[str, int] = {}
                for x in f:
                    d = '+'.join(sorted(x.split(':')[1].split('+')))
                    kinds[d] = kinds.get(d, 0) + 1
                print(f"  {key[1]} beta {key[2]}{' (first failure)' if key[0] else ''}: "
                      f"{len(f)} recorded, link-end degrees {dict(sorted(kinds.items()))}")


def need_gb(spec: Spec) -> float:
    """Peak memory of one growth (1.35 GB per 2^20 nodes measured in wave 11), with
    some to spare."""
    return 1.15 * (0.1 + 1.4 * spec[3] / 2 ** 20)


def _work(conn, spec: Spec) -> None:
    conn.send(grow_one(spec))
    conn.close()


KEY = ('variant', 'beta', 'seed', 'n_max', 'rate', 'stop_first')


def scan(specs: Sequence[Spec], tag: str, jobs: int, reserve: float,
         resume: Optional[str] = None, jobs_large: int = 8) -> str:
    """Run the growths, largest first, one process each, at normal priority (on
    the workstation a lowered priority gets no time at all when other sessions
    are busy; use few jobs there instead). A growth starts only if the memory
    left after every running growth reaches its peak stays above `reserve` GB,
    and at most `jobs_large` growths of 2^22 nodes run at once, so that they do
    not take all the memory first. Rows are written as they land; `resume` appends the missing growths to an
    earlier CSV (a growth is a pure function of its spec)."""
    import psutil
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    out = resume or f"results/repair_rules_{tag}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.csv"
    done = {tuple(r[k] for k in KEY) for r in load(out)} if resume else set()
    todo = sorted((s for s in specs if s not in done), key=lambda s: (-s[3], s[5]))
    total, failed = len(todo), []
    running: Dict[mp.Process, Tuple[Spec, object]] = {}
    print(f"{total} growths to run ({len(done)} already in the file); headroom "
          f"{headroom_gb():.1f} GB, reserve {reserve:.1f} GB -> {out}", flush=True)
    t0, n_done = time.time(), 0
    os.makedirs('results', exist_ok=True)
    with open(out, 'a' if resume else 'x', newline='') as f:   # never overwrite a run
        w = None
        while todo or running:
            for p in list(running):
                spec, conn = running[p]
                alive = p.is_alive()             # read before poll: no row can be missed
                row = None
                if conn.poll():
                    try:
                        row = conn.recv()
                    except EOFError:
                        pass
                if row is None and alive:
                    continue
                p.join()
                del running[p]
                if row is None:
                    failed.append(spec)
                    print(f"FAILED {spec} (exit code {p.exitcode})", flush=True)
                    continue
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if not done:
                        w.writeheader()
                w.writerow(row)
                f.flush()
                n_done += 1
                print(f"[{n_done}/{total}, {(time.time() - t0) / 60:.0f} min] {row['variant']} "
                      f"beta {row['beta']} rate {row['rate']:g} seed {row['seed']}"
                      f"{' stop' if row['stop_first'] else ''}: N {row['n_end']} B/sqrtN "
                      f"{row['B_end'] / math.sqrt(row['n_end']):.2f} 7s {row['i7']} 5s "
                      f"{row['i5']} merges {row['zips']} first failure {row['first_fail']} "
                      f"{row['fail_kind']} valid {row['valid']} [{row['seconds']} s]; "
                      f"{len(running)} running", flush=True)
            room = headroom_gb()
            for p, (spec, _) in running.items():     # what the running growths will still take
                try:
                    room -= max(0.0, need_gb(spec) - psutil.Process(p.pid).memory_info().rss / 2 ** 30)
                except psutil.Error:
                    pass
            n_large = sum(1 for spec, _ in running.values() if spec[3] >= 2 ** 22)
            for spec in list(todo):
                if len(running) >= jobs:
                    break
                if spec[3] >= 2 ** 22 and n_large >= jobs_large:
                    continue
                if room - need_gb(spec) < reserve:
                    continue
                n_large += spec[3] >= 2 ** 22
                todo.remove(spec)
                recv, send = mp.Pipe(duplex=False)
                p = mp.Process(target=_work, args=(send, spec))
                p.start()
                send.close()
                running[p] = (spec, recv)
                room -= need_gb(spec)
            time.sleep(0.5)
    print(f"saved: {out} ({n_done}/{total} in {(time.time() - t0) / 60:.0f} min, failed "
          f"{failed})", flush=True)
    return out


def load(path: str) -> List[Dict]:
    csv.field_size_limit(10 ** 8)
    rows = []
    for r in csv.DictReader(open(path, newline='')):
        for k in ('beta', 'rate'):
            r[k] = float(r[k])
        for k in ('seed', 'n_max', 'stop_first', 'n_end', 'stopped', 'stalled', 'valid',
                  'B_end', 'i5', 'i7', 'zips', 'first_fail', 'first_dead', 'dead_end',
                  'pairs_end', 'max_deg', 'orphans', 'pending'):
            r[k] = int(r[k])
        rows.append(r)
    return rows


def validate() -> bool:
    ok = True

    def check(name: str, good: bool) -> None:
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAIL'}] {name}")
    # where no boundary node ever reaches degree 7, both rules are `relief` exactly
    ref = grow_sheet(20000, CAP, 3.0, 5, variant='relief')
    check("no cone forms at beta 3 in the reference growth",
          max(len(s) for s in ref) == CAP)
    for v in ('bind1', 'bind', 'bindc', 'zip', 'zipbind'):
        check(f"{v} is bit-identical to relief where no node reaches degree 7",
              grow_sheet(20000, CAP, 3.0, 5, variant=v) == ref)
    for v, b in (('bind', 0.5), ('bindc', 0.5), ('zip', 0.25), ('zipbind', 0.25), ('zip', 0.5)):
        tr = Tracker(grid(8192))
        tracked = grow_sheet(8192, CAP, b, 7, on_event=tr, variant=v)
        check(f"{v} beta {b}: tracking leaves the growth unchanged",
              tracked == grow_sheet(8192, CAP, b, 7, variant=v))
        g = audit_graph(compact(tracked))
        check(f"{v} beta {b}: a disc, and tracked counts equal the graph's (N {tr.N}, B "
              f"{tr.B}, 5s {tr.five}, 7s {tr.seven}, merges {tr.zips})",
              g['disc'] and (tr.N, tr.B, tr.five, tr.seven) ==
              (8192, g['B'], g['i5'], g['i7']) and len(tracked) == 8192 + tr.zips)
    for v in ('bind', 'bindc'):
        r = grow_one((v, 0.5, 7, 8192, 1.0, 0))
        check(f"{v}: no more 5s than 7s ({r['i5']} <= {r['i7']})", r['i5'] <= r['i7'])
    r = grow_one(('zip', 0.25, 7, 2 ** 15, 1.0, 1))
    check(f"zip stops at its first failure (N {r['n_end']}, {r['fail_kind']}, 7s {r['i7']}, "
          f"dead pairs {r['pairs_end']})",
          r['stopped'] and r['valid'] and r['n_end'] == r['first_fail']
          and r['i7'] == (r['fail_kind'] == 'cone') and r['pairs_end'] == (r['fail_kind'] == 'dead'))
    # the dead-pair check against a scan of the whole graph after every event
    seen = {'fast': -1, 'slow': -1, 'n': 0}

    def both(kind, nodes, adj):
        seen['n'] += 1
        if seen['fast'] < 0 and kind != 'attach' and dead_pair(adj, nodes):
            seen['fast'] = seen['n']
        if seen['slow'] < 0 and any(
                len(adj[x]) >= CAP + 1 and len(adj[y]) >= CAP + 1 and len(adj[x] & adj[y]) == 1
                for x in range(len(adj)) for y in adj[x] if y > x):
            seen['slow'] = seen['n']
        return seen['slow'] > 0
    grow_sheet(3000, CAP, 0.0, 7, on_event=both, variant='zip')
    check(f"a dead pair is seen at the event that makes it (event {seen['fast']} of "
          f"{seen['n']}, whole-graph scan {seen['slow']})", seen['fast'] == seen['slow'] > 0)
    # leftover scaling recovers the two laws
    def synth(law):
        t, int_n, int_q, prev = {}, 0.0, 0.0, 2 ** 10
        for N in grid(2 ** 18):
            B = 4.0 * math.sqrt(N)
            n = 1e-4 * N if law == 'area' else 2e-3 * B
            mid = (N + prev) / 2
            nm = 1e-4 * mid if law == 'area' else 2e-3 * 4.0 * math.sqrt(mid)
            int_n += nm * (N - prev)
            int_q += nm / (4.0 * math.sqrt(mid)) * (N - prev)
            prev = N
            t[N] = (B, 0.0, n, int_n, int_q, 0.0)
        return t
    pn, pe = leftover_scaling(synth('area'), 2 ** 18)
    check(f"leftover scaling on an area law reads (1, 2): ({pn:.2f}, {pe:.2f})",
          abs(pn - 1) < 0.05 and abs(pe - 2) < 0.1)
    pn, pe = leftover_scaling(synth('edge'), 2 ** 18)
    check(f"leftover scaling on a boundary law reads (0.5, 1): ({pn:.2f}, {pe:.2f})",
          abs(pn - 0.5) < 0.05 and abs(pe - 1) < 0.05)
    # the hazard estimate and the slope fit recover a planted Arrhenius law
    rng = np.random.default_rng(3)
    pts = []
    for b in (0.25, 0.375, 0.5, 0.625):
        h = 0.5 * math.exp(-20 * b)
        cap = 2 ** 20
        first = rng.exponential(1 / h, size=64)
        rs = [{'stopped': int(x < cap), 'n_end': int(min(x, cap)), 'zips': 0,
               'fail_kind': 'cone' if x < cap else ''} for x in first]
        pts.append((b, hazard(rs)))
    s, e, a = slope_fit([b for b, _ in pts], [hz['d'] for _, hz in pts],
                        [hz['exposure'] for _, hz in pts])
    check(f"censored hazards recover a planted law 0.5 exp(-20 beta): slope {s:.2f} +- "
          f"{e:.2f}, prefactor {math.exp(a):.2f}",
          abs(s + 20) < 3 * e and e < 1.5 and 0.2 < math.exp(a) < 1.25)
    first = rng.exponential(2e5, size=400)
    k = weibull_shape([{'stopped': int(x < 3e5), 'n_end': int(min(x, 3e5))} for x in first])
    check(f"Weibull shape of censored exponential times is 1: {k:.2f}", abs(k - 1) < 0.15)
    # the flat reading on a flat disc and on a hyperbolic one
    def fake(curved):
        t, ecc = {}, []
        for N in grid(2 ** 20):
            t[N] = (4.0 * math.sqrt(N * (1 + (N / 3e4 if curved else 0))), 0, 0, 0, 0.0, 0)
            if N & (N - 1) == 0 and N >= 2 ** 12:
                ecc.append(f"{N}:{(N ** 0.25 if curved else N ** 0.5) * 100:.0f}")
        return {'ecc': ' '.join(ecc)}, t
    check("the flat reading calls a flat disc flat and a curved one crossed",
          flat_reading(*fake(False), 2 ** 20)[0] == 'flat'
          and flat_reading(*fake(True), 2 ** 20)[0] == 'crossed')
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument('--validate', action='store_true')
    m.add_argument('--pilot', nargs='+', metavar='VARIANT:BETA:RATE:NMAX:STOP')
    m.add_argument('--scan', action='store_true')
    m.add_argument('--read', type=str, metavar='CSV')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--jobs-large', type=int, default=8, help='at most this many 2^22 growths')
    ap.add_argument('--reserve-gb', type=float, default=6.0, help='memory always left free')
    ap.add_argument('--resume', type=str, metavar='CSV', help='with --scan: finish this run')
    ap.add_argument('--seed', type=int, default=9000, help='first pilot seed')
    ap.add_argument('--seeds', type=int, default=4, help='pilot seeds per cell')
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.validate:
        raise SystemExit(0 if validate() else 1)
    if args.pilot:
        if args.seed + args.seeds > 10000 or args.seed < 9000:
            raise SystemExit("pilot seeds are 9000-9999; registered seeds are never piloted")
        specs = []
        for tok in args.pilot:
            v, b, rate, n_max, stop = tok.split(':')
            specs += [(v, float(b), s, int(n_max), float(rate), int(stop))
                      for s in range(args.seed, args.seed + args.seeds)]
        read(load(scan(specs, 'pilot', args.jobs, args.reserve_gb)))
    elif args.scan:
        read(load(scan(W12_FLAT + W12_HAZARD, 'w12', args.jobs, args.reserve_gb,
                       resume=args.resume, jobs_large=args.jobs_large)))
    else:
        read(load(args.read))


if __name__ == '__main__':
    main()
