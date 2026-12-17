"""
Wave 11: does the running count of unpaired cones set a sheet's boundary length?

A front that advances evenly lengthens by its total turning. On a triangulated
disc Gauss-Bonnet fixes that turning: 2 pi plus pi/3 for every interior
degree-7 node net of degree-5 nodes. With n(N) the net count when the sheet has
N nodes, B dB is proportional to (1 + n/6) dN, so

    history law    B(N)^2 = b0^2 * (N + (1/6) * integral of n dN)

b0 is the flat coefficient, read from the same growths at N = 2^14 with the same
law, so nothing is fitted at the sizes tested. Two rivals are printed beside it:
the snapshot law B^2 = b0^2 N (1 + n/12), which uses only the final count (the
two agree when n grows like N), and the flat law B^2 = b0^2 N.

Both n and B are tracked exactly, event by event: an attachment adds one
boundary edge, a closure removes one and fixes its node's degree for good. The
tracking never touches the random stream, so the growths are the registered
`sheet_growth.py` variants unchanged. Nothing here uses a coordinate.

Pre-registration: docs/superpowers/specs/2026-12-15-wave11-preregistration.md

Usage:
    python boundary_law.py --validate
    python boundary_law.py --smoke [--seed 40]       (small, never registered)
    python boundary_law.py --scan [--jobs 10] [--jobs-large 2] [--reserve-gb 6]
    python boundary_law.py --scan --resume results/boundary_law_w11_TIMESTAMP.csv
    python boundary_law.py --read results/boundary_law_w11_TIMESTAMP.csv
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

from sheet_growth import grow_sheet, to_csr

CAP = 6
BASE = 2 ** 14                 # where b0 is read
PER_OCTAVE = 8                 # recorded sizes per octave

Spec = Tuple[str, float, int, int]
SPECS_20: List[Spec] = (
    [('relief', 1.0, s, 2 ** 20) for s in range(1200, 1208)] +
    [('disloc', 0.5, s, 2 ** 20) for s in range(1200, 1208)] +
    [('disloc', b, s, 2 ** 20) for b in (1.0, 1.25, 1.5) for s in range(1200, 1216)])
SPECS_22: List[Spec] = [('disloc', 0.75, s, 2 ** 22) for s in range(1200, 1208)]


def grid(n_max: int) -> List[int]:
    """Recorded sizes: PER_OCTAVE per octave from 2^10, including every 2^k."""
    out, k = [], 10 * PER_OCTAVE
    while round(2 ** (k / PER_OCTAVE)) <= n_max:
        out.append(round(2 ** (k / PER_OCTAVE)))
        k += 1
    return out


class Tracker:
    """Exact running counts: net cones n, boundary edges B, and their integrals."""

    def __init__(self, marks: Sequence[int]):
        self.marks = list(marks)
        self.next = 0
        self.N, self.B = 3, 3
        self.seven = self.five = 0
        self.int_n = 0             # integral of n dN
        self.int_q = 0.0           # integral of n / B dN
        self.rows: List[Tuple] = []

    def __call__(self, kind: str, nodes: Tuple[int, ...], adj) -> bool:
        if kind == 'attach':
            net = self.seven - self.five
            self.int_n += net
            self.int_q += net / self.B
            self.N += 1
            self.B += 1
            if self.next < len(self.marks) and self.N == self.marks[self.next]:
                self.next += 1
                self.rows.append((self.N, self.B, self.five, self.seven,
                                  self.int_n, self.int_q))
        else:
            self.B -= 1
            d = len(adj[nodes[0]])
            if d == CAP + 1:
                self.seven += 1
            elif d == CAP - 1:
                self.five += 1
        return False


def direct_counts(adj) -> Tuple[int, np.ndarray, np.ndarray]:
    """Boundary edges, and the interior degree-5 and degree-7 nodes, from the graph."""
    n = len(adj)
    on_b = np.zeros(n, dtype=bool)
    b = 0
    for u in range(n):
        for v in adj[u]:
            if u < v and len(adj[u] & adj[v]) == 1:
                on_b[u] = on_b[v] = True
                b += 1
    deg = np.fromiter((len(s) for s in adj), dtype=np.int64, count=n)
    return b, np.nonzero(~on_b & (deg == CAP - 1))[0], np.nonzero(~on_b & (deg == CAP + 1))[0]


def pair_offset(adj, fives: np.ndarray, sevens: np.ndarray) -> Tuple[float, int]:
    """Mean over interior 5s of (hops from node 0 of the 5) - (the same for its
    nearest 7 within two hops, averaged over ties), and the number of 5s used."""
    if not len(fives):
        return float('nan'), 0
    d0 = dijkstra(to_csr(adj), indices=0, unweighted=True)
    s7 = set(sevens.tolist())
    off = []
    for f in fives.tolist():
        near = [y for y in adj[f] if y in s7]
        if not near:
            near = list({z for y in adj[f] for z in adj[y] if z in s7})
        if near:
            off.append(d0[f] - np.mean([d0[y] for y in near]))
    return (float(np.mean(off)) if off else float('nan')), len(off)


def grow_one(spec: Spec) -> Dict:
    """Grow one sheet with exact tracking and check the tracking against the graph."""
    variant, beta, seed, n_max = spec
    random.seed(seed)
    np.random.seed(seed)
    tr = Tracker(grid(n_max))
    t0 = time.time()
    adj = grow_sheet(n_max, CAP, beta, seed, on_event=tr, variant=variant)
    b, fives, sevens = direct_counts(adj)
    offset, n_off = pair_offset(adj, fives, sevens) if variant == 'disloc' else (float('nan'), 0)
    return {'variant': variant, 'beta': beta, 'seed': seed, 'n_end': len(adj),
            'stalled': int(len(adj) < n_max),
            'tracked_ok': int((tr.N, tr.B, tr.five, tr.seven) ==
                              (len(adj), b, len(fives), len(sevens))),
            'B_end': b, 'i5': len(fives), 'i7': len(sevens),
            'offset': offset, 'n_offset': n_off,
            'track': ' '.join(f"{N}:{B}/{f}/{s}/{i}/{q:.6f}" for N, B, f, s, i, q in tr.rows),
            'seconds': round(time.time() - t0)}


def parse_track(s: str) -> Dict[int, Tuple[float, ...]]:
    """N -> (B, interior 5s, interior 7s, integral of n dN, integral of n/B dN)."""
    return {int(t.split(':')[0]): tuple(float(x) for x in t.split(':')[1].split('/'))
            for t in s.split()}


def law_ratios(tracks: List[Dict], n_end: int, base: int = BASE) -> Dict[str, object]:
    """Observed / predicted B at n_end per growth under the three laws, b0 pooled
    over the cell at `base` with the same law, and the curvature share of the excess."""
    def factor(t, N, law):
        B, f5, f7, int_n, _ = t[N]
        return {'history': N + int_n / 6, 'snapshot': N * (1 + (f7 - f5) / 12), 'flat': N}[law]

    out: Dict[str, object] = {}
    for law in ('history', 'snapshot', 'flat'):
        b0sq = (np.mean([t[base][0] ** 2 for t in tracks]) /
                np.mean([factor(t, base, law) for t in tracks]))
        out[law] = np.array([t[n_end][0] / math.sqrt(b0sq * factor(t, n_end, law))
                             for t in tracks])
        if law == 'history':
            out['b0'] = math.sqrt(b0sq)
            pred = np.mean([factor(t, n_end, law) for t in tracks]) / n_end - 1
            obs = np.mean([t[n_end][0] ** 2 for t in tracks]) / (b0sq * n_end) - 1
            out['share'] = pred / obs if obs > 0 else float('nan')
    return out


def leftover(t: Dict, lo: int, hi: int) -> float:
    """c: unpaired cones per boundary edge, averaged over the growth from lo to hi."""
    return (t[hi][4] - t[lo][4]) / (hi - lo)


def forecast(c: float, b0: float, n: float) -> float:
    """B / sqrt(N) at N under the history law when n = c B throughout:
    N = 2 (x - ln(1 + x)) / (b0 k)^2 with k = c / 6 and x = k B."""
    k = c / 6
    target = n * (b0 * k) ** 2 / 2
    lo, hi = 0.0, 10 + 2 * target + 10 * math.sqrt(target)
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid - math.log1p(mid) < target:
            lo = mid
        else:
            hi = mid
    return lo / k / math.sqrt(n)


def four(c: float, b0: float, k: float) -> float:
    """Forecast B/sqrt(N) at 2^k over its value four octaves earlier (wave 10's
    crossing ratio: flat up to 1.15, crossed above 1.3)."""
    return forecast(c, b0, 2 ** k) / forecast(c, b0, 2 ** (k - 4))


def crossing_size(c: float, b0: float) -> float:
    """log2 of the size where `four` first exceeds 1.3 (an extrapolation)."""
    return next((float(k) for k in np.arange(14, 80, 0.1) if four(c, b0, k) > 1.3), float('nan'))


def read(rows: List[Dict], base: int = BASE) -> None:
    """Wave 11 frozen readings (see the pre-registration)."""
    rows = sorted(rows, key=lambda r: (r['variant'], r['beta'], r['seed']))
    good = [r for r in rows if r['tracked_ok'] and not r['stalled']]
    print(f"gate 1 (no stall, tracked counts equal the graph's): "
          f"{len(good)}/{len(rows)} -> {'PASS' if len(good) == len(rows) else 'FAIL'}")
    cells: Dict[Tuple[str, float], List[Dict]] = {}
    for r in good:                         # a growth that fails gate 1 is not read
        cells.setdefault((r['variant'], r['beta']), []).append(r)
    tracks = {k: [parse_track(r['track']) for r in rs] for k, rs in cells.items()}
    laws = {}
    print("\nW11-a history law: observed / predicted boundary at the final size")
    for (v, b), ts in sorted(tracks.items(), key=lambda kv: (kv[0][0] != 'relief', kv[0][1])):
        n_end = max(ts[0])
        res = laws[(v, b)] = law_ratios(ts, n_end, base)
        q = res['history']
        m, near = q.mean(), int((np.abs(q - 1) <= 0.07).sum())
        verdict = ('HOLDS' if abs(m - 1) <= 0.03 and near >= math.ceil(7 / 8 * len(q)) else
                   'SHORT' if m > 1.03 else 'LONG' if m < 0.97 else 'SCATTERED')
        rms = {k: float(np.sqrt(np.mean(np.log(res[k]) ** 2))) for k in ('history', 'snapshot')}
        print(f"  {v} beta {b} (n = {len(q)}, N = {n_end}): mean {m:.3f} "
              f"[{q.min():.3f}, {q.max():.3f}], within 7% {near}/{len(q)} -> {verdict}; "
              f"b0 {res['b0']:.3f}; snapshot mean {res['snapshot'].mean():.3f}, flat mean "
              f"{res['flat'].mean():.3f}; rms log error history {rms['history']:.3f} / snapshot "
              f"{rms['snapshot']:.3f}; curvature share {res['share']:.2f}")
        res['verdict'], res['rms'] = verdict, rms
    gate = laws.get(('relief', 1.0), {}).get('verdict')
    print(f"  gate 2 (relief control HOLDS): {gate}"
          f"{'' if gate == 'HOLDS' else ' -> the disloc verdicts of W11-a and W11-b are UNREAD'}")

    main = laws.get(('disloc', 0.75))
    if main:
        s = main['share']
        print(f"\nW11-b beta 0.75, what lengthens the boundary: curvature share {s:.2f} -> "
              f"{'CURVATURE' if 0.8 <= s <= 1.25 else 'ROUGHNESS' if s < 0.5 else 'MIXED'}; "
              f"{'HISTORY' if main['rms']['history'] < main['rms']['snapshot'] else 'SNAPSHOT'}"
              f" law has the smaller error")

    print("\nW11-c leftover cones per boundary edge, c")
    rng = np.random.default_rng(0)
    fit = []
    for (v, b), ts in sorted(tracks.items()):
        if v != 'disloc':
            continue
        hi = min(2 ** 20, max(ts[0]))      # the same sizes at every beta
        early = np.array([leftover(t, hi // 16, hi // 4) for t in ts])
        late = np.array([leftover(t, hi // 4, hi) for t in ts])
        full = np.array([leftover(t, hi // 16, hi) for t in ts])
        pairs = np.array([t[hi][2] / hi for t in ts])
        ratio = late.mean() / early.mean() if early.mean() > 0 else float('nan')
        verdict = ('UNREAD' if not ratio == ratio else 'SHRINKING' if ratio < 0.7 else
                   'BOUNDARY-PROPORTIONAL' if ratio <= 1.4 else 'GROWING')
        b0 = laws[(v, b)]['b0']
        print(f"  beta {b}: c {full.mean():.3e} +- {full.std(ddof=1) / math.sqrt(len(ts)):.1e}; "
              f"late / early {ratio:.2f} -> {verdict}; cones per node {pairs.mean():.3e}; "
              f"c / density {full.mean() / pairs.mean():.2f}; forecast four-octave ratio at "
              f"2^22, 2^24: {four(full.mean(), b0, 22):.2f} {four(full.mean(), b0, 24):.2f}; "
              f"forecast crossing at 2^{crossing_size(full.mean(), b0):.1f}")
        fit.append((b, full, pairs))
    if len(fit) >= 3:
        bs = np.array([f[0] for f in fit])

        def slopes(pick):
            c = [np.log(f[1][i].mean()) for f, i in zip(fit, pick)]
            p = [np.log(f[2][i].mean()) for f, i in zip(fit, pick)]
            return np.polyfit(bs, c, 1)[0], np.polyfit(bs, p, 1)[0]
        sc, sp = slopes([np.arange(len(f[1])) for f in fit])
        boot = np.array([slopes([rng.integers(len(f[1]), size=len(f[1])) for f in fit])
                         for _ in range(2000)])
        lo, hi = np.percentile(boot[:, 0] - boot[:, 1], [2.5, 97.5])
        diff = sc - sp
        print(f"  slope of ln c on beta {sc:.2f}, of ln(cone density) {sp:.2f}; difference "
              f"{diff:+.2f} (95% bootstrap {lo:+.2f} to {hi:+.2f}) -> "
              f"{'SAME CLOCK' if abs(diff) <= 0.6 else 'SHALLOWER' if diff > 0 else 'STEEPER'}")

    print("\nDescriptive: where the 5s sit relative to their 7s (hops from node 0)")
    for (v, b), rs in sorted(cells.items()):
        if v == 'disloc':
            off = np.array([r['offset'] for r in rs])
            print(f"  beta {b}: mean offset {np.nanmean(off):+.3f} "
                  f"[{np.nanmin(off):+.3f}, {np.nanmax(off):+.3f}]")


def need_gb(spec: Spec) -> float:
    """Peak memory of one growth: measured 0.16 / 0.41 / 0.75 GB at 2^16 / 2^18 / 2^19
    (linear, 1.35 GB per 2^20 nodes), plus 10%."""
    return 1.1 * (0.08 + 1.35 * spec[3] / 2 ** 20)


def headroom_gb() -> float:
    """Memory that can still be taken: free RAM, or the free commit charge if smaller."""
    import psutil
    free = psutil.virtual_memory().available
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class Status(ctypes.Structure):
            _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
                (k, ctypes.c_ulonglong) for k in ('phys', 'avail_phys', 'page', 'avail_page',
                                                  'virt', 'avail_virt', 'avail_ext')]
        st = Status(length=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            free = min(free, st.avail_page)
    return free / 2 ** 30


def _work(conn, spec: Spec) -> None:
    conn.send(grow_one(spec))
    conn.close()


def scan(specs: Sequence[Spec], tag: str, jobs: int, jobs_large: int, reserve: float,
         yield_below: float = 4.0, cool: float = 300.0, resume: Optional[str] = None) -> str:
    """Run the growths, largest first, one low-priority process each. A growth starts only if
    the headroom left after every running growth reaches its peak stays above `reserve` GB;
    if other programs push the headroom below `yield_below` GB, the newest growth is dropped
    and requeued, and nothing starts for `cool` seconds. Rows are written as they land, and
    `resume` appends the missing growths to an earlier CSV (a growth is a pure function of its
    spec, so a dropped or interrupted one is simply grown again)."""
    import psutil
    os.environ['OPENBLAS_NUM_THREADS'] = '1'     # inherited; saves ~1.2 GB of commit each
    out = resume or f"results/boundary_law_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    done = {(r['variant'], r['beta'], r['seed'], r['n_end']) for r in load(out)} if resume else set()
    todo = sorted((s for s in specs if s not in done), key=lambda s: -s[3])
    total, failed = len(todo), []
    large = max(s[3] for s in specs)
    mixed = any(s[3] < large for s in specs)
    running: Dict[mp.Process, Tuple[Spec, object]] = {}
    print(f"{total} growths to run ({len(done)} already in the file); headroom "
          f"{headroom_gb():.1f} GB, reserve {reserve:.1f} GB -> {out}", flush=True)
    t0, n_done, low = time.time(), 0, headroom_gb()
    hold, n_yield = 0.0, 0
    with open(out, 'a' if resume else 'w', newline='') as f:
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
                print(f"[{n_done}/{total}, {(time.time() - t0) / 60:.0f} min] {row['variant']} beta "
                      f"{row['beta']} seed {row['seed']}: N {row['n_end']} B/sqrtN "
                      f"{row['B_end'] / math.sqrt(row['n_end']):.2f} net {row['i7'] - row['i5']} "
                      f"ok {row['tracked_ok']} [{row['seconds']} s]; {len(running)} running, "
                      f"headroom {headroom_gb():.1f} GB", flush=True)
            room = headroom_gb()
            low = min(low, room)
            if room < yield_below:
                hold = time.time() + cool
                if running:
                    p, (spec, _) = list(running.items())[-1]
                    p.kill()
                    p.join()
                    del running[p]
                    todo = sorted(todo + [spec], key=lambda x: -x[3])
                    n_yield += 1
                    print(f"YIELDED {spec}: headroom {room:.1f} GB; requeued, {len(running)} still "
                          f"running", flush=True)
            if time.time() < hold:
                time.sleep(2)
                continue
            for p, (spec, _) in running.items():     # what the running growths will still take
                try:
                    room -= max(0.0, need_gb(spec) - psutil.Process(p.pid).memory_info().rss / 2 ** 30)
                except psutil.Error:
                    pass
            n_large = sum(1 for spec, _ in running.values() if spec[3] == large)
            for spec in list(todo):
                if len(running) >= jobs:
                    break
                if mixed and spec[3] == large and n_large >= jobs_large:
                    continue
                if room - need_gb(spec) < reserve:
                    continue
                todo.remove(spec)
                recv, send = mp.Pipe(duplex=False)
                p = mp.Process(target=_work, args=(send, spec))
                p.start()
                send.close()
                psutil.Process(p.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt'
                                           else 10)
                running[p] = (spec, recv)
                room -= need_gb(spec)
                n_large += spec[3] == large
            time.sleep(2)
    print(f"saved: {out} ({n_done}/{total} in {(time.time() - t0) / 60:.0f} min, lowest headroom "
          f"{low:.1f} GB, yielded {n_yield}, failed {failed})", flush=True)
    return out


def load(path: str) -> List[Dict]:
    csv.field_size_limit(10 ** 7)
    rows = []
    for r in csv.DictReader(open(path)):
        for k in ('beta', 'offset'):
            r[k] = float(r[k])
        for k in ('seed', 'n_end', 'stalled', 'tracked_ok', 'B_end', 'i5', 'i7', 'n_offset'):
            r[k] = int(r[k])
        rows.append(r)
    return rows


def validate() -> bool:
    ok = True

    def check(name: str, good: bool) -> None:
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAIL'}] {name}")
    for v, b in (('disloc', 0.5), ('relief', 0.5)):
        tr = Tracker(grid(8192))
        tracked = grow_sheet(8192, CAP, b, 7, on_event=tr, variant=v)
        check(f"{v}: tracking leaves the growth unchanged",
              tracked == grow_sheet(8192, CAP, b, 7, variant=v))
        n, fives, sevens = direct_counts(tracked)
        check(f"{v}: tracked boundary and cones equal the graph's "
              f"({tr.B}, {tr.five}, {tr.seven})",
              (tr.B, tr.five, tr.seven) == (n, len(fives), len(sevens)))
    lam, b0 = 3e-4, 4.0        # uniform curvature: the two curved laws must coincide

    def synth(N):
        return (b0 * math.sqrt(N * (1 + lam * N / 12)), 0.0, lam * N, lam * N * N / 2, 0.0)
    res = law_ratios([{N: synth(N) for N in (BASE, 2 ** 20)}], 2 ** 20)
    check("laws recover a synthetic uniformly curved disc",
          abs(res['history'][0] - 1) < 1e-9 and abs(res['snapshot'][0] - 1) < 1e-9 and
          abs(res['share'] - 1) < 1e-9)
    c, k = 1e-3, 1e-3 / 6      # n = c B: integrate the law directly against the closed form
    B2, N = 0.0, 0.0
    for _ in range(200000):
        B2 += 16.0 * (1 + k * math.sqrt(B2 + 8.0 * 5.0)) * 5.0
        N += 5.0
    check("closed-form forecast matches direct integration",
          abs(forecast(c, 4.0, N) / math.sqrt(B2 / N) - 1) < 1e-3)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument('--validate', action='store_true')
    m.add_argument('--smoke', action='store_true')
    m.add_argument('--scan', action='store_true')
    m.add_argument('--read', type=str, metavar='CSV')
    ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--jobs-large', type=int, default=2, help='at most this many 2^22 growths')
    ap.add_argument('--reserve-gb', type=float, default=6.0, help='memory always left free')
    ap.add_argument('--resume', type=str, metavar='CSV', help='with --scan: finish this run')
    ap.add_argument('--seed', type=int, default=40)
    args = ap.parse_args()
    if args.validate:
        raise SystemExit(0 if validate() else 1)
    if args.smoke:
        specs = [(v, b, s, 2 ** 16) for v, b in (('relief', 1.0), ('disloc', 0.5), ('disloc', 0.75),
                                                 ('disloc', 1.0))
                 for s in (args.seed, args.seed + 1)]
        read(load(scan(specs, 'smoke', args.jobs, args.jobs_large, args.reserve_gb)),
             base=2 ** 12)
    elif args.scan:
        read(load(scan(SPECS_22 + SPECS_20, 'w11', args.jobs, args.jobs_large, args.reserve_gb,
                       resume=args.resume)))
    else:
        read(load(args.read))


if __name__ == '__main__':
    main()
