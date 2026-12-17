"""Post hoc follow-up to wave 11 (not registered): do the two `disloc` growths at beta 0.5
whose boundary jumps (seeds 1203, 1206) carry a dead corner, a boundary node at the cap that
can never close? Regrows the beta 0.5 cell (bit-identical to the wave 11 CSV) and lists the
dead corners present at the end, with the size at which each was born.

Usage:
    python disloc_dead_corner.py [--seed 1200] [--count 8] [--nmax 1048576] [--jobs 4]
"""
import argparse
import math
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from boundary_law import CAP, Tracker, grid
from dead_corner_hazard import DeadDetector
from sheet_growth import grow_sheet
from sheet_variants import dead_set


def one(spec):
    beta, seed, nmax = spec
    random.seed(seed)
    np.random.seed(seed)
    det, tr = DeadDetector(CAP, guard=CAP + 1), Tracker(grid(nmax))
    path = []

    def on_event(kind, nodes, adj):
        det(kind, nodes, adj)
        tr(kind, nodes, adj)
        if kind == 'attach' and len(adj) % 2 ** 15 == 0:
            path.append((len(adj), tr.B / math.sqrt(len(adj))))
        return False
    adj = grow_sheet(nmax, CAP, beta, seed, on_event=on_event, variant='disloc')
    final = dead_set(adj, CAP + 1)
    return seed, tr.B, tr.five, tr.seven, len(det.records), \
        [(r['N'], r['node'], len(adj[r['node']]), r['mode'], r['end_degs'])
         for r in det.records if r['node'] in final], len(final), path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=1200)
    ap.add_argument('--count', type=int, default=8)
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--nmax', type=int, default=2 ** 20)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    specs = [(a.beta, s, a.nmax) for s in range(a.seed, a.seed + a.count)]
    with ProcessPoolExecutor(a.jobs) as ex:
        for seed, b, f, s, seen, kept, n_final, path in ex.map(one, specs):
            print(f"seed {seed}: B {b} i5 {f} i7 {s}; dead when first seen {seen}, dead at the "
                  f"end {n_final}", flush=True)
            for n, x, d, mode, ends in kept:
                print(f"    born at N {n}: node {x}, degree now {d}, {mode}, link-end degrees "
                      f"{ends}")
            print('    B/sqrtN ' + ' '.join(f'{n // 1024}k:{v:.2f}' for n, v in path[15::2]))
