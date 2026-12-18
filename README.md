# graph-graph

**The Honest Experiment:** Do simple local graph rules at large scale produce interesting emergent behavior?

## Philosophy

Unlike other projects that hand-code physics and then "discover" it, this project starts with **only simple local rules** and observes what emerges -- Game of Life style.

- No hand-coded physics (classical or quantum)
- No spatial coordinates baked in
- No pre-programmed correlations
- Just nodes, edges, and simple update rules

If interesting structure, correlations, or dynamics emerge, that's a genuine discovery.
If nothing emerges, that's also a valid result.

The goal is emergence first, physics (maybe) later.

## Core Question

> Can simple local rules on a graph produce long-range correlations or structure that wasn't explicitly programmed?

## Program context

Since Jul 2026 this project also serves as the **emergent-locality branch** of the owner's
exotic-transport research program (umbrella: `../exotic-transport/00-fence/`; private GitHub:
`bshepp/the-fence`). In that program's terms it attacks lattice row Q3 ("are light cones
fundamental or emergent?"), and its measurements are graded **internally A, externally C**:
rigorous within this toy model class, speculative in their bearing on actual spacetime.
Nothing about the project's own emergence-first question changes.

## Status

Core simulation plus a pre-registered measurement program (dimension audit, portals, async/causal steps, `sheet` growth and its rule variants, waves 1-12). Pre-registrations: `docs/superpowers/specs/`; results: FINDINGS.md; the `sheet` line told on its own: SHEET.md; open branches: BRANCHES.md. The literature survey behind waves 1-5 is in `reports/`, with its working notes in `research_notes/`.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+. Core dependencies: `numpy`, `networkx`, `scipy`, `matplotlib`, `tqdm`.

## Project Structure

| File | Purpose |
|------|---------|
| `simulation.py` | Main simulation loop (NetworkX backend) |
| `simulation_fast.py` | Sparse-matrix simulation (10-50x faster) |
| `rules.py` | Local update rules, registered in `RULES`: `activation`, `reinforcement`, `majority`, `rewire`, `prune`, `triadic`, `geometrize`, `ricci` (the last two NetworkX backend only) |
| `measure.py` | Analysis: correlation functions, agreement fraction, domain detection |
| `visualize.py` | Metric plots and graph-state visualization |
| `animate.py` | Animated dashboard: watch rules evolve the graph in real time |
| `traverse.py` | Animated graph *traversals*: walk diffusion (quantum vs classical) and geodesic ball growth (the dimension estimator's BFS) |
| `showcase.py` | Generate curated demo animations (one per rule + combos + traversals) |
| `sweep.py` | Parameter sweep with parallel execution and CSV export |
| `dimension.py` | Local effective dimension estimator (d_eff via geodesic ball growth), gated on scale separation, fit quality and **window stability**; `dimension_stats` reports the field-level `window_stable` verdict |
| `track_dimension.py` | Temporal dimension tracking: how dimensional structure evolves under the rules |
| `ising_sweep.py` | Finite-size-scaling driver: validates the FSS machinery (Binder cumulant, susceptibility, data collapse) on the majority-vote/Ising transition |
| `cap_dimension_scaling.py` | cap→dimension finite-size scaling for the `grown` generator: does `d_eff` plateau on a stable value as N grows? (it does — at non-integer values) |
| `barrier_scaling.py` | Quantifies the bootstrapping barrier: measures extent (diameter) vs rewiring steps and vs N, fitting extent ~ N^α — rewiring rules stay at α≈0.13 (log N) vs a 2D lattice's α=0.5 |
| `coherence.py` | Spatial coherence of the `d_eff` field via Moran's I (permutation-tested): is emergent dimension contiguous phases or per-node noise? (`grown` is coherent, I≈0.88) |
| `prune_dimension.py` | `prune` + shortcut-density as a tunable-dimension knob: sweeps rewire prob `p` × N, showing d slides 1→2 as a **crossover, not a phase transition** (N-independent; peak slope flat in N) |
| `shortcuts.py` | Shared helpers for the portal experiments: inject long-range edges with recorded transport advantage (distance at injection) |
| `shortcut_tolerance.py` | How many injected long-range shortcuts ("portals") can a coherent geometry host before the dimension field degrades? Survival curve of `defined_frac` / Moran's I vs. portal count, at fixed measurement radius |
| `shortcut_censorship.py` | Do the geometry-maintaining rules (`prune`, `ricci`) censor portals by transport advantage? Tests the a-priori threshold prediction (detour-2 immune, detour ≥ 3 uniformly eligible) and whether `triadic` can weave a portal into the fabric before `prune` kills it |
| `shortcut_walkers.py` | Who can use the portal? Classical hitting time + stationary occupancy vs. the exact CTQW infinite-time average, with/without a portal between far regions — a portal turns out to be *kinetic* classically (speed only) and *structural* quantum-mechanically (~50–130× long-run transfer). `--validate` self-checks the observable; `--generators adjacency laplacian` cross-checks for degree artifacts |
| `FINDINGS.md` | Empirical log of every experiment, with misses and retractions left in place and revised by dated inline notes. For the `sheet` line, `SHEET.md` is the shorter way in |
| `SHEET.md` | Standalone account of the `sheet` line, from the first flat disc through the lost race and curvature to the repair rules of waves 9-12: what is established, what is not, and a table of every variant |
| `BRANCHES.md` | Living registry of research branches: every design fork's un-chosen options, with status and revival conditions — dormant branches, not dead leaves |
| `braket_walks.py` | Quantum walk analysis: matrix-based CTQW vs. classical walks (experimental; runs on core deps) |
| `SCALING.md` | Roadmap from 1K to 100M+ nodes |
| `DIMENSIONAL_COHERENCE.md` | Theory and roadmap for dimensional coherence measurements |
| `async_engine.py` | Asynchronous event-driven update engine (de-toying step 2): Poisson-clock sequential reference plus conflict-free batched execution. `--validate` proves batches are order-independent, with constructed negative controls, and checks batched-vs-sequential distributions |
| `causal_sets.py` | Causal-set dimension estimators (Myrheim–Meyer ordering fraction, midpoint scaling) calibrated against Poisson sprinklings into flat Minkowski space. `--validate` is the step-1 gate for the causal-DAG upgrade — no model dynamics, instruments only |
| `causal_dag.py` | Records the causal DAG of async update events (de-toying step 3) and estimates its causal-set dimension. `--validate` runs the static-graph calibration and its **key negative**: the event DAG is not manifold-like, so `d_causal != d_H+1` — with a fixed-speed-cone positive control proving the tool works and the model, not the instrument, reads low |
| `async_censorship.py` | Re-runs the banked shortcut-censorship result (FINDINGS.md §2) under **asynchronous** Poisson-clock updates (de-toying step 4 — the first *physics* checkpoint). Two pre-committed gates: pure-`prune` reproduces the threshold/advantage-blind P1 in distribution (the instrument gate + control), and the `triadic`+`prune` race tests whether P2's self-stabilization survives emergent time. result: **P1 schedule-invariant, P2 survives essentially unchanged** (12-seed paired estimate via `async_censorship_paired.py`: no significant attenuation) |
| `throat_criticality.py` | Stage 1 of the critical-collapse program: is there a sharp threshold in wormhole-throat thickness (evaporation vs a permanent mutually-protected strand core)? Peeling fixed point + ensemble bisection + stochastic anchor + triadic rider, all pre-registered. Verdict: **local-motif onset, not a critical point** (onset core: the two-strand triangle in 91-98% of draws; an earlier ≈2.6 figure was an estimator artifact, see FINDINGS wave 1) — but the peeling fixed point predicts prune dynamics *exactly* (40/40), and triadic demolishes censor-proof cores. `--validate` has hand-built known-answer throats |
| `logperiodic_scan.py` | Hunts for discrete scale invariance (log-periodic "spacetime crystal" modulation, à la Choptuik DSS) in the sandbox's scaling relations. Pre-registered method: Lomb–Scargle + permutation null + Bonferroni, an artifact-discriminator ladder (cycle count, detrend orders, staircase control), and injection-recovery so nulls are bounded. Result: **global null** — no DSS above ~10% amplitude. `--validate` plants a synthetic crystal the pipeline must find |
| `window_stability.py` | Audit of the ball-growth dimension: re-runs `d_eff` at several fit windows and compares power-law vs exponential growth. A real dimension is window-stable; `grown` is not. Run this before quoting a `d_eff` for any new graph family (`--validate`) |
| `async_barrier.py` | Step 5: the bootstrapping barrier under **asynchronous** updates, paired against the synchronous rule on identical start graphs (`--validate`, `--gate0/1/1a/2`, `--long`) |
| `spectral_flow.py` | Spectral dimension `d_s(t)` from lazy-walk return probability (Hutchinson trace), with a frozen flat / flow / runaway classifier; anchors include the Sierpinski gasket (`--validate`) |
| `dp_decomposition.py` | Round 3 of the `d(p)` fine-structure hunt: exact per-radius decomposition of the fitted slope into log-ball-count contributions (`--validate`) |
| `sheet_growth.py` | `sheet` generator: manifold-respecting frontier growth with wheel closure and coordination-dependent rates — a test of whether strictly local growth can produce a window-stable dimension (`--validate`, `--judge`, `--save-graphs` writes each final graph to `results/sheet_*.npz`). Rule variants (`relief`, `veto`, `strict`, `disloc`, `pent`, `eager`, `detach`, `bind1`, `bind`, `bindc`, `zip`, `zipbind`) exist only as `grow_sheet(variant=..., rate=...)`, are default-off, and are driven by `sheet_variants.py` (waves 5-10), `boundary_law.py` (wave 11) and `repair_rules.py` (wave 12); the default `variant='sheet'` is the registered generator |
| `sheet_variants.py` | Labelled rule variants of `sheet` via `grow_sheet(variant=..., rate=...)`, never reported as `sheet`: relief / veto (`--scan`, wave 5); `--cap7` (C6: ball growth rate of saved cap-7 sheets against the Keller-Peyerimhoff bound ln 1.5); strict + relief hyperbolic-disc law (`--scan6/--read6`, wave 6); strict frozen corners (`--scan7/--read7`, wave 7); relief hex-area disc law (`--scan8/--read8`, wave 8); disloc / pent / eager / detach (`--scan9/--read9`, wave 9); `disloc` grown four times larger (`--scan10/--read10`, wave 10). `--validate` checks the default generator is unchanged |
| `disloc_remainder.py` | Descriptive wave 9 follow-up: does `disloc`'s unpaired remainder n7 - n5 scale with the boundary or the area? Per-octave counts on unregistered seeds (`--seed`, `--nmax`) |
| `boundary_law.py` | Wave 11: does the running count of unpaired cones set the boundary's length? Exact per-event tracking of cones and boundary edges on `relief` and `disloc` growths (`--scan`, memory-aware, `--resume CSV`; `--read CSV`; `--smoke`; `--validate`) |
| `disloc_dead_corner.py` | Post hoc wave 11 follow-up: lists the permanent dead corners in `disloc` growths and the size at which each is born (`--seed`, `--count`, `--beta`, `--nmax`, `--jobs`) |
| `repair_rules.py` | Wave 12: can a rule with no memory do what `disloc`'s credit does? Variants of `relief` that keep no record of past events: `bind1` / `bind` / `bindc` (a boundary node closes early at degree 5 beside an unpaired 7, reading one hop, two hops, or the local cluster) and `zip` (a boundary node at degree 7 closes by merging its two link ends). Exact per-event tracking including merges; growths stopped at their first failure for a failure rate (`--scan`, `--resume CSV`; `--read CSV`; `--pilot VARIANT:BETA:RATE:NMAX:STOP`; `--validate`) |
| `sheet_sampler_audit.py` | Brute-force audit of `grow_sheet`'s rejection-free sampler: every valid event has a live bucket entry before every draw (waves 9 and 12; small graphs only; `--only VARIANT ...`) |
| `sheet_transition.py` | Scan of the `sheet` rate strength beta between 1 and 2: crossover size N*(beta) from the boundary exponent, and which law (exponential crossover vs a finite beta_c) it follows (`--validate`, `--analyze`) |
| `sheet_crossover.py` | Does `sheet` at beta = 2 turn tree-like near a million nodes? Three crossover estimators (boundary exponent, diameter exponent, arm fraction) read at every factor 2, to 2^22 nodes (`--validate`, `--rescan`, `--analyze`) |
| `crossover_cv.py` | Seed-by-seed distribution of the beta = 2 crossover size N*_B: coefficient of variation and censored fraction (memoryless vs sharp threshold) (`--validate`) |
| `arm_birth.py` | Finds the first tree-like protrusion ("arm") of a saved `sheet` and characterises its base (`--validate`) |
| `blocked_closure.py` | Blocked closures: boundary nodes at the degree cap that can never be closed, the permanent local defect at the bottom of a `sheet`'s fjords (`--validate`) |
| `edge_spectrum.py` | Roughness spectrum of a `sheet`'s boundary height profile, and the onset of roughening in one seed (`--validate`, `--onset`) |
| `curvature_census.py` | Combinatorial-curvature census of saved `sheet` graphs (Gauss-Bonnet check, dead-corner failure modes) and the "is it still a disc?" audit (wave 1; `--validate`, `--disc`) |
| `dead_corner_hazard.py` | When does a `sheet` acquire its first permanent dead corner? Exact event-level detector and hazard estimates (exposure MLE, Weibull, Nelson-Aalen, Arrhenius in beta) (wave 1; `--validate`) |
| `edge_geometry.py` | Edge geometry of saved `sheet` graphs: cone excess (the ruffle), fjords, boundary roughness, B/sqrt(N) spread (wave 2; `--validate`) |
| `eden_pin.py` | Eden growth on a triangular lattice with one frozen site: the null model for a permanent pin (wave 2; `--validate`) |
| `cone_lattice.py` | Ring-built triangulated discs with prescribed vertex degrees (flat, {3,7}, random cone points): calibration for the wave 6 hyperbolic-disc law (`--validate`, `--calibrate`) |
| `wu_network.py` | Reproduction of Wu-Menichetti-Rahmede-Bianconi (2015) growing geometrical networks, the nearest published relative of `sheet` (side quest) |
| `throat_compare.py` | Throat criticality across substrates (`grown` / `triangular` / `sheet`): one table from the saved FSS CSVs (`--validate`) |
| `portals_on_geometry.py` | The portal program (E1 censorship, E2 tolerance) re-run on substrates with a dimension (`triangular`, `sheet`) against `grown` (plan step 3; `--e1`, `--e2`, `--report`) |
| `dp_round4.py` | `d(p)` fine structure round 4: crossover-form fits vs polynomial detrends on fresh seeds (`--validate`, `--analyze`) |
| `fixed_rules.py` | Wave 4: the fixed-N rules against their literature (`--majority`, `--triadic`, `--br`, `--ricci`, `--squares`, `--ollivier`); labelled experiment dynamics, none registered in `rules.py` (`--validate`) |
| `instruments.py` | Wave 3 instruments with known-answer controls: spectral plateau, Kesten-McKay gap, effective resistance, random sphere triangulation, ball covering (`--spectral`, `--gap`, `--reff`, `--triang`, `--boxes`; `--validate`) |
| `LORENTZIAN_SPIKE.md` | Scoping spike for the causal-event-DAG upgrade (de-toying rung 1): what ports, what doesn't, and the staged plan with kill criteria. Steps 1-5 have since been run (results in the spike's status notes and FINDINGS.md; step 5's barrier checkpoint is `async_barrier.py`, its causal-future-growth half is not yet recorded) |

## Rules

All rules are **local** -- each node only sees its immediate neighbors. Rules can be combined freely.

| Rule | Key | What it does |
|------|-----|--------------|
| Activation spreading | `activation` | Active nodes spread activation to neighbors; active nodes may decay (SIS epidemic model) |
| Edge reinforcement | `reinforcement` | Edges between co-active nodes strengthen; all edges slowly decay (Hebbian learning) |
| Majority vote | `majority` | Nodes adopt the majority state of their neighbors; small noise prevents freezing |
| Random rewiring | `rewire` | Small probability of rewiring edges to random targets, creating small-world structure (destroys geometric/dimensional structure) |
| Shortcut pruning | `prune` | Remove "shortcut" edges (endpoints share no neighbors); grows diameter and can recover latent low-dimensional structure |
| Triadic closure | `triadic` | Rewire edges toward friends-of-friends; raises clustering (but clustering alone does not create dimension -- see `FINDINGS.md`) |
| Geometrize | `geometrize` | Homeostatic local rewiring toward a target degree; preserves geometry within its basin but does not nucleate it from disorder |
| Ricci flow | `ricci` | Forman-Ricci curvature flow (rewire shortcuts toward triangles); confirms the bootstrapping barrier -- raises clustering but cannot grow extent from an expander |

See [FINDINGS.md](FINDINGS.md) for what these rules do to *dimensional* structure (emergence experiments).

## Measurements

- **Correlation function** C(r): state correlation between nodes at graph distance r
- **Agreement fraction**: how often distant node pairs share the same state vs. random baseline
- **Domain detection**: coherent regions of same state, largest domain size
- **Clustering coefficient** over time
- **Largest connected component** fraction
- **Local effective dimension** d_eff(v): estimated from geodesic ball growth |B(v,r)| ~ r^d (see `dimension.py`)
- **Dimensional coherence** R^2: how cleanly each node fits a power-law ball growth

## Usage

### Single run

```bash
# NetworkX backend (up to ~10K nodes)
python simulation.py --nodes 1000 --steps 1000 --rules activation majority --seed 42

# Fast sparse backend (up to ~500K nodes)
python simulation_fast.py --nodes 50000 --steps 2000 --rules activation reinforcement --seed 42
```

### Analyze and visualize

```bash
python measure.py results/run_TIMESTAMP.pkl
python visualize.py results/run_TIMESTAMP.pkl
```

### Animate

```bash
# Watch activation + majority vote evolve live
python animate.py --nodes 300 --steps 400 --rules activation majority --seed 42

# Save as GIF
python animate.py --nodes 500 --steps 600 --rules activation reinforcement --save anim.gif

# All four rules, scale-free topology, 20 fps
python animate.py --nodes 400 --steps 500 --topology scale_free --rules activation reinforcement majority rewire --fps 20 --save emergence.gif
```

The animation shows a dark-themed dashboard with the graph on the left (active nodes glow orange, edges thicken between co-active pairs) and metric sparklines on the right.

### Showcase animations

```bash
python showcase.py             # generate all 10 showcase GIFs → showcase/
python showcase.py --pick 1 3  # just epidemic + majority-vote
python showcase.py --list      # describe all available showcases
```

Ten showcases in all. Seven are pre-tuned animations, one for each rule (epidemic spreading, Hebbian reinforcement, majority-vote domains, small-world rewiring), one per notable topology (scale-free hubs, random baseline), and one combining all four rules to show full emergence. Three more (#8-10) are *traversal* showcases driven by `traverse.py` (see below).

### Graph traversals

Where `animate.py` shows the *rules* evolving a graph's state, `traverse.py`
animates a *traversal* of a fixed graph -- either a walk spreading from a seed
node, or the geodesic ball the dimension estimator grows. It takes a
`results/*.pkl` (traverse a real run's final graph) or builds one from
`--topology`.

```bash
# Walk diffusion: classical (diffusive) vs quantum (ballistic) side-by-side
python traverse.py --mode walk --topology grown --nodes 600 --seed 0 --save walk.gif

# Ball growth: the estimator's BFS, with a live log|B| vs log r panel that
# calls the real local_dimension() -- watch d_eff lock in at ~2 on a lattice
python traverse.py --mode ball --topology lattice --nodes 2500 --seed 0 --max-radius 12 --save ball.gif

# ...or never define on an expander (ball engulfs the graph in a few hops)
python traverse.py --mode ball --topology random --nodes 2000 --seed 0 --max-radius 8

# Traverse a completed simulation instead of a fresh topology
python traverse.py results/run_TIMESTAMP.pkl --mode walk
```

The spring layout is for display only -- no node coordinates feed any rule, so
the no-baked-in-geometry invariant holds. The ball-growth panel reports
**undefined** wherever there is no genuine power-law regime (too small a graph,
or an expander), so what you watch is the honest estimator verdict, not a
forced number.

### Dimension analysis

```bash
# Validate the estimator against graphs of known dimension (no run needed)
python dimension.py --validate

# Analyze local effective dimension from a completed run
python dimension.py results/run_TIMESTAMP.pkl

# Use fast sparse backend with custom radius
python dimension.py results/run_TIMESTAMP.pkl --fast --max-radius 6 --samples 300

# Visualize dimension map and histogram
python visualize.py results/run_TIMESTAMP.pkl --dimension
```

The estimator uses a finite-size-corrected log-log fit and only reports `d_eff`
where ball growth is genuinely polynomial; small-world / expander graphs have no
such regime, so their dimension is reported as **undefined** rather than a
fabricated number. The fraction of dimension-defined nodes (`defined_frac`) is
itself a signal -- on the small-world default topologies it should be ~0, and any
rise over time is evidence of emergent geometric structure. The `lattice`
topology is the one default where dimension is well-defined (`d_eff ≈ 2`).

### Temporal dimension tracking

```bash
# Does a 2D lattice keep its dimension under a rule, or lose it?
python track_dimension.py --topology lattice --rules majority --steps 200   # preserved
python track_dimension.py --topology lattice --rules rewire   --steps 200   # destroyed

# Emergence: shortcut-pruning recovers the latent ~1D ring of a small-world graph
python track_dimension.py --topology small_world --rules prune --steps 360 --max-radius 10

# A grown graph (NOTE: `grown` has no dimension -- the reading depends on --max-radius;
# see FINDINGS.md, audit of 2026-09-26)
python track_dimension.py --topology grown --rules majority --steps 100 --max-radius 10
```

Measures the dimension field at t=0 and every `--track-interval` steps, plotting
`defined_frac`, the `d_eff` distribution, and dimension composition over time.
Use `--max-radius` to set a measurement radius large enough to resolve emergent
(high-diameter) structure. See [FINDINGS.md](FINDINGS.md) for results.

### cap → dimension scaling (does the grown law hold at scale?)

```bash
# Does grown's cap->dimension law plateau as N grows? (caps 6/7/8)
python cap_dimension_scaling.py --caps 6 7 8 --nodes 2000 5000 10000 20000 50000 --seeds 3

# Push a single cap to large N to test convergence
python cap_dimension_scaling.py --caps 8 --nodes 50000 100000 200000 --seeds 3
```

Measures the dimension field at a fixed radius across N and reports whether
`d_eff(N)` plateaus. It does (cap 6→~2.2, 7→~3.0, 8→~3.6 at radius 10) -- but
**these are fixed-window readings, not dimensions**: `grown` has exponential
ball growth, and the same estimator reads 1.7 at radius 6 and 3.9 at radius 32
(`window_stability.py`). See [FINDINGS.md](FINDINGS.md) → "Audit of
2026-09-26/27".

### Quantified bootstrapping barrier

```bash
# Measure extent (diameter) vs rewiring steps and vs N; fit extent ~ N^alpha
python barrier_scaling.py --nodes 1000 2000 4000 8000 16000 --seeds 3 --steps 200
```

Starts each rewiring rule (`triadic`, `geometrize`, `ricci`) from a random
expander, with a 2D `lattice` positive control and the unrewired random graph
as baseline. Finding: the rewiring rules stay at **α ≈ 0.13** (extent ~ log N,
like the expander) while the lattice control gives **α = 0.5** (true 2D) — local
rewiring crumples rather than unfolds, and the gap widens with N. This turns the
bootstrapping barrier from an asserted claim into a measured obstruction
exponent. See [FINDINGS.md](FINDINGS.md) → "Quantified barrier."

### Finite-size scaling (phase transitions)

```bash
# Validate the FSS machinery on the majority-vote/Ising transition (q_c ~ 0.08)
python ising_sweep.py --sides 16 24 32 --seeds 4 --collapse

# Quick smoke run
python ising_sweep.py --quick

# The actual (Z2-biased) majority rule, for comparison -- shows no clean transition
python ising_sweep.py --model project --noise-max 0.6
```

Sweeps a noise grid across lattice sizes and computes the order parameter,
susceptibility, and Binder cumulant; the Binder-curve crossing locates the
critical point and `--collapse` overlays a 2D-Ising data collapse. This is the
validation step before applying finite-size scaling to hunt for *novel*
transitions (e.g. shortcut-density → dimensional onset under `prune`). See
[FINDINGS.md](FINDINGS.md) → "Scaling directions."

### prune as a tunable-dimension knob

```bash
# Sweep shortcut density p x N; map d(p) and test crossover-vs-transition
python prune_dimension.py --nodes 2000 8000 32000 --seeds 3
python prune_dimension.py --validate-real        # ER-control reality check
```

The `prune` phase-transition hunt (step 3) came back negative — and that *is*
the finding. Pruning a Watts-Strogatz ring to convergence does not switch
dimension on at a critical `p`; instead `p` tunes the pruned dimension
**continuously** from ~1 (ring) to ~2 (mesh), N-independently. It is a
**crossover, not a critical point**: the peak slope `max|dd/dp|` stays flat
across 16× in N (no diverging response for finite-size scaling to latch onto),
so there are no exponents to extract. An Erdős–Rényi control at matched mean
degree confirms the dimension is real geometry, not a low-degree artifact. So
`prune` is a third continuum dimension knob alongside the `grown` cap. See
[FINDINGS.md](FINDINGS.md) → "prune dimensional onset."

### Spatial coherence of the dimension field

```bash
# Validate Moran's I on known fields, then measure field coherence
python coherence.py --validate
python coherence.py --nodes 5000 --cap 6 --seeds 3
```

Moran's I (permutation-tested) asks whether the per-node `d_eff` field is
spatially smooth or just noise. Finding: on `grown` the field is defined almost
everywhere and **strongly coherent** (I≈0.88, z≈87) — emergent dimension forms
contiguous phases, not scattered noise — and the coherence tracks extent under
the rules (preserved by `prune`, destroyed by `rewire`). On an expander the
field is mostly undefined, so coherence is reported N/A rather than over-claimed.
See [FINDINGS.md](FINDINGS.md) → "Spatial coherence."

### Portal experiments (shortcuts vs. geometry)

```bash
# Survival curve: coherence of the d_eff field vs. number of injected portals
python shortcut_tolerance.py --nodes 2000 5000 10000 --seeds 3

# Censorship: prune/ricci/triadic+prune vs. portals of graded advantage
python shortcut_censorship.py --nodes 2000 --shortcuts 40 --steps 120 --seeds 3

# Walkers: who actually benefits from a portal?
python shortcut_walkers.py --validate          # check the horizon-free observable
python shortcut_walkers.py --nodes 1500 --seeds 20
```

Every script takes `--quick` for a smoke run and `--seed`; max_radius for the
tolerance measurement is calibrated on the portal-free base graph and held
fixed (see the module docstring for why).

The walkers driver reports two *horizon-free* quantities in matched units — the
classical stationary occupancy `π(target) = deg(target)/2|E|` and the exact CTQW
infinite-time average `P̄` — plus, as a labelled transient diagnostic only, the
peak transfer over `(0, --t-max-factor × d]`. Prefer `P̄`: peak gains shrink as
the window grows, so they are not a well-defined quantity (the driver flags
peaks that land at the end of the grid). `--generators adjacency laplacian` runs
both Hamiltonians on the same graphs as a degree-artifact cross-check. `P̄` costs
a dense eigendecomposition, so keep N to a few thousand. Results:
[FINDINGS.md](FINDINGS.md) → "Portal experiments."

### Quantum walk analysis

```bash
# Self-check the matrix walks against known graphs (no results file needed)
python braket_walks.py --validate

# Compare continuous-time quantum walks to classical walks on sampled subgraphs
python braket_walks.py results/run_TIMESTAMP.pkl --samples 5 --subgraph-size 32

# Show plots interactively instead of saving to plots/
python braket_walks.py results/run_TIMESTAMP.pkl --show
```

Matrix-based CTQW (via `scipy.sparse.linalg.expm_multiply`) compared against classical
random walks; high total-variation distance flags structure (bottlenecks, symmetries)
that classical walks miss. Runs on the core dependencies -- no Amazon Braket SDK needed.

### Parameter sweep

```bash
python sweep.py \
    --nodes 1000 5000 \
    --topologies small_world scale_free random \
    --rules "activation" "activation majority" "activation reinforcement" \
    --steps 2000 --seeds 5 --jobs 4
```

Results are saved to `results/sweep_TIMESTAMP.csv` with a summary of which configurations showed interesting emergent behavior.

## Graph Topologies

Seven initial topologies are available via `--topology` in `simulation.py` / `simulation_fast.py` (`animate.py` accepts only the first four):

- `small_world` -- Watts-Strogatz (default, k=6, p=0.1)
- `scale_free` -- Barabasi-Albert preferential attachment
- `lattice` -- 2D grid
- `random` -- Erdos-Renyi
- `grown` -- degree-capped frontier growth (`k` = degree cap). Triangle-rich locally, tree-like globally (exponential ball growth, diameter ~ log N): it has **no dimension**; the cap tunes a growth rate. ~0.8% of cap-6 seeds go extinct below 20 nodes (a warning is raised)
- `triangular` -- triangular lattice, the flat reference with a sheet interior's local structure (degree 6, every edge in two triangles); `n_nodes` is rounded down to the largest (s+1)^2 that fits
- `sheet` -- `sheet_growth.grow_sheet` with closure degree c = `k` (6 = flat) and beta fixed at 3: a two-dimensional disc, with its tree-like crossover far above any size used here

## Goals

1. **Small scale (1K nodes)** -- Verify rules work, debug
2. **Medium scale (100K nodes)** -- Look for emergent patterns (use `simulation_fast.py`)
3. **Large scale (1M+ nodes)** -- GPU acceleration, serious exploration (see `SCALING.md`)

The `sheet` growth program already reaches 2^20-2^22 nodes without a GPU: its drivers (`sheet_growth.py`, `sheet_variants.py`, `sheet_crossover.py`, `boundary_law.py`, `repair_rules.py`) are standalone generators, not rule simulations.


