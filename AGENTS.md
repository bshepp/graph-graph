# AGENTS.md

Guidance for AI coding agents working in `graph-graph`. Read [README.md](README.md) first
for the full project tour, rule catalog, CLI examples, and topology list.

## What this project is

A research sandbox for the question: *do simple local graph rules produce emergent
structure at scale?* See [README.md](README.md#philosophy) and
[DIMENSIONAL_COHERENCE.md](DIMENSIONAL_COHERENCE.md) for the framing.

The orientation matters when proposing changes: this repo deliberately avoids
hand-coded physics, baked-in spatial coordinates, or pre-programmed correlations.
**Emergence first, physics (maybe) later.** Do not add features that contradict this
(e.g. computing things from "node positions" — there are none).

## Architectural invariants

- **Rules are strictly local.** Every function in [rules.py](rules.py) may only read a
  node's own state and its immediate neighbors (and incident edge weights). No global
  reductions, no distance-`r>1` lookups inside a rule. New rules must follow this.
- **Two simulation backends, the same rules.** [simulation.py](simulation.py) is
  the NetworkX reference (≤~10K nodes). [simulation_fast.py](simulation_fast.py) is the
  sparse-matrix vectorized path (≤~500K nodes) — see [SCALING.md](SCALING.md). When you
  change a rule, update **both** backends and run `python simulation_fast.py --validate`.
  They are never bit-identical for a seed (different RNG order): deterministic rules agree
  exactly, random ones statistically, and the batched `triadic` builds clustering 2-6% more
  slowly than the sequential reference (a bounded, documented difference).
- **Determinism via `--seed`.** Every entry-point CLI accepts `--seed`; reproducibility
  matters for this project. New scripts should do the same and seed both `random` and
  `numpy.random`. (Known gaps, not yet fixed: `measure.py` and `visualize.py` sample with
  unseeded `np.random.choice`; `causal_dag.py` and `showcase.py` have no `--seed`.)
- **Snapshots are opt-in.** `run_simulation(..., snapshot_interval=0)` is the default
  to keep memory bounded. Don't flip this default; large runs will OOM.

## File map (delta from README)

The [README project structure table](README.md#project-structure) is authoritative.
Beyond that:

- No `tests/`, no `pyproject.toml`, no linter config — this is a script-first repo.
- Run artifacts go to `results/` (`run_TIMESTAMP.pkl`, `sweep_TIMESTAMP.csv`); plots
  go to `plots/`; curated demo GIFs go to `showcase/`. Treat these as outputs, not
  source.
- Pre-registrations live in `docs/superpowers/specs/` (frozen before data; results go to
  [FINDINGS.md](FINDINGS.md), open design forks to [BRANCHES.md](BRANCHES.md)).
- [SHEET.md](SHEET.md) is the standalone account of the `sheet` line (the rule, the lost
  race, curvature, the repair rules). FINDINGS.md is the running log and is not rewritten:
  later results revise earlier text with dated inline notes. When a result lands, add its
  FINDINGS section, update the BRANCHES rows it touches, bring SHEET.md up to date if it
  changes the `sheet` line, and add a README table row for any new script.
- GPU / quantum extras in [requirements.txt](requirements.txt) are commented out
  intentionally. Don't enable them without an explicit ask.

## Running things (Windows / PowerShell)

The shell here is PowerShell 5.1. Chain commands with `;`, never `&&`. All entry
points are plain `python <script>.py --help`-style CLIs documented in
[README.md § Usage](README.md#usage). Pick the backend by scale:

| Nodes | Use |
|-------|-----|
| ≤ 10K | `python simulation.py …` |
| 10K – 500K | `python simulation_fast.py …` |
| > 500K | Not supported yet — see [SCALING.md](SCALING.md) before adding code |

This limit is for rule simulation (`simulation*.py`). The `sheet` growth drivers
(`sheet_growth.py`, `sheet_variants.py`, `sheet_crossover.py`, `boundary_law.py`,
`repair_rules.py`) are standalone generators
that routinely reach 2^20–2^22 nodes.

Analysis scripts (`measure.py`, `visualize.py`, `dimension.py`) all take a
`results/run_TIMESTAMP.pkl` path as their first positional arg.

## Conventions when editing

- Python 3.10+ syntax is fine (`int | None` unions are already used).
- Type hints on public functions, NumPy-style docstrings, `tqdm` for long loops —
  match the existing style in [simulation.py](simulation.py) and [rules.py](rules.py).
- New rules: add to [rules.py](rules.py), register in the `RULES` dict, implement the
  vectorized version in [simulation_fast.py](simulation_fast.py), and expose via the
  `--rules` CLI flag. Add a one-line entry to the rules table in
  [README.md](README.md#rules).
- New `sheet` rule variants: add a default-off name to `VARIANTS` in
  [sheet_growth.py](sheet_growth.py) and branch on it inside `grow_sheet`; report it under
  its own name, never as `sheet`. The default generator must stay bit-identical
  (`python sheet_variants.py --validate` checks it), and the rejection-free sampler must
  still see every valid event (`python sheet_sampler_audit.py --only VARIANT`). Growths
  that back a claim are pre-registered first, with seeds, sizes and readings frozen;
  pilots use separate seeds and are disclosed.
- New measurements live in [measure.py](measure.py); new plots in
  [visualize.py](visualize.py). Don't inline analysis into the simulation loop.
- No `pytest` suite — validate changes by running a small reproducible CLI
  invocation (e.g. `python simulation.py --nodes 200 --steps 100 --seed 0`) and
  inspecting the printed metrics / generated pickle. Most drivers ship `--validate`
  (known-answer controls); run the one for any module you touch. Key ones:
  `dimension.py` (estimator vs. graphs of known dimension), `window_stability.py`,
  `braket_walks.py` (walks vs. analytic expectations), `async_engine.py`,
  `causal_sets.py`, `sheet_growth.py`, `sheet_variants.py` (default generator
  unchanged), `boundary_law.py` and `repair_rules.py` (event tracking leaves the growth
  unchanged and matches direct counts), and `simulation_fast.py` (fast rules vs. the
  NetworkX reference).

## Pitfalls

- **A `d_eff` is not a dimension until it is window-stable.** `dimension.py` gates on
  it per node and reports a field-level `window_stable` in `dimension_stats`; read that,
  not `defined_frac` alone. The gate only sees the radii it is given (radius 10 misses
  exponential growth slower than base ~1.2), so run `window_stability.py` on any new
  graph family before quoting a dimension for it. `grown` has none (FINDINGS.md, audit
  of 2026-09-26).

- Importing `simulation_fast` pulls in `scipy.sparse`; keep `simulation.py` free of
  sparse-only deps so the slow path stays minimal.
- `create_initial_graph` lives in [simulation.py](simulation.py) and is reused by the
  fast backend — don't duplicate it.
- The `lattice` topology silently rounds `n_nodes` down to the nearest perfect square
  (`int(sqrt(n))**2`). Mention this if a user reports "wrong node count".
- `braket_walks.py` runs entirely on the core deps (scipy/networkx/matplotlib) — its
  CTQW is matrix-based (`scipy.sparse.linalg.expm_multiply`), **not** circuit-based. The
  Amazon Braket SDK is *not* required; it appears only in deferred comments for a future
  hardware path. Still treat the module as experimental and don't import it from core
  modules.
- **Always pass `weight=None` to `nx.to_scipy_sparse_array`** when you want the
  *structural* adjacency. Edges carry `weight` (0.5 initially, mutated by
  `reinforcement`), and the default uses it — so omitting the flag silently gives a
  weighted matrix. This fails quietly rather than loudly: it scales results by a
  plausible-looking constant instead of raising. Every existing call-site passes it,
  except `simulation_fast.py`'s intentionally weighted `FastGraph.weights` matrix.
- **`scipy.sparse.linalg` routines consume the global numpy RNG** (`expm_multiply` calls
  `onenormest`, which samples). Any driver that interleaves such a call with
  RNG-dependent graph construction is silently non-reproducible, and its results will
  depend on how many conditions you happen to be running. Decide all random structure
  *before* the first solver call, then verify by re-running a subset and checking the
  shared rows are bit-identical. This bit `shortcut_walkers.py` (see FINDINGS.md "3b").
