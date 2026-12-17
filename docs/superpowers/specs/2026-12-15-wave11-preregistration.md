# Pre-registration — wave 11: does the history of unpaired cones set the boundary's length?

**Date:** 2026-12-15, reviewed and approved by the owner 2026-12-16. **Status:**
PRE-REGISTRATION, committed before any registered growth.

## The question

Wave 10 left two things open (BRANCHES, `disloc` row):

- **(b)** At beta 0.75 the boundary lengthens faster than sqrt(N). Is that net curvature, or
  roughness (for example strain from the bound 5-7 pairs)?
- **(a)** Does beta 1.0 go the same way at a larger size?

This wave tests (b) directly. It answers (a) only by measuring the rate that drives the
effect, because growing beta 1.0 large enough to see it is out of reach (see "Why not a
bigger beta 1.0 run").

## The law under test

A front that advances evenly lengthens by its total turning. Gauss-Bonnet fixes the turning
of a triangulated disc: 2 pi, plus pi/3 for each interior degree-7 node net of degree-5
nodes. With n(N) the net count at size N:

    history law    B(N)^2 = b0^2 * (N + (1/6) * integral of n dN)

b0 is read at N = 2^14 from the same growths with the same law, pooled over the cell.
Nothing is fitted at the sizes tested. Two rivals are printed beside it: the **snapshot** law
B^2 = b0^2 N (1 + n/12), which uses only the final count, and the **flat** law
B^2 = b0^2 N. The law assumes an even advance and a smooth front; it has no term for
roughness, so roughness that grows with N shows up as B above the prediction.

## What happened before this file (disclosed in full)

1. **Post hoc, on banked CSVs.** The snapshot law came first (2026-12-15, b0 = 4.10 read off
   the flat growths), then the history law, with n known only at octaves (trapezoid rule).
   Observed / predicted at the largest size, history law:

   | cell | mean [range] | flat law |
   |---|---|---|
   | `relief`, waves 6 and 8, beta 0.75-1.5, 2^21 (six cells) | 0.989-1.015 | 1.71-9.40 |
   | `disloc` beta 0.75, wave 10, 2^22 | 0.989 [0.960, 1.030] | 1.363 |
   | `disloc` beta 0.5, wave 10, 2^20 | 1.053 [0.997, 1.098] | 1.814 |
   | `disloc` beta 0.5, wave 10, 2^22 | 1.082 [1.016, 1.165] | 2.865 |

   These are why the predictions below are not 50/50. This wave is a confirmation on fresh
   seeds with exact tracking, not a discovery.
2. **Code.** `boundary_law.py` tracks n and B at every event without touching the random
   stream. `--validate` passes. On wave 10's seed 1100 it reproduces the banked octave counts
   exactly at both betas (2^12 to 2^16).
3. **Pilots, never registered:** `disloc` seed 30 to 2^17 (timing only); `relief` beta 1.0 and
   `disloc` beta 0.5, 0.75 and 1.0, seeds 40-41 to 2^16, read with b0 at 2^12.
   At that size the control read 0.992, and beta 0.75 read 1.028 with a curvature share of
   0.58, which is MIXED, not the call below. Two growths with about one leftover cone each
   cannot settle it, but it is the one result here that leans against the prediction. The
   pilots' c was 2.6e-3, 6.7e-4 and 2.2e-4 at beta 0.5, 0.75 and 1.0, and the slopes read
   SHALLOWER. Seed 42 (`disloc` beta 0.75 and 1.5, 2^16 to 2^19) was grown for time and
   memory only.
4. **Two readings changed because of the pilots.**
   - A verdict on whether the 5s sitting outside their 7s accounts for the leftover was
     dropped. The offset is real (about +0.9 hops) but predicts 2.2-2.4 times the measured
     leftover. It stays as a descriptive line. It could not explain an excess over the law in
     any case: the net count already includes it.
   - "Is the leftover above zero at beta 1.0?" was dropped as empty. Every degree-5 closure
     spends a credit made by a 7, so n is never negative and is positive whenever any credit
     waits. The question with content is whether it keeps pace with the boundary.

## Growths

Seeds 1200 and up, never used before. 72 growths, all on the owner's workstation:

| variant | beta | seeds | size | role |
|---|---|---|---|---|
| `relief` | 1.0 | 1200-1207 | 2^20 | control: curvature known to dominate |
| `disloc` | 0.5 | 1200-1207 | 2^20 | where the law already looks short |
| `disloc` | 0.75 | 1200-1207 | 2^22 | the main test |
| `disloc` | 1.0, 1.25, 1.5 | 1200-1215 | 2^20 | the leftover's rate |

`python boundary_law.py --scan`, estimated at about 3 hours. The scheduler is memory-aware:
low-priority workers, at most 10 growths at once and at most two of the 2^22 ones, and a
growth starts only if 6 GB would stay free once every running growth reaches its measured
peak (1.35 GB per 2^20 nodes). The run stops if free memory falls below 4 GB. A growth is a
pure function of its variant, beta, seed and size, so an interrupted one is grown again with
`--resume`, which changes no result; any stop is reported.

*Amendment, 2026-12-16, before any registered growth finished (scheduling only; growths,
readings and predictions unchanged).* The run was launched at 23:04 and stopped itself at
23:14 under the 4 GB rule when another program on the workstation took about 9 GB. Two
growths were in progress; neither had written a row and nothing was read. The rule is now to
yield: below 4 GB the newest growth is dropped and requeued, and nothing new starts for five
minutes. The number of yields is reported.

*Second amendment, 2026-12-16, before any registered growth finished (venue only).* The owner
approved cloud compute, and the workstation could hold only one 2^22 growth at a time, so all
72 growths run instead on one EC2 r7a.8xlarge (32 cores; Python 3.12, numpy 2.4.2) from commit
f8f41b4, `--scan --jobs 32 --jobs-large 8`, from 07:25 UTC on 2026-12-17. The eight pilot
growths were first repeated there and matched the workstation's exactly. The local relaunch
was stopped with no row written.

## Frozen readings (`python boundary_law.py --read CSV`)

- **Gate 1:** no growth stalls, and the tracked B, 5s and 7s equal the final graph's in every
  growth. A failure is reported and the affected growths are not read.
- **W11-a, history law, per cell:** Q = observed / predicted B at the final size. HOLDS if
  the mean is within 3% of 1 and at least 7/8 of growths are within 7%; otherwise SHORT (mean
  above 1.03: the boundary is longer than curvature gives), LONG (below 0.97) or SCATTERED.
- **Gate 2:** the `relief` control must read HOLDS, or the `disloc` verdicts of W11-a and
  W11-b are UNREAD.
- **W11-b, beta 0.75 at 2^22:** the curvature share is the predicted excess of B^2 over flat,
  divided by the observed excess. CURVATURE if 0.8-1.25; ROUGHNESS if below 0.5; else MIXED.
  Separately, HISTORY or SNAPSHOT, whichever has the smaller rms log error.
- **W11-c, the leftover c** (mean of n/B over the growth, 2^16 to 2^20), per `disloc` beta
  except 0.75, which is read over the same sizes of its longer growths: late / early is c over
  2^18-2^20 against 2^16-2^18. SHRINKING below 0.7; BOUNDARY-PROPORTIONAL 0.7-1.4 (wave
  10's band); GROWING above. Across the five betas, the slope of ln c on beta minus the slope
  of ln(cone density): SAME CLOCK within 0.6, else SHALLOWER or STEEPER, with a bootstrap
  interval over growths.
- **Descriptive, no verdict:** the 5-7 offset; the law in the cells at beta 1.0 and above,
  where the excess is too small to tell it from flat; and the forecast size at which each
  beta would read "crossed" under wave 10's rule if n = cB continued.

## Predictions

| reading | call | confidence |
|---|---|---|
| Gate 1 / Gate 2 | PASS / HOLDS | 97% / 93% |
| W11-a beta 0.75 | HOLDS | 75% |
| W11-a beta 0.5 | SHORT | 75% |
| W11-b | CURVATURE; HISTORY | 80%; 85% |
| W11-c beta 0.5 / 0.75 / 1.0 / 1.25 / 1.5 | BOUNDARY-PROPORTIONAL in each | 80 / 75 / 75 / 65 / 50% |
| W11-c slopes | SHALLOWER | 80% |

The beta 1.5 cell has only about 13 cones per growth, so its ratio is noisy; that is the
reason for 50%, not a belief that it differs.

## What I will say for each outcome

- **HOLDS and CURVATURE at 0.75:** the lengthening is net curvature from the leftover cones,
  and no separate strain effect is needed at that beta. FINDINGS' wave 10 text is then
  revised on registered evidence, not only post hoc.
- **SHORT or ROUGHNESS at 0.75:** the post hoc agreement did not survive fresh seeds, and the
  strain candidate is live again.
- **SHORT at 0.5:** something beyond net curvature lengthens that boundary. This wave
  measures its size and does not identify it.
- **BOUNDARY-PROPORTIONAL at beta 1.0 and above:** nothing in the sizes read suggests a flat
  phase. With the law, the crossover is delayed at every beta tested. The wording stays
  "expected to cross": no growth at those betas will have crossed.
- **SHRINKING at any beta of 1.0 or above:** a flat phase is possible there, and the forecast
  for that beta is withdrawn.

## Why not a bigger beta 1.0 run

With c between 1.5e-4 (scaled from cone density) and 2.7e-4 (9 leftover cones in wave 9's
eight growths), the law forecasts a four-octave ratio of 1.10-1.19 at 2^24. Flat is up to
1.15 and crossed is above 1.3, so that run would most likely read flat or undecided whether or
not beta 1.0 eventually crosses. The forecast crossing is near 2^25-2^27.

## Reporting

A FINDINGS subsection ("Wave 11"), each verdict as frozen here, misses named; BRANCHES'
`disloc` row updated, including its "68 unpaired cones" wording. Limits stated: one variant
plus one control; eight or sixteen seeds per cell; the law is tested only where an excess
exists (beta 0.5 and 0.75); anything past 2^22 is extrapolation.
