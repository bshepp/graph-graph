# Pre-registration — wave 12: can a rule with no memory do what `disloc`'s credit does?

**Date:** 2026-12-18. **Status:** PRE-REGISTRATION, committed before any registered growth.
Written and run overnight on the owner's instruction to continue ("continue as long as you
feel comfortable", 2026-12-17). The owner has not reviewed this file before the run. Wave 11's
was reviewed first; this one was not, and the results should be read with that in mind.

## The question

BRANCHES, "An emergent cancellation rule": `disloc` keeps the plane by pairing every
degree-7 cone point with a degree-5 point, but its credit is a conservation law written into
the rule by hand. A credit has an identity, is carried along the boundary, and is spent once.
Is there a strictly local rule with no such record that keeps the plane?

Four candidates are tested, all on top of `relief`. None keeps any record of past events. A
node's only state is whether it has closed, and a closed node's degree never changes.

**Compensate (three readings of one idea).** A closable boundary node at degree 5 closes
early, at the closure rate, when it sees an unpaired degree-7 node beside it. The three differ
only in what "unpaired" reads:

- `bind1` (one hop): its own closed neighbours include more 7s than 5s.
- `bind` (two hops): one of its closed neighbours is a 7 with no closed 5 beside it.
- `bindc` (the local cluster): one of its closed neighbours is a 7 whose cluster holds more
  7s than 5s. A cluster is the set of closed 5s and 7s connected through each other, followed
  to at most 64 nodes; in the pilots it is two to four nodes.

**Remove (`zip`).** A boundary node that has reached degree 7 closes by merging its two link
ends into one node instead of joining them with an edge. The node itself then closes at
degree 6 and no cone forms. The merge is refused, and the node closes as in `relief`, when
the merged node would have degree above 7.

Why a merge is the natural repair: the lost race is one lattice site filled twice. Two
neighbouring boundary nodes that are each one triangle short of full have the same empty site
in their gaps. An attachment on either side fills it, and the rule cannot know the two new
nodes are the same place. In any flat layout the two link ends of a boundary node with seven
neighbours coincide. Merging them undoes the double filling. A merged degree of 7 is a full
turn, which is why 7 is the limit; above it the overlap is more than one site and the merge
would not be flat either.

What `zip` changes about the model: nodes can be merged, so the node count is no longer
monotone, and a merged node's id is retired (as in `detach`). It reads the same things a
closure reads: the link ends' degrees and their common neighbours. The merge is legal exactly
when the existing no-pinch test passes. It uses no coordinate.

## What happened before this file (disclosed in full)

1. **Design order.** `bind1` was written first and failed on its first growth (seed 9000,
   beta 0.5): 48 fives for 36 sevens by 3,173 nodes, and the sheet closed up. A new 7 has
   three boundary neighbours, two of them not adjacent, so a node reading one hop cannot see
   that the 7 already has a partner. `bind` followed. A rehearsal then showed that three
   quarters of `bind`'s leftover is one 5 serving two neighbouring 7s (an early closure often
   raises its own link end to 7, and that new 7 already has a 5 beside it). `bindc` was
   written for that. `zip` was written alongside `bind`.
2. **Code and checks.** All variants are default-off in `sheet_growth.grow_sheet`; the
   default generator is bit-identical (`sheet_variants.py --validate`). The sampler audit
   finds no valid event without a live entry in about 27,000 draws for each new variant.
   `repair_rules.py --validate` passes, including: every new variant is bit-identical to
   `relief` in a growth where no node reaches degree 7. Eight pilot growths (seeds 9300-9301)
   are identical on the workstation and on the instance in every field.
3. **Pilots, never registered** (seeds 9000-9301; none is reused below):
   - Workstation, 16,384 nodes, four seeds, beta 0.5. Cones per growth: `relief` 82,
     `disloc` 108 with 107.5 fives, `bind` 106 with 101 fives, `zip` 0 (105 merges).
     `zip` at beta 0, 0.125, 0.25, 0.375: 355, 103, 11.8 and 0.5 cones.
   - Instance, 2^18 nodes, seeds 9000-9003 (ratio is B/sqrt(N) over its 2^16 value):

     | cell | cones | net | ratio | reading |
     |---|---|---|---|---|
     | `relief` 0.75 / 1.0 | 339 / 71 | same | 1.85 / 1.64 | crossed 4/4, 4/4 |
     | `disloc` 0.5 / 0.75 | 1902 / 418 | 8.0 / 1.2 | 1.19 / 1.06 | neither 4/4; flat 4/4 |
     | `bind` 0.5 / 0.75 / 1.0 | 1797 / 379 / 80 | 68.8 / 4.5 / 0.0 | 1.65 / 1.12 / 1.00 | crossed 4/4; flat 3/4; flat 4/4 |
     | `zip` 0.375 / 0.5 / 0.75 | 11.8 / 1.0 / 0 | same | 1.25 / 1.03 / 1.00 | neither 4/4; flat 4/4; flat 4/4 |

     `bind` at closure rate 16 instead of 1 changed little (unpaired 3.0% against 3.8% at
     beta 0.5), so only rate 1 is registered. `zipbind` (both rules) at beta 0.375 was no
     flatter than `zip` (net 7.0 against 11.8, ratio 1.26 against 1.25, one growth with a
     dead pair); it is not registered.
   - Instance, `zip` grown to its first failure, cap 2^19, seeds 9100-9115:

     | beta | failed | failures per node | merges per node |
     |---|---|---|---|
     | 0.25 | 16/16 | 4.1e-4 | 2.6e-2 |
     | 0.3125 | 16/16 | 1.7e-4 | 2.0e-2 |
     | 0.375 | 16/16 | 3.6e-5 | 1.5e-2 |
     | 0.4375 | 16/16 | 8.0e-6 | 1.0e-2 |
     | 0.5 | 10/16 | 1.9e-6 | 7.2e-3 |

     Slope of ln(failures per node) on beta: -21.8 +- 1.3. Slope of ln(merges per node):
     -5.51 +- 0.07. Ratio 3.95. 73 of 74 first failures were refused merges and one was a
     dead pair. Weibull shape of the size at first failure, pooled: 1.19. Merges per node are
     constant in size from 2^14 on.
   - Instance, 2^16 nodes, seeds 9200-9207, beta 0.5 (rehearsal of the full read):
     `bind1` closed up in 2 of 8 and grew on in 6, with 1.27 fives per seven. `bind` net 22.1
     per growth, of which 3.4 can never be paired (every neighbour closed, no 5), 2.4 still
     have a boundary neighbour, and 16 share a 5. `bindc` net 6.4, ratio 1.24 (flat 1,
     neither 4, crossed 3); `disloc` net 3.6, ratio 1.20.
   - Instance, 2^18 nodes, seeds 9000-9003, `bindc` (here the ratio is over four octaves,
     from 2^14, as in the frozen reading; the table above used two): beta 0.5 net 18.8,
     ratio 1.61, crossed 4/4; beta 0.75 net 1.5, ratio 1.05, flat 4/4; beta 1.0 net 0.5,
     ratio 1.01, flat 4/4. Cones unpaired for good: 58 of 7,469 at beta 0.5 (0.78%), 2 of
     1,655 at 0.75, 0 of 310 at 1.0. `bind` at beta 1.0, repeated: 0 of 321, ratio 1.02.
   A first launch of the two instance pilots was stopped within a minute because both wrote
   to one file. Its log lines were seen; the growths are the same ones as in the rerun.
4. **Because of these pilots the predictions are not 50/50.** The registered run repeats
   them on fresh seeds at four times the size, and adds what no pilot reached: `zip` at
   2^22, `zip`'s first failure at beta 0.5625 and 0.625, and every compensating rule at
   2^20.
5. **Three readings changed because of the pilots.**
   - "Dead corner" was first read with wave 1's detector, which also flags a capped node
     that is only waiting for a neighbour to close. It now means a dead pair: two
     neighbouring boundary nodes both at degree 7, each blocking the other for good (wave
     11's finding in `disloc`), checked against a whole-graph scan in `--validate`.
   - `bind1` was going to be read as "closes up". The rehearsal showed 2 of 8. It is read as
     "over-pairs" instead.
   - The leak of the compensating rules is read two ways: the net count, and the cones that
     can no longer be paired, because the net count mixes those with cones still waiting.

## Growths

Seeds 1300-1307 and 1400-1431, never used before. One EC2 c7a.16xlarge (64 cores, 128 GB;
Python 3.12.3, numpy 2.4.2), `python repair_rules.py --scan --jobs 62`, about an hour.

| variant | beta | seeds | size | role |
|---|---|---|---|---|
| `relief` | 0.75, 1.0 | 1300-1307 | 2^20 | control: no repair |
| `disloc` | 0.5, 0.75, 1.0 | 1300-1307 | 2^20 | the hand-written credit, same seeds |
| `bind` | 0.5, 0.75, 1.0 | 1300-1307 | 2^20 | compensate, two hops |
| `bindc` | 0.5, 0.75, 1.0 | 1300-1307 | 2^20 | compensate, local cluster |
| `zip` | 0.5, 1.0 | 1300-1307 | 2^20 | remove |
| `zip` | 0.75 | 1300-1307 | 2^22 | the main test: `disloc` read UNDECIDED here at this size (wave 10) |
| `bind1` | 0.5 | 1300-1307 | cap 2^16 | compensate, one hop |
| `zip`, stopped at its first failure | 0.3125, 0.375 (cap 2^19); 0.4375, 0.5 (cap 2^20); 0.5625, 0.625 (cap 2^21) | 1400-1431 | | the failure rate |

312 growths. A growth is a pure function of its variant, beta, seed, size and stop rule, so
an interrupted one is grown again with `--resume`, which changes no result.

## Frozen readings (`python repair_rules.py --read CSV`)

- **Gate 1:** every growth except `bind1`'s reaches its size or stops at its first failure;
  the final graph is a triangulated disc (Euler characteristic 1, every edge in one or two
  triangles, boundary sum of (4 - degree) equal to 6 + 7s - 5s); the tracked N, B, 5s and 7s
  equal the graph's; a dead pair is present at the end exactly when one was seen forming. A
  growth that fails is reported and not read.
- **W12-a, flat or crossed, per growth at size S:** the reading of waves 6, 9 and 10. Ratio
  = B/sqrt(N) at S over its value four octaves earlier; e = exponent of the centre's
  eccentricity over the last octave. Flat if 0.85 <= ratio <= 1.15 and 0.40 <= e <= 0.60;
  crossed if ratio > 1.3 or e < 0.35; else neither. A cell is FLAT with at least 6 of 8
  growths flat, CROSSED with at least 6 of 8 crossed, else UNDECIDED. Every cell is read at
  2^20; `zip` beta 0.75 is also read at 2^22, and that is its verdict.
- **Gate 2:** `relief` beta 1.0 must read CROSSED, or W12-a is UNREAD.
- **W12-b, what stays unpaired** (`bind`, `bindc`, `disloc`): the net unpaired fraction
  (7s - 5s) / 7s; and how the leftover scales. Late / early is the leftover averaged over
  [N/4, N] against [N/16, N/4], taken per node and per boundary edge. A leftover proportional
  to area reads (1, 2); to the boundary, (0.5, 1). The verdict is AREA or BOUNDARY, whichever
  ratio is nearer 1 on a log scale, if that ratio is within 0.7-1.4; else NEITHER; UNREAD if
  fewer than 6 of 8 growths have a positive early leftover. For `bind` and `bindc`, also the
  fraction unpaired for good: closed 7s with every neighbour closed and no 5 among them,
  over all closed 7s that no longer have a boundary neighbour. Its slope on beta (Poisson
  regression over the betas with at least five such cones): FALLS WITH BETA if the slope plus
  two standard errors is below zero.
- **W12-c, `zip`'s first failure:** a failure is the first cone or the first dead pair.
  Failures per node grown, growths that reach their cap counted as censored, with an exact
  Poisson interval. Poisson regression of failures on beta (log exposure as offset) over the
  betas with at least five failures, at least three betas. The same for merges per node, the
  rate of the lost race itself. Ratio of the two slopes: HIGHER ORDER above 2.5, SECOND ORDER
  1.5-2.5, FIRST ORDER below.
- **W12-d, `bind1`:** OVER-PAIRS if 5s exceed 7s by more than 10% in at least 6 of 8
  growths.
- **Descriptive, no verdict:** wave 11's history law in every cell; the link-end degrees at
  refused merges; the Weibull shape of the size at first failure; growths with a dead pair;
  the sizes at which one failure would be expected at beta 0.75 and above if the fitted law
  continued.

## Predictions

| reading | call | confidence |
|---|---|---|
| Gate 1 / Gate 2 | PASS / CROSSED | 93% / 97% |
| `relief` 0.75 | CROSSED | 99% |
| `zip` 1.0 at 2^20 | FLAT; no cone in any growth | 95%; 90% |
| `zip` 0.75 at 2^22 | FLAT; no cone in at least 7 of 8 | 85%; 80% |
| `zip` 0.5 at 2^20 | not CROSSED; FLAT | 90%; 60% |
| `disloc` 1.0 / 0.75 / 0.5 | FLAT / FLAT / CROSSED | 90% / 55% / 85% |
| `bind` 1.0 / 0.75 / 0.5 | FLAT / not FLAT / CROSSED | 85% / 70% / 95% |
| `bindc` 1.0 / 0.75 / 0.5 | FLAT / not FLAT / CROSSED | 85% / 70% / 90% |
| W12-b `bind` 0.5, `bindc` 0.5 | AREA, AREA | 85%, 80% |
| W12-b `disloc` 0.5, 0.75 | BOUNDARY, BOUNDARY | 80%, 75% |
| W12-b fraction unpaired for good, `bind` | FALLS WITH BETA | 75% |
| W12-c order | HIGHER ORDER | 85% |
| W12-c slope of ln(failures per node) | between -26 and -18 | 75% |
| W12-c first failures that are refused merges | at least 90% | 85% |
| W12-d | OVER-PAIRS | 93% |

`zip` at beta 0.5 is expected to carry two to four cones per growth by 2^20, which the
history law turns into a ratio near 1.08; a growth whose cones come early can pass 1.15.
That is the reason for 60%. `disloc` at beta 0.75 read flat in 7 of 8 in wave 9 with ratios of
1.12-1.15 against the 1.15 limit, hence 55%. The flat reading is sensitive to very few cones:
a disc turns through six sixths of a circle and each unpaired cone adds one more, so a net of
nine cones spread over a growth lengthens its boundary by about a third. That is why `bind`
and `bindc` are called not FLAT at beta 0.75 although their pilots read flat at 2^18: an
area-proportional leak of 1.5 to 4.5 cones there is 6 to 18 at 2^20.

## What I will say for each outcome

- **`zip` FLAT at 0.75 (2^22) and 1.0, and HIGHER ORDER:** a merge with no memory keeps the
  plane further than the hand-written credit does over the sizes read, and its failure rate
  falls several times as fast with beta as the lost race. The wording stays "delayed, not
  prevented": the rate is nonzero at every beta measured, and sizes beyond those grown are
  extrapolation.
- **`zip` not FLAT at 0.75, or cones in several of its growths:** the pilot's rate law does
  not hold at larger sizes. `zip` is then reported at whatever rate is measured, and the
  claim above is withdrawn.
- **SECOND or FIRST ORDER:** `zip` rescales the race more weakly than the pilot suggested;
  the forecast sizes are withdrawn.
- **`bind` or `bindc` AREA:** a compensating rule without memory leaks a fixed fraction of
  its cones. A 7 gets its chance only while it touches the boundary; the credit's transport
  along the boundary is what `disloc` adds.
- **`bind` or `bindc` BOUNDARY:** I was wrong about the leak, and at these sizes the rule
  does what the credit does without the record.
- **`bind1` does not over-pair:** the one-hop failure was a small-sample accident, and the
  claim about reading distance is withdrawn.

## Reporting

A FINDINGS subsection ("Wave 12"), each verdict as frozen here, misses named, with a table
comparing the rules; BRANCHES' "emergent cancellation rule" row updated. Limits to state:
eight seeds per flat cell and 32 per failure cell; every flat verdict holds at the size grown
and no further; the failure rate is measured on sheets that are exactly flat up to that
failure, so it says when the first defect arrives and not what follows; `zip` changes what
the rule may do (it merges nodes); the two knobs remain (c selects flatness, beta
compactness); and every interior node has degree 6, so the sheet is a triangular-lattice
patch assembled without coordinates.
