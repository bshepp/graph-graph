# The sheet line: a plane from local rules, what ends it, and what repairs it

*A standalone account of one research line in this repository, written 2026-12-18 and
covering the first `sheet` run (2026-09-27) through wave 12 (2026-12-18). The running log is
[FINDINGS.md](FINDINGS.md); the results below are taken from it, and each section names the
part of the log it summarises. The thresholds in the glossary are from the pre-registrations
in `docs/superpowers/specs/`. Open questions are in [BRANCHES.md](BRANCHES.md). Sizes marked
"forecast" or "extrapolated" were not observed.*

## The short version

- **A strictly local rule with no coordinates builds a flat disc.** `sheet` attaches nodes at
  the boundary, closes a node's ring of triangles when it has six neighbours, and fills
  crowded places first. At 512,000 nodes the diameter and the boundary both grow as N^0.50
  and the measured dimension is 1.99.
- **The plane has a size limit, and the limit is random.** Each node added carries a constant
  small chance, 0.15 exp(-6.44 beta), of a "lost race" that leaves a permanent defect. After
  the first one the sheet stays flat nearby and ruffles at large scale.
- **What ends the plane is negative curvature, not the defect itself.** Move the defect from
  the boundary into the interior and the sheet still turns, into a shape that a textbook
  formula for a hyperbolic disc predicts with nothing fitted.
- **Compensating the curvature works only when it is done place by place.** A hand-written
  credit that binds an opposite defect to each one (`disloc`) keeps the plane much longer.
  Where the turn could be reached it was delayed and not prevented, because unspent credits
  keep pace with the boundary. It was seen at beta 0.5 and is forecast, not observed, at beta
  1.0 and above.
- **A rule with no memory does better.** `zip` reads the lost race as one lattice site filled
  twice and merges the two copies. At beta 0.75 it grew eight sheets of 4.19 million nodes
  with no defect at all, where `disloc` had already left the flat range. Its failure rate
  falls as exp(-22 beta), close to the fourth power of the lost race's.
- **No rule tested is shown to keep the plane for ever.** Wherever a failure rate could be
  measured it was above zero. At the betas where no failure was seen, the sizes grown are too
  small to tell.
- **Flatness is put in by hand.** The cap of six neighbours selects dimension two. Nothing
  here shows a dimension being selected spontaneously.

## 1. The rule

`sheet` (`sheet_growth.py`) grows a graph from one triangle. It never reads a coordinate; a
node has none. Three ingredients, each reading only a node's neighbours:

- **Attach only at the boundary.** A new node joins the two ends of an edge that lies in
  exactly one triangle. Edges in two triangles are interior and are left alone, so the graph
  stays a triangulated surface with one boundary.
- **Close a full wheel.** A boundary node whose degree has reached the cap c joins its two
  boundary neighbours (its "link ends") with an edge. Its ring of triangles is then complete
  and it becomes interior. c sets the curvature: 6 is flat, 5 closes into a ball, 7 is
  saddle-like.
- **Fill crowded places first.** Events fire on independent random clocks. A closure runs at
  rate 1. An attachment at an edge whose endpoints have degrees d1 and d2 runs at rate
  exp(beta x (d1 + d2 - 2c)), so the nearer both endpoints are to full, the sooner the edge
  is built on. beta = 0 is uniform growth; large beta is compact growth.

A closure is refused if it would pinch the surface, or if it would raise a link end above
the cap. The second refusal is called the degree guard below, and it matters.

Two things to keep in mind throughout. The rule has two knobs: c = 6 selects flatness and
beta selects compactness, so a dimension is not being selected spontaneously. And every
interior node ends with degree exactly 6, so the sheet is a patch of the triangular lattice,
assembled without coordinates. (FINDINGS, "`sheet` (2026-09-27)".)

## 2. It builds a plane, up to a size

At c = 6 and beta of 2 or 3, three growths each to 512,000 nodes met every criterion frozen in
advance: diameter and boundary both grow as N^0.50, the ball-growth dimension is 1.99 and
stable across measurement windows, and a random walk's spectral dimension reads 1.94 to 2.00.
At beta 0 the same rule gives exponential growth. At c = 5 it closes into the 12-node
icosahedron in 5 of 5 growths, and at c = 7 it grows exponentially at any beta. This was the
first rule in the project to produce a dimension that survives the window audit.

The plane does not last. At beta 1 the sheet turns away from flat near 7,000 nodes. The size
at which it turns, called N* in the log, grows exponentially with beta: ln N* = 3.30 + 5.38
beta on twelve growths per beta between 1.0 and 1.7. Four growths at beta 2 were taken to 4.19
million nodes, and they turned between 0.47 and 1.09 million, inside the interval that law
predicted (0.47 to 3.4 million). At beta 3 no growth reached a turn; the same law puts it at a
few hundred million nodes, which is an extrapolation. (FINDINGS, "`sheet` rate strength" and
"`sheet` at beta = 2".)

N* is not a sharp size. Twelve growths at beta 2 turned anywhere from 41,000 nodes to beyond
4.19 million; three were still flat at the end. The spread fits a constant chance per node
added, about one event per 3 to 4 million nodes at beta 2. A sharp threshold is excluded.
Quote the distribution, not a size. (FINDINGS, "Round of 2026-10-13, item 4".)

## 3. What ends it: the lost race

The event is local and permanent. A boundary node at degree 6 is waiting to close. Before it
does, an attachment lands on the far side of its boundary neighbour and brings that neighbour
to 6 as well. Now each of the two would have to raise the other to 7 in order to close, the
degree guard forbids it, and neither can ever change again. This pair is a **dead corner**.
Growth stops at that spot, the boundary flows around it, and a fjord deepens there.

- The first dead corner coincides with the turn on all twelve saved beta 2 graphs: in each of
  the nine that turned, it lies inside the octave in which the boundary leaves the flat
  curve, and the three still flat have none. It did so again on eight fresh growths at beta
  1.5 (six by the frozen rule, all eight within a factor 2.5).
- Every one of 474 dead corners examined is blocked by the degree guard and never by a
  pinch. In 160 of 160 fresh growths the first one was made by an attachment that beat a
  waiting closure. That is the **lost race**.
- It happens at a constant rate per node added (Weibull shape 1.07, interval 0.95 to 1.21),
  and the rate is 0.15 exp(-6.44 beta), with a standard error of 0.28 on the slope. About 3.9
  of the 6.44 is the race itself; the rest is how often the precursor arises.

(FINDINGS, "the crossover's trigger is a dead corner" and "Literature paths, wave 1".)

Two earlier readings are withdrawn: that one protrusion escapes and grows like a tree, and
that the roughening is a Mullins-Sekerka instability.

## 4. Past the turn: flat nearby, ruffled at large

After its first dead corner the sheet still reads two-dimensional locally: the window audit
gives a defined dimension on most of the graphs, and about 1.8 on two. What changes is the
large scale. On the graphs that turned earliest, the distance from the centre to the
farthest node grows as N^0.23 to N^0.30 where a disc gives N^0.5, and a ball around the centre
holds up to four times a flat disc's mass. The boundary roughens, its distance from the
centre spreading from 0.75 to 1.22 of the disc's radius by 4 million nodes, and no arm forms
on any graph. No graph shows any excess before its
first dead corner is enclosed. (FINDINGS, wave 1 "W1-c" and wave 2.)

## 5. It is the curvature, not the defect

A boundary node at degree 6 is a reflex corner: the surface fills 300 degrees around it, and
the boundary there turns the wrong way by a third of a circle. Normally the next closure
removes it. A dead corner keeps it for good. Three variants of the rule show that this
permanent turning is what matters, wherever it is put.

- **`relief`** admits the blocked closure and lets the link end rise to 7. No dead corner ever
  forms (0 in 16 growths), and each would-be pair becomes one interior node of degree 7, a
  **cone point**, with a sixth of a turn too much angle around it. The sheet still turns, in
  16 of 16 growths.
- **`strict`** refuses any event that would leave a dead corner. None forms in 32 growths, and
  the sheet still turns in 6 of 8 growths at beta 1.0 and in all 16 at 0.75 and 0.5, through
  boundary nodes at degree 6 whose closure the rule itself now refuses. Growth by growth,
  these frozen corners decide the outcome: with none by 2^19 nodes the sheet is flat at 2^20
  in 18 of 19; with one by 2^18 it has turned in 8 of 8.
- **`veto`** refuses the attachment that would lose the race. Every growth in which this works
  stays flat (10 of 10), but a dead corner still forms in 6 of 16. In the one growth examined
  a closure made it, a route the veto does not read.

`relief` makes the point quantitative. Its cone points arrive at a constant density, 0.193
exp(-6.55 beta) per node, which is 1.03 to 1.22 times the rate of the lost race in `sheet`. A
surface with that much negative curvature spread evenly is a hyperbolic disc, and the growth
of a ball in it is a textbook formula with no free parameter once the cones are counted. The
measured sheets follow it: 129 of 134 readings within 10% as first registered, and 144 of 154
on fresh growths after one lattice constant (0.909, a hexagonal cell against a round one) that
is computed and not fitted. The steep part of the curve was reached only to about three
quarters of the range aimed for. (FINDINGS, waves 5 to 8.)

So the statement that survived is this: **what ends the plane is the negative curvature the
lost race deposits**, as a dead or frozen corner on the boundary or as a cone point inside.
Gauss-Bonnet turns it into arithmetic. The boundary of a flat disc turns through six sixths
of a circle. Each unpaired cone adds one more sixth. A handful of cones therefore changes the
shape of a sheet of any size.

## 6. Repairs that compensate, and the credit

Wave 9 tried four ways to deal with the curvature, and waves 10 and 11 followed the one that
worked.

| variant | idea | outcome |
|---|---|---|
| `eager` | close faster, so fewer races are lost | cone density falls as (closure rate)^-0.93; every growth still turns, even at 64 times the rate |
| `detach` | let attachments come off again | heals 6% to 40% of dead corners; turns in 32 of 32 |
| `pent` | add degree-5 nodes (positive curvature) at a fixed small rate | cancels on average and not place by place; turns at all three rates tried, and the shape law for the net curvature misses (85% of readings within 10%) |
| `disloc` | pair each cone with a degree-5 node through a credit | flat to 2^20 nodes at beta 1.0 (8 of 8) |

`disloc` works like this. When a node closes at degree 7, the two boundary nodes that its
closure joins receive a credit. A boundary node holding a credit may close early, at degree
5, which spends it. A holder that closes normally passes the credit on to the nodes its own
closure joins. Each cone thus ends up bound to a node with the opposite curvature, a pair
that crystal physics calls a dislocation.

The credit delays the turn. At any moment some credits are unspent, riding outward on
the boundary, and each is an unpaired cone. Wave 11 measured them: the number per boundary
edge is constant in size at every beta from 0.5 to 1.5, and falls with beta about as fast as
the cones themselves (slope -6.09 against -6.57). With Gauss-Bonnet that gives the length of
the boundary with nothing fitted,

    B(N)^2 = b0^2 x (N + (1/6) x integral of n dN),    n = unpaired cones at size N,

which matched the measured boundary to 2.5% at beta 0.75 and 2^22 nodes, where the flat law
is off by 37%. A leftover that keeps pace with the boundary makes the turn late, not absent.
It was seen at beta 0.5. At 0.75 the boundary had left the flat range by 2^22 without yet
reading as turned. It is forecast near 2^27 nodes at beta 1.0, 2^32 at 1.25 and 2^36 at 1.5;
those three sizes are extrapolations. `disloc` can also form a dead corner one degree
higher, two neighbouring boundary nodes both at 7: two of 32 growths at beta 0.5 did.
(FINDINGS, waves 9 to 11.)

`disloc` also has a limitation of principle. Its credit is a conservation law written into
the rule by hand: a token carried along the boundary and spent once. That shows what a rule
must do to stay flat. It is not evidence that a rule without such a record would find it.

## 7. Repairs with no memory (wave 12)

Wave 12 asked whether a rule that keeps no record can do what the credit does. Four variants
of `relief` were grown, 312 growths in all. In each, a node's only state is whether it has
closed. **The owner had not reviewed this wave's pre-registration before it ran**, and its
predictions were made after pilots on separate seeds. (FINDINGS, "Wave 12".)

**Compensating by looking.** A boundary node at degree 5 closes early when it can see an
unpaired 7 next to it. How far it has to look turns out to matter:

- One hop (`bind1`) cannot tell whether the 7 already has a partner. It makes 1.28 fives per
  seven. Three of eight growths closed up below 2,000 nodes, the boundary shrinking to four
  edges; the other five grew dead pairs.
- Two hops (`bind`) leaves 4.0% of cones unpaired at beta 0.5, 0.8% at 0.75 and 0.4% at 1.0,
  mostly because one 5 ends up beside two 7s.
- The local cluster of touching 5s and 7s (`bindc`) leaves 0.9%, 0.2% and 0.15%. At beta
  0.75 and 1.0 it is as flat as `disloc` at 2^20 nodes (boundary ratios 1.13 against 1.14,
  and 1.02 against 1.03).

What a rule without the credit cannot do is carry an unpaired cone outward. A 7 can be
paired only while it touches the boundary, and one that misses its chance is unpaired for
good (0.7% of cones at beta 0.5, 0.1% at 0.75, none of about 2,700 at 1.0). At beta 0.75,
the one cell where the two scalings separate cleanly, the leftover of `bind` and `bindc`
keeps pace with the area where `disloc`'s keeps pace with the boundary. At beta 0.5 the
readings agree but the sheets have turned and the two scalings are hard to tell apart; at
1.0 `bindc` left four cones in eight growths, all still on the boundary.

**Removing instead of compensating.** A boundary node with seven neighbours has six triangles
around it, a full turn. In any flat layout its two link ends therefore sit on the same lattice
site: the site has been filled twice. That is what the lost race does. The waiting node's far
link end already occupies the site next to it and its neighbour, and the attachment that wins
the race puts a second node there from the neighbour's other side. The rule cannot know the
two are the same place. **`zip`** therefore closes such a node by merging its two link ends
into one node, instead of joining them with an edge. The node closes at degree 6 and no cone
forms. The merge is refused, and the node closes as in `relief`, when the merged node would
have more than 7 neighbours. The merge reads what a closure reads and writes at distance two;
it retires one node, so the node count is no longer monotone.

- At beta 0.75, eight growths of 4,194,304 nodes are flat (boundary ratio 1.006, centre
  eccentricity growing as N^0.50) with no cone and no dead pair, after 6,676 merges each.
  `disloc` at the same beta and size had left the flat range (ratio 1.24 to 1.29).
- At beta 1.0, eight growths of 2^20 nodes: flat, no cone, 329 merges each.
- At beta 0.5, eight growths of 2^20 nodes left 19 cones in all, one to five per growth. Five
  read flat and three had left the flat range without reading as turned. I had predicted
  "flat" for this cell at 60%; it is the one registered miss of 27 calls.
- 192 more growths were run until their first failure or a size cap; 153 failed. The rate is
  0.17 exp(-22.2 beta) per node between beta 0.3125 and 0.625, constant in size. Merges
  themselves, which count lost races, fall as exp(-5.92 beta). The ratio of slopes is 3.76: a
  failure of `zip` is close to a fourth-order event in the lost race. Of 153 first failures,
  150 are refused merges and 3 are dead pairs.

If that law continued beyond the betas measured, one failure would be expected by about
2^26.6 nodes at beta 0.75 and 2^34.6 at beta 1.0. Those are extrapolations, and the fit is
not a clean exponential: the slope steepens from about -17 to about -25 across the range.

## 8. Every rule side by side

"Turns" means the log's reading CROSSOVER or CROSSED. Sizes are 2^20 nodes unless stated, and
the betas are those each wave grew.

| rule | what it changes | what a lost race leaves | outcome |
|---|---|---|---|
| `sheet` | nothing | a dead corner on the boundary | a plane until the first one, at 0.15 exp(-6.44 beta) per node: on average after 4,600 nodes at beta 1.0, 104,000 at 1.5 and about 3 million at 2.0, with a wide spread |
| `veto` | refuses the attachment that would lose the race | nothing, when it works | at beta 1.0 and 1.25: flat in the 10 of 16 growths with no dead corner; one forms by another route in the other 6 |
| `strict` | refuses any event that leaves a dead corner | a frozen corner: a boundary node at the cap that may never close | flat at beta 1.25 (7 of 8); turns at 1.0 (6 of 8), 0.75 and 0.5 (8 of 8 each) |
| `relief` | admits the blocked closure | an interior cone point of degree 7 | turns in every growth, beta 0.75 to 1.25; a hyperbolic disc with 0.193 exp(-6.55 beta) cones per node |
| `eager` | `relief`, closing up to 64 times faster | fewer cones, as (rate)^-0.93 | turns at every rate, at beta 0.5 and 0.75 |
| `detach` | attachments can come off again | dead corners, of which 6% to 40% heal | turns in 32 of 32, at beta 1.0 and 1.25 |
| `pent` | `relief` plus 5s at a fixed rate | cones, and 5s unrelated to them | turns at all three rates; cancels only on average |
| `disloc` | `relief` plus a credit binding a 5 to each 7 | a bound pair; unspent credits in proportion to the boundary | flat at 2^20 for beta 1.0; out of the flat range by 2^22 at 0.75; turned at 0.5; forecast to turn near 2^27 at 1.0 |
| `bind1` | `relief` plus early 5s, reading one hop | 1.28 fives per seven | at beta 0.5: closes up, or grows dead pairs |
| `bind` | the same, reading two hops | pairs, with 4% / 0.8% / 0.4% of cones left over at beta 0.5 / 0.75 / 1.0 | flat at 1.0; turned at 0.75 and 0.5 (2^20) |
| `bindc` | the same, reading the local cluster | pairs, with 0.9% / 0.2% / 0.15% left over | flat at 1.0; undecided at 0.75; turned at 0.5 (2^20) |
| `zip` | `relief`, but a node at 7 closes by merging its two link ends | nothing: the doubled site is merged | flat with no cone at beta 0.75 (2^22) and 1.0 (2^20); undecided at 0.5; fails at 0.17 exp(-22.2 beta) per node |

The rules that pair or merge, with `relief` as the control, on the same eight seeds at 2^20
nodes. Each cell is the
boundary ratio (B/sqrt(N) over its value four octaves earlier; flat is up to 1.15, turned
above 1.3) and the net unpaired cones per growth.

| rule | beta 0.5 | beta 0.75 | beta 1.0 |
|---|---|---|---|
| `relief` (no repair) | not grown | 3.87, 1369 | 3.21, 306 |
| `bind` | 3.21, 291 | 1.40, 13.4 | 1.05, 1.5 |
| `bindc` | 2.27, 69 | 1.13, 3.2 | 1.02, 0.5 |
| `disloc` | 1.65, 27 | 1.14, 4.0 | 1.03, 0.1 |
| `zip` | 1.09, 2.4 | 1.00, 0 | 1.00, 0 |

## 9. How far each claim goes

Established on fresh seeds against readings frozen in advance:

- `sheet` at c = 6 and beta 2 is a flat two-dimensional disc up to a random size. At beta 3
  it is flat to the 512,000 nodes grown.
- The size limit is a constant per-node chance of a lost race, falling as exp(-6.44 beta)
  between beta 1.0 and 2.0.
- The turn comes with net negative curvature wherever the defect sits: on the boundary in
  `sheet` and `strict`, in the interior in `relief`. The shape of the turned sheet follows
  from the count of cones in `relief`, `eager` and `disloc` at beta 0.75 and above. That law
  missed for `pent` and for `disloc` at beta 0.5, and was not tested on `detach` or `strict`.
- Curvature must be cancelled place by place. A credit does it and leaves a leftover in
  proportion to the boundary.
- A rule with no memory can do as well as the credit by pairing (`bindc`, at beta 0.75 and
  above, to 2^20) and better by merging (`zip`).

Not established:

- **That any of these rules keeps a plane for ever.** Each has a nonzero failure rate
  wherever it was measured. Whether a local rule can have a flat phase, or only a flat range
  that grows with beta, is open.
- **Anything at sizes not grown.** The sizes at which `disloc` turns at beta 1.0 and above,
  and at which `zip` first fails at beta 0.75 and above, are extrapolations, `zip`'s from
  betas below 0.625.
- **What a `zip` sheet does after several failures.** At beta 0.5 three of eight growths had
  left the flat range with two to five cones.
- **Why a merge is refused.** That the overlap is then larger than one site is my reading of
  the degrees involved; it was not measured.
- **The small excess of boundary beyond what curvature explains** (2.5% at beta 0.75, 7% at
  0.5 in `disloc`). Wave 12 points at the 5-7 pairs themselves, descriptively.
- **A dimension selected spontaneously.** c = 6 is put in by hand, and the result is a patch
  of the triangular lattice. Nothing here addresses three dimensions.

Things to know about the evidence. Every wave from the first was pre-registered, and misses
are recorded in the log next to the hits: for example three of the five `strict` calls in
wave 6 and both `veto` calls in wave 5. Wave 12's pre-registration was written and run overnight
without the owner's review. `zip` is a wider rule than the others, since it merges nodes.
`bindc` follows a cluster with no fixed reading distance. All of it comes from one
generator, started from one triangle, with one family of rates.

## 10. What is open

From [BRANCHES.md](BRANCHES.md), in the order I would take them:

1. **Check `zip`'s failure law above the betas measured.** A direct scan at beta 0.6875
   expects about 5 failures in 64 growths to 2^21, under an hour on 64 cores.
2. **Follow `zip` after its failures** at beta 0.5 to larger sizes, to see whether it turns
   as `relief` does once cones accumulate.
3. **A fold cascade.** Let a merge that would exceed degree 7 continue into the neighbours,
   to undo an overlap of more than one site. This is a new variant that widens what the rule
   may rewrite, so it is the owner's decision.
4. **The excess beyond curvature**, and a hazard scan for dead corners in `disloc`.

## 11. Where things are

| what | file |
|---|---|
| the generator and every variant (`variant=...`, default-off) | `sheet_growth.py` |
| waves 5 to 10 drivers and readers | `sheet_variants.py` |
| size limit against beta; the 4 M-node growths | `sheet_transition.py`, `sheet_crossover.py` |
| dead corners: detector, hazard, curvature census | `blocked_closure.py`, `dead_corner_hazard.py`, `curvature_census.py` |
| shape past the turn | `edge_geometry.py`, `edge_spectrum.py`, `arm_birth.py` |
| wave 11: the history law | `boundary_law.py`, `disloc_dead_corner.py` |
| wave 12: rules with no memory | `repair_rules.py` |
| check of the event sampler for every variant | `sheet_sampler_audit.py` |
| pre-registrations | `docs/superpowers/specs/` |

Every driver has `--validate` except `disloc_dead_corner.py`, which only lists, and
`sheet_sampler_audit.py`, which is itself a check. The log gives the exact command for each
result under "Reproduce". The registered CSVs are in `results/`, which is not under version
control.

## Glossary

- **beta**: how strongly growth prefers crowded places. Higher is more compact.
- **Boundary ratio**: B/sqrt(N) at one size over its value four octaves (a factor 16) earlier.
  A flat disc gives 1. A growth reads *flat* when it is between 0.85 and 1.15 and the centre's
  eccentricity grows as N^0.40 to N^0.60; it reads *turned* (CROSSED in the log) above 1.3 or
  below N^0.35. A cell of eight growths takes a verdict when at least six agree.
- **Cap (c)**: the degree at which a boundary node closes. 6 throughout.
- **Cone point, or a 7**: an interior node of degree 7. Negative curvature, a sixth of a turn.
  **A 5** is an interior node of degree 5, the opposite.
- **Dead corner**: two neighbouring boundary nodes both at the cap. Neither can close.
- **Frozen corner**: in `strict`, a boundary node at the cap whose closure the rule refuses.
- **Leftover, or unpaired cones**: 7s minus 5s in the interior.
- **Link ends**: the two boundary neighbours of a boundary node.
- **Lost race**: an attachment that beats a waiting closure and makes a dead corner (or, in
  `relief` and its descendants, a cone point).
- **N\*, the turn, the crossover**: the size at which a sheet stops reading as a flat disc.
- **Octave**: a doubling of the node count.
