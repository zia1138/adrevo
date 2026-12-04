# Conserved exact-match coverage at a cost for seed density

## Opportunity and research question

**Improve how much homologous sequence a small, independently computed DNA sketch covers after substitutions and short insertions or deletions.** The target is the seed-selection step of sequence comparison, before chaining or alignment.

A *k-mer* is a contiguous substring of length k. A seed sketch records selected k-mer occurrences, including their positions. An exact match between selected occurrences in two sequences provides an anchor for subsequent comparison. A minimizer selects the smallest-ranked k-mer in each sliding window. This gives useful guarantees for sufficiently long exact matches, but a mutation outside an unchanged k-mer can change whether that k-mer is selected. Thus an intact potential anchor can disappear because its neighborhood changed.

The supplied review, `BACKGROUND.md`, describes this context dependence and the competing objectives of density and conservation. It also describes closed syncmers, which select a k-mer using only substrings inside it, and reports improved conservation compared with minimizers. This makes closed syncmers a substantive starting point rather than a deliberately weak comparator. Context independence does not solve the whole problem: a mutation inside a k-mer destroys its exact match, and overlapping selected seeds can spend many records covering essentially the same bases.

The scientific opportunity is to improve **the spatial coverage of surviving homologous exact seeds per sketching cost**, rather than merely maximize the fraction of selected seeds that survive. That fraction can reward selecting very few seeds while leaving most of a sequence unrepresented. Conversely, raw coverage alone rewards retaining every k-mer.

The research question is whether local seed selection can achieve a lower fixed cost for uncovered homologous bases plus stored seed occurrences than closed syncmers. An advance would retain useful exact-match coverage with less redundancy, or recover additional coverage at a cost justified by the fixed objective below. This is a seeding result, not a claim of improved whole-read mapping accuracy, runtime, or performance in large repeat databases.

Only the local review supplies prior-work evidence. The folder contains no implementation or sequence dataset. All parameter choices and synthetic conditions below are experimental decisions, not reported results from the cited papers. No new selection algorithm is proposed.

## One experiment: independently sketch mutated sequence pairs

### Task and fixed interface

Use k = 21 throughout. For each DNA string, an algorithm returns a list of selected 0-based start positions of complete 21-mers. Each occurrence is a separate record even when its sequence occurs elsewhere. The evaluator obtains the actual 21-mer from the input; algorithms do not supply alignments, matches, coverage, or scores.

The same deterministic selector is applied independently to both members of every pair. A selection decision at position i may depend on the 21-mer and at most 20 bases on either side, with a distinguished boundary symbol outside the string. Thus the decision is a function of a fixed 61-symbol neighborhood, with the candidate 21-mer at its center. This accommodates closed syncmers and ordinary minimizer selection with modest windows, while keeping the research object a small local algorithm. The function has no absolute-coordinate, pair-identity, mutation-history, or partner-sequence input. Any randomness used to define a selector is fixed before evaluation and shared across strings. This is a mathematical task definition, not a restriction on how its implementation may be modified.

Orientations are known and forward throughout. Reverse-complement handling, variable-length or spaced seeds, and global sequence-specific preprocessing are outside this experiment. No minimum density or maximum-gap guarantee is imposed: the metric directly values spatial coverage.

### Instances

Generate 32 independent reference strings of length 4,096 for each of three conditions:

| Condition | Generation rule | Purpose |
|---|---|---|
| Balanced | Independent A, C, G, T with probabilities 0.25 each | Standard random-sequence setting |
| AT-rich | Independent A, C, G, T with probabilities 0.4, 0.1, 0.1, 0.4 | Composition bias changes substring ranks |
| Locally repetitive | First base uniform; each next base copies the preceding base with probability 0.7, otherwise draws uniformly | Runs, repeated words, and rank ties |

For each reference, generate three descendants at event rates e = 0.01, 0.03, and 0.05. Independently at each reference base, choose exactly one outcome:

- Probability 1 − e: copy the base.
- Probability 0.8e: substitute it with a uniformly chosen different base.
- Probability 0.1e: delete it.
- Probability 0.1e: copy it and insert one uniformly chosen base immediately afterward.

Record the exact reference-to-descendant coordinate map while generating the sequence. Substituted bases retain their homology correspondence; deleted bases have none; inserted bases have no reference ancestor. Adjacent events can create longer affected intervals. The three descendants are independent conditional on their reference.

There are 288 pairs, about 2.4 million input bases including repeated reference inputs. These are representative of the mechanisms in the question—composition, local repetition, and short mutation events—not a substitute for organism-specific genomic validation. Keep all nine composition/rate cells equally weighted.

For reproducibility, specify generation using Python's `random.Random` and its `random()` draws, with categorical outcomes selected by cumulative probabilities in the order written above. Use A, C, G, T order for base draws and that order with the original base removed for substitution draws. Number compositions c = 0, 1, 2; replicates r = 0, ..., 31; rates t = 0, 1, 2. Reference seeds are 100000 + 1000c + r; mutation seeds are 200000 + 10000c + 100r + t. Scan left to right; draw event type first, then any required base. In the repetitive model, draw the copy decision first and draw a new base only if copying was not chosen. These conventions fully determine the instances without external data.

### What counts as recovered coverage

Let X be a reference and Y its descendant. Let H be the number of reference positions retained in Y, including positions that were substituted. An anchor (i, j) counts only when:

1. Both i and j are selected starts in their respective strings.
2. The two complete 21-mers are equal as strings.
3. For every offset a from 0 through 20, the recorded homology map sends reference position i + a to descendant position j + a.

The third condition rejects accidental matches at a different repeat copy and seeds spanning incompatible indel histories. An inserted segment matching some reference word by chance is not a recovered homologous anchor.

Let C be the number of distinct reference positions covered by the union of all qualifying anchor intervals [i, i + 21). Count each covered position once. Always use all H positions in the denominator, including retained positions that cannot be covered by any exact 21-mer. This preserves a fixed, algorithm-independent target and exposes the intrinsic exact-seed limitation under mutation. It does not require a computed alignment or a candidate-specific definition of an eligible region.

## One key metric: penalized uncovered fraction

For pair p, let nX and nY be the numbers of emitted seed records, and let NX = |X| − 20 and NY = |Y| − 20 be the numbers of possible complete 21-mer starts. Define

**L(p) = (H − C) / H + (nX + nY) / (NX + NY).**

The sole optimization metric is the arithmetic mean **L** over the 288 pairs; **lower is better**. Equal pair counts give equal weight to each experimental cell. Its two terms are intermediate quantities, not additional optimization objectives. The coefficient of the density term is fixed at one before any algorithm is evaluated.

This fixes a transparent scientific tradeoff: increasing average seed density by one percentage point must recover more than one percentage point of homologous-base coverage to improve the score. The density charge is a proxy for the number of occurrence records stored and processed, not a calibrated estimate of wall-clock runtime or bytes. Fixing that exchange rate makes the problem decisive and reproducible; conclusions apply to this operating objective.

For example, suppose H = 4,000, C = 3,000, NX + NY = 8,000, and nX + nY = 1,000. Then L(p) = 0.25 + 0.125 = **0.375**. If coverage rises to 3,200 bases with the same seed count, L(p) becomes **0.325**. If coverage instead remains at 3,000 while the seed count falls to 800, it becomes **0.350**. These are illustrative counts, not measured baseline results.

For valid unique-position outputs, the loss lies in [0, 2]. Returning nothing gives exactly 1. Selecting every possible start gives at least 1, since density alone is 1. Values substantially below 1 require both useful coverage and a sparse sketch. Zero is a formal lower bound, not an attainable target on these finite mutated sequences.

### Why obvious shortcuts do not optimize this definition

The following protections come from the score itself, independently of the additional checks below:

- **Empty or nearly empty sketches:** Missing bases remain in the fixed H denominator. One anchor can recover at most 21 bases, so a handful of carefully chosen seeds cannot claim broad coverage.
- **Retaining everything:** Density is charged for both inputs, including unmatched seeds. Exhaustive selection pays 1 before any uncovered-base loss.
- **Duplicating or clustering seeds:** Coverage is a union, not a count of anchors. Additional overlapping anchors earn only their newly covered bases while every emitted record incurs cost. Repeated records also incur cost and add no coverage.
- **Keeping only an easy region:** Omitted regions still contribute uncovered bases. There is no algorithm-chosen subset or denominator.
- **Matching a common word everywhere:** Only corresponding ancestral occurrences contribute coverage; coincidental repeat matches receive no credit. Each occurrence still incurs the seed charge.

An additional seed pair is useful only if its marginal coverage benefit exceeds its marginal density cost. This gives gradual feedback across sparse, redundant, and mutation-sensitive selectors rather than a hard feasibility threshold. The objective does allow some coverage to be exchanged for fewer records; that is the stated scientific tradeoff, not a loophole.

### Reliability and cost

Compute coverage directly from the recorded coordinate map and selected-position membership, followed by interval union. No all-versus-all matching or dynamic-programming alignment is necessary. Generation and scoring are linear in sequence length plus output size and require only ordinary workstation memory. Fixed inputs and deterministic selection make each score reproducible.

Report the mean L with uncertainty estimated by resampling the 32 reference replicate groups within each composition, keeping each reference's three descendants together. Use 2,000 bootstrap replicates and a fixed resampling seed of 300000. When assessing improvement over the baseline, use paired resampling of the same groups and require a 95% interval for the candidate-minus-baseline mean loss to lie below zero. This comparison establishes evidence of progress; it does not define or normalize L. A standalone algorithm can always be scored without running the baseline. No performance measurements are claimed in this plan.

## Additional independent correctness checks

Apply these same pass/fail checks to every selector, including the baseline. Keep their results separate from L; a failed check makes the result scientifically invalid, rather than adding a tunable penalty.

| Check | Shortcut or error detected | Procedure and passing criterion |
|---|---|---|
| Occurrence validity | Fabricated positions, boundary-crossing seeds, or treating repeated word values as a single position | Inspect every emitted record against its input. Pass only if all starts are integers in [0, length − 21] and no start is repeated. Extract each 21-mer directly from the input. Equal words at different positions remain different valid records. |
| Independent local selection | Using sequence origin, absolute phase, partner information, or state from earlier calls to coordinate otherwise incompatible sketches | For every distinct 61-symbol neighborhood encountered in the experiment, run the selector on that neighborhood alone and compare the center decision with the original decision. At true ends, preserve the same boundary-symbol pattern. Repeat original calls in reversed order. Pass only if every decision agrees and every repeated output set is identical. These are semantic equivalence tests of the specified function, not tests on new biological distributions. |
| Anchor and coverage semantics | Counting accidental repeat matches, anchors broken by an indel, or overlap multiple times | Independently enumerate selected-position pairs on a small fixed set of short fixtures: an identical pair, a pair with one substitution, one insertion, one deletion, and a pair containing two copies of the same word. Use explicit coordinate maps and directly mark covered bases. Pass only if every credited anchor satisfies all 21 correspondence/equality tests and the resulting marked-base count equals C. Include overlapping anchors to ensure their shared bases count once. Use each algorithm's actual selected positions in this check. |

The last check validates the meaning of the computed metric, not a minimum coverage target. An empty sketch can pass correctness and still receive the poor loss of 1. Conversely, low loss does not excuse invalid positions or a violation of independent selection.

## Baseline: closed syncmers

Use **closed syncmers**, described in the review's “Syncmers” section and attributed there to Edgar (2021), reference 23: *Syncmers are more sensitive than minimizers for selecting conserved k-mers in biological sequences*.

For each 21-mer, enumerate its contiguous s-mers. Rank each s-mer by the unsigned integer represented by its SHA-256 digest of uppercase ASCII bases; break a digest collision by lexicographic s-mer order. Among repeated occurrences of the same minimum-ranked s-mer, choose the leftmost. Select the 21-mer exactly when that minimum occurs at its first or last possible s-mer position. Use the same ranking for every sequence. This is a fully specified implementation convention for the existing scheme, not a claim about the original software's hash function.

To avoid a weak arbitrary density setting, evaluate s in {7, 9, 11, 13, 15, 17, 19} and use the closed-syncmer configuration with the smallest mean L as the single baseline; break an exact score tie in favor of smaller s. This is parameter selection within one prior algorithm, not a comparison portfolio. Report the chosen s and freeze it for subsequent comparisons. Granting the baseline its best setting on this experiment makes it harder to beat through density tuning alone. The same fixed L applies to all configurations and candidates.

The intuition is simple: if a selected 21-mer survives unchanged, its internal ranking survives too, regardless of mutations outside it. This directly addresses a weakness of minimizers identified in the supplied review. The algorithm is compact, requires no trained model or large lookup table, and can be evaluated with a small constant amount of work per candidate occurrence.

A valid selector with convincingly lower L than this tuned baseline would demonstrate better conserved-base coverage at the prespecified cost of seed occurrences. That is the focused algorithm-discovery objective. It would motivate subsequent work on practical mapping, but this experiment alone does not establish mapping accuracy, repeat disambiguation, or faster end-to-end analysis.
