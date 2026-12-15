# Where the missing splits go

The diagnostic uses Stage 3 on gpu1. Both completed predictions matched their archived SHA-256. The instrumented counter run reproduced the 46.6K prediction a second time. The runs score decoded Newick trees from the existing log stream. The reference enters only the scorer. [Selected stages](stage_diag.tsv) and [all rounds](rounds.tsv) use the same scorer and denominator as the final panel.

ME-NNI and SPR are interleaved. The ME-NNI row is the last pass before the first SPR. The ME-SPR row is the second SPR. The ME-final row includes the subsequent NNI work. This distinction matters when attributing changes between rows.

| Stage | 46.6K S accuracy | Shallow | Mid | Deep | 77.5K S accuracy | Shallow | Mid | Deep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NJ | 44.635% | 20,484 | 316 | 5 | 89.013% | 67,591 | 1,313 | 87 |
| Before first SPR | 72.305% | 33,247 | 445 | 10 | 93.056% | 70,473 | 1,533 | 119 |
| After second SPR | 72.944% | 33,527 | 465 | 8 | 93.134% | 70,502 | 1,559 | 124 |
| ME-final | 72.936% | 33,521 | 467 | 8 | 93.134% | 70,501 | 1,560 | 124 |
| ML-final | 78.698% | 36,182 | 489 | 11 | 96.159% | 72,577 | 1,789 | 164 |
| Reference splits | | 45,704 | 814 | 93 | | 75,007 | 2,154 | 346 |

## Distance to a correct split

For each reference deep split, [near.cpp](near.cpp) compares every inferred bipartition in both orientations. It counts the fewest leaves that would have to switch sides, plus the number of inferred edges incompatible with the reference. An incompatible edge has nonempty intersections in all four cells. These are two separate diagnostics. A single misplaced large subtree can change many leaves.

| Final S prediction | Missed deep | Off by 1 leaf | Off by 2 to 10 | Off by more than 10 | Only 1 or 2 conflicting edges |
|---|---:|---:|---:|---:|---:|
| 46.6K | 82 | 1 | 22 | 59 | 2 |
| 77.5K | 182 | 35 | 69 | 78 | 24 |

[Per-split data](near.tsv) show that NJ already lacks most deep splits. Later ML fitting makes substantial gains on the 77.5K alignment. Many discrepancies persist across several edges, limiting the reach of an isolated NNI or two adjacent changes. This measurement alone cannot distinguish inaccurate alignment, an unfavorable objective and a local optimum.

## Effects of changing one mechanism

[Exploratory runs](ablations.tsv) report changes in counts relative to Stage 3. The runs used eight threads and shared the server. Their elapsed times are excluded from the formal ratios.

* On 46.6K S, removing gap evidence gained three mid-level splits and lost 83 overall. Removing radius-two reattachment cost 140 overall. Neither changed the deep count. Delaying CAT gained 37 overall and four mid-level splits, with the same deep count. The delayed fit cost nine overall on the first 5K T guard.
* The early rate-weighted SPR trial used coverage divided by one plus the fitted CAT rate. It gained 20, 19 and 45 splits on 9.6K, 10.6K and 46.6K S respectively. Deep gains were two, one and zero. The first two 5K guards lost seven and eleven splits. Requiring a larger moved group and a path beyond two edges also produced guard losses. Moving this pass to the end of ML worsened the second 5K T guard by nine splits.
* A 0.5 refresh fraction changed top-hit maintenance, improving 9.6K S and worsening 10.6K S. A stronger logarithmic gap bonus improved both 5K T trees by 17 splits but cost 23 and five on their S counterparts. [Column statistics](columns.tsv) show more internal boundaries per sequence on both 5K S alignments. The ordering reverses on 46.6K. Global gap density is an unreliable proxy for alignment fidelity.
* A six-edge likelihood search confined to paths of internal flanking clades gained 15 splits on 46.6K S. The mid-level count rose from 489 to 491 while deep stayed at 11. It changed pendant neighborhoods on both 5K S guards. The next trials restricted the sizes of the affected splits and compared a cumulative support budget against an unrestricted interior.

## Frozen choice

The candidate marked `deep` bounded the sum of support along a path of up to six edges. The candidate marked `jump` required a weak starting attachment and let the remaining path cross stronger splits for up to ten edges. Both restricted the size of affected groups. The latter kept the 5K guard totals at or above Stage 3, gained one deep split on RVMT T and one on 10.6K S, and recovered eight splits overall on 46.6K S. On 10.6K S the mid count dropped by two. On 46.6K S deep stayed at 11/93, and the mid count of 491 still trailed the historical 494.

The six-edge 77.5K S trial retained 31 reattachments, four beyond radius two. It changed the total by minus one and left mid and deep unchanged. This was an exploratory measurement. The frozen build uses the ten-edge search for every applicable alignment. The held-out panel was opened after recording the [freeze](freeze.txt). No previous 510.9K or held-out accuracy difference can be causally attributed to a particular Stage 3 change from these development trials alone.

| Trial key | Difference from Stage 3 |
|---|---|
| refresh | Existing refresh fraction set to 0.5 |
| nogap | Disable the bounded gap score |
| latecat | Delay fitting CAT until after the first ML round |
| noR2 | Omit the two-edge ML search |
| weighted | Early post-CAT weighted SPR, moving groups with at least one SPR radius of descendants |
| clade | Weighted SPR with twice that minimum and more than two exchanged edges |
| bridge | The clade trial after ML reattachment |
| loggap | Half the log of one plus the number of supporting boundaries |
| retention | Add logarithmic evidence only for characters retaining over half of the possible parsimony improvement in the initial tree |
| fold | Parallel product in the Brent objective |
| path | Fold, NJ packing, profile staging and the six-edge all-internal neighborhood |
| deep | Concurrent CUDA trials and six-edge search with a cumulative support budget |
| jump | Ten-edge search with a weak attachment and no cumulative support cutoff |
