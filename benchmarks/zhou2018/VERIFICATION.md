# Verification record

All builds and measurements ran on gpu3. The release executable was frozen at `2026-12-16T14:49:01+08:00`. The first held-out gene reference search started after this freeze. The source and release SHA-256 were checked again during aggregation.

- Baseline revision `5a59c8558e2c29574fcc69435a57e84f379bd3de`
- Candidate revision `b1f83d8c56547ad48cb5b9e95175249e265ff3ba`
- Candidate source tree `63aa58bf6565d8994fc6225ea97d23188b1c2b2a`
- Release build tree `e5be75687e8c7310cdcaa02b6edd23628c6c5fbd`

## Executable fingerprints

| Binary | SHA-256 |
|---|---|
| `vft` | `770b626136c86430502cd253fd7cd01d3edb3d28ff8a4358181f4c022403b64c` |
| `base` | `be6709275edf117163a0a3c60107ecbbb29614d20e03097bb906bab810712f6e` |
| `control` | `a1c7be8693cd3f3d02b44696569b31e1b6ba58a40d3f271dfa8a0ef9ce5622bb` |
| `nnionly` | `b2c4cd9e4c90abcab0afc1632e3e9d2f349064a5357380a32939cee8eaa0bebd` |
| `g4` | `5a0e6857d8372d3570739f4250e6c4b4af9dde4061fe4322648e8da0e33eff2a` |
| `extended` | `10e7d2636d409812adee91dbcb4c2dc0521013fc52aa38d25b9b29f3c30fd63e` |
| `bionj` | `9110995351446aace06a704564f712f9bddb65d4a91b9228c3d25c3e761b9855` |
| `polish` | `1e5024d517527430af537d7e78963e296d3631ee5cabf0416b34df7f44ac2383` |
| `breadth` | `0534ee5af63dcf5401173a48a146f6bec28dbe673e97d00daca0792e0d15c1af` |
| `final` | `2e9ff3a9993a1a6144fe7935ef2415411c9b205408ca223be4af714c5eacfa39` |
| `score` | `760ac9b3981290d641a2fb2ed42b3e38cf12a1ca4ba3a15687c40ebbf9c844a5` |

## Release tests

The CUDA build ran all nine tests. The likelihood test uses 7,043 sites and includes a dense transfer wider than 65,535 y blocks. The Gamma4 unit test checks the shape-one analytic quartile means, rates across shapes, duplicate and missing columns and direct enumeration of the hidden states on a JC quartet.

```text
Test project /dev/shm/sft_zhou_cuda
    Start 1: profile_reductions
1/9 Test #1: profile_reductions ...............   Passed    0.03 sec
    Start 2: deterministic_math
2/9 Test #2: deterministic_math ...............   Passed    0.30 sec
    Start 3: determinism
3/9 Test #3: determinism ......................   Passed   50.60 sec
    Start 4: cuda_likelihood
4/9 Test #4: cuda_likelihood ..................   Passed    4.62 sec
    Start 5: cuda_minimum
5/9 Test #5: cuda_minimum .....................   Passed    0.36 sec
    Start 6: cuda_joining
6/9 Test #6: cuda_joining .....................   Passed    0.68 sec
    Start 7: cuda_quartets
7/9 Test #7: cuda_quartets ....................   Passed    2.58 sec
    Start 8: cuda_parity
8/9 Test #8: cuda_parity ......................   Passed    4.29 sec
    Start 9: gamma_tree
9/9 Test #9: gamma_tree .......................   Passed    0.01 sec

100% tests passed, 0 tests failed out of 9

Total Test time (real) =  63.48 sec
```

## ASan and UBSan

The separate CPU sanitizer build enabled three tests. Both end-to-end comparisons used four workers and `-ext NONE`. The two sanitized trees match their unsanitized release trees in full.

- `WhelA7__Gene_0975.aln` returned `d3ed5a585aed79597f33159aca45349f1bcde032e0d83d1d6da35ee529593368`
- `nt` returned `57bb5547bdc6ec5dc99d4ddc6caa7e92607eceda3b4c8fa5ff40ce663256ca82`

```text
Test project /dev/shm/sft_zhou_sanfinal
    Start 1: profile_reductions
1/3 Test #1: profile_reductions ...............   Passed    0.11 sec
    Start 2: deterministic_math
2/3 Test #2: deterministic_math ...............   Passed    0.96 sec
    Start 3: gamma_tree
3/3 Test #3: gamma_tree .......................   Passed    0.03 sec

100% tests passed, 0 tests failed out of 3

Total Test time (real) =   1.11 sec
```

## Additional model comparisons

Each row reports the identical AVX512 and CUDA SHA-256 from the frozen build at 16 workers in double precision. The CAT case repeats the first WhelA7 gene 80 times and runs with `-lg -mlnni 2 -spr 0`. The protein models use that original gene. JC uses the nucleotide parity fixture.

| Test | SHA-256 |
|---|---|
| CAT, 7,600 sites | `4fee538a0de37ace3ee3490ca5a4aeb7913857b036ef4ebdfe37b7d0b6cdb3a8` |
| Default JTT + gamma | `b84847e39e2c4e368e7e958ef11bc1c63246c32a9434af2c19606f1ddbef444f` |
| WAG + gamma | `57e08e0541cb46f0aa09bfcc81c689616f589a43c244035a65e8390ff5d22b57` |
| JC + gamma | `be33d7c103e0683421f7d0fd88f0e73ad42f2b87b6cdd9625df890403f92dd1f` |

An exploratory 7,913-site quartet stress test during development exceeded the CPU serial versus blocked reduction comparison tolerance of `1e-10`. The largest absolute difference logged in the diagnostic run was `1.05501e-10` near a score of −9,439. The CPU and GPU comparisons for lengths, interchanges, split likelihoods and SH votes agreed in that diagnostic run at both accuracy levels. The checked-in test tolerance is unchanged. Those two CPU accumulation orders should not be treated as interchangeable.

## Comparator exceptions

The unmodified CUDA comparator produced nonfinite pair likelihoods on the following inputs. The elapsed times include the detection interval until the failed child was stopped. They are excluded from timing means. Each diagnostic transfer-only build changed the launch grid and profile index in the original CUDA file. The controls are separate from the original baseline in [super.tsv](super.tsv).

| Matrix | Sites | Original grid y | Time to stop, s | Symptom | Control equals original CPU |
|---|---:|---:|---:|---|---|
| YangA8 | 504,850 | 78,883 | 513.84 | `lkAB = -nan` | Yes |
| ShenA9 | 609,899 | 95,297 | 435.33 | `lkAB = -nan` | Yes |
| ChenA4 | 1,806,035 | 282,193 | 970.40 | `lkAB = -nan` | Yes |

The CUDA copy originally needed one grid row per 128 double values over 20 states per site. The launch failed once the y dimension exceeded 65,535. The control and release distribute the same indices across y and z.

VeryFastTree completed HugA11 with finite Newick lengths and a `-nan` Gamma(20) report. Its independent IQ-TREE score and topology remain in the table. The Gamma(20) mean excludes this missing observation. IQ-TREE needed `-st AA` to read StruA5 and MisoA2 for fixed-tree scoring. The input type errors occurred before tree evaluation. No prediction or canonical search was repeated for those errors.
