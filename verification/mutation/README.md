# Fault injection into the RTL and weights (paper §V-C, §VI-C, Table VI)

Paper claim: with the Stage 3 testbench and its zero-tolerance comparison unchanged, 16 single faults in ten
categories were injected one at a time and each mutant was run on the same 26 frames (13 vectors × 2) in
Icarus Verilog 12.0. Layer-wise comparison detected **12 / 16**; comparing final classes alone would have revealed **5**.
Survivors: **M09, M13, M14, M15** (saturation bound −1, threshold `≥`→`>`, tie order, one FC2 weight +1 whose
activation is zero for all inputs). Negative controls on the comparator (first element of each of the 13 stored
reference arrays incremented, one array truncated): **14 / 14** failures at the expected locations.

| Fault category | Mutants | Layer-wise detected | Final class changed |
|---|---|---|---|
| Product bits, shift, rounding, bias, ReLU | 8 | 8 | 2 |
| Weight address, pooling, frame-state reset | 3 | 3 | 3 |
| Single weight +1 | 2 | 1 | 0 |
| Saturation bound, threshold ≥/>, tie order | 3 | 0 | 0 |
| **Total** | **16** | **12** | **5** |

## Per-mutant results

From [`summary.md`](summary.md) and [`report.json`](report.json) of the original run. Class/cycle columns count frames (of 26) that differ from the
unmutated design; F0 is the first frame after reset, F1 the second frame sent without reset.

| ID | Injected fault | Verdict | First mismatch (vector · frame) | Final class changed | Cycles changed |
|---|---|---|---|---|---|
| M01 | Conv1 product bit 14 flipped | detected | steering Conv1[0] (class_stop · F0) | 0 | 0 |
| M02 | FC2 product bit 13 flipped | detected | steering logits[0] (class_stop · F0) | 0 | 0 |
| M03 | Conv2 right shift +1 | detected | steering Conv2[0] (class_stop · F0) | 2 | 0 |
| M04 | FC1 right shift −1 | detected | steering FC1[1] (class_stop · F0) | 0 | 0 |
| M05 | FC1 rounding constant removed | detected | steering FC1[1] (class_stop · F0) | 0 | 0 |
| M06 | Context output bias omitted | detected | context logit[0] (class_stop · F0); −48,503 → −48,194 | 0 | 0 |
| M07 | FC1 bias omitted | detected | steering FC1[1] (class_stop · F0) | 0 | 0 |
| M08 | Conv2 ReLU removed | detected | steering Conv2[64] (class_stop · F0) | 4 | 0 |
| M09 | 16-bit saturation bound −1 | **survived** | — (max observed 16-bit output 28,478) | 0 | 0 |
| M10 | Conv1 kernel weight address rotated by one | detected | steering Conv1[34] (class_stop · F0) | 8 | 0 |
| M11 | Pool1 takes the first value instead of the max | detected | steering Pool1[9] (class_stop · F0) | 8 | 0 |
| M12 | Per-frame argmax index reset omitted | detected | raw class[0] (class_left · F1); 10 of 13 second frames fail | 8 | 13 (632,216 → 632,211) |
| M13 | Hold threshold `≥` → `>` | **survived** | — (no context score equals 4,500 in 0 / 13 inputs) | 0 | 0 |
| M14 | Tie with the last class selects the last class | **survived** | — (no such tie in 0 / 13 inputs) | 0 | 0 |
| M15 | FC2 first weight +1 | **survived** | — (the multiplying FC1 activation is 0 for all 13 inputs) | 0 | 0 |
| M16 | Conv1 first weight +1 | detected | steering Conv1[103] (class_stop · F0) | 0 | 0 |

The testbench records but does not check the cycle count, so M12's 5-cycle change was not itself a failure criterion.
The RTL and the expected flags read the same threshold file (`rtl/quant_config.vh`), so an error shared through that
file would not be detected.

## Files

Copied unchanged from the original run directory `mutation_test_20261211/`:

| File | Content |
|---|---|
| [`report.json`](report.json) | verdict, final class, cycles and first failure for every mutant × vector, input file hashes before and after |
| [`summary.md`](summary.md) | the run summary (in Korean) |
| [`mutants/`](mutants) | `M01.diff` … `M16.diff` (identical copies of `M01/change.diff` … `M16/change.diff`) |
| [`baseline/`](baseline) | unmutated run: `rtl_verification.json` and 13 logs with two PASS frames each |
| [`negative_controls/`](negative_controls) | `results.json` and 14 logs (13 reference arrays +1, one array shortened); `FATAL` means the comparator caught the planted mismatch |
| [`run_all.sh`](run_all.sh) | the original entry point |

`run_all.sh` starts `experiment.py` from the original run directory, which also held the Python driver, RTL, vectors,
weights and a Windows Icarus build; the driver was not part of the recovered bundle, so `run_all.sh` is kept unchanged
for reference and no path constants were adapted. The baseline in `report.json` (`hashes_before`) is byte-identical to
this repository's `rtl/`, `rtl/weights/`, `verification/tb/` and `verification/vectors/` for 213 of 215 files; the two
others are `manifest.json` (path strings only) and the original `verify_rtl.py`. Each diff therefore applies to this
repository's RTL or weights.

The unmutated baseline can be reproduced with `python verification/verify_rtl.py` (26 / 26 PASS, 632,216 cycles).
