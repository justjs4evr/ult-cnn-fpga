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

Transcribed from the author's run report `KSEF_Stage3_RTL_변이시험_결과.docx` (2026-12-12, SHA-256
`72c36a8c9b5595763bd3a1a40498c02426173e7a8aa944b21469a28d82a1ce97`). The report itself is not committed because its
hyperlinks contain a personal cloud-storage identifier. Class/cycle columns count frames (of 26) that differ from the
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

**Status of the evidence.** The run directory `mutation_test_20261211/` (`report.json`, `summary.md`, `mutants/`
with 16 diffs, `run_all.sh`, baseline and negative-control results) was **not found** in any archive available when
this release was prepared, so the raw outputs are not included and the result has not been re-run here; the table
above is the only surviving record. It is listed under
[Known gaps](../../docs/PROVENANCE.md#known-gaps) and will be added unmodified when recovered.
The unmutated baseline can be reproduced with `python verification/verify_rtl.py` (26 / 26 PASS, 632,216 cycles).
