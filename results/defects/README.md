# Defects exposed during LLM-assisted design (paper Table IV)

Each defect was exposed by a different oracle, and none was visible to the checks that ran before it.

| Defect | Exposed by | Symptom | Fix | Original file | Paper |
|---|---|---|---|---|---|
| Integer saturation | Stage 2 numerical diff (integer vs. float model, 4,569 images) | 55,532 clipped values (steering Conv2 782, FC1 1,651, FC2 140, context Conv2 52,959); final-class mismatches 69 → 1 → 0 over two re-derivations | Q-formats re-derived from activation ranges; FC1 output fraction 9 → 8 bits | Conversion outputs of 2026-10-25 08:13:32 / 08:15:18 / 08:16:16: **not found in the archives**. Post-fix state: [`../fpga_release_20261025/quantization_report.json`](../fpga_release_20261025/quantization_report.json) (0 saturations, 4,569 / 4,569) | Table IV, §V-D |
| LUT overflow | Synthesis (Gowin `IF0008`) | `fc1_w` inferred as logic: 32,768 LUT4 > 20,736 | Block-ROM attribute and registered (one-cycle-ahead) read | Failing synthesis log of 2026-10-25 08:17 and the 08:19 re-run: **not found in the archives**. Post-fix synthesis: [`../fpga_release_20261025/synthesis_report.json`](../fpga_release_20261025/synthesis_report.json), [`../../fpga/reports/`](../../fpga/reports) | Table IV, §V-D |
| Invalid clock constraint | Placement (Gowin `CT1130`) | Clock site `PLL_L[0]` not recognised in the LED bring-up build | Site renamed to `PLL_L` | LED build logs of 2026-10-31 08:57 and `physical_observations.json` (`fpga_board_test_20261031/`): **not found in the archives**. Fixed constraint: [`../../fpga/constraints/board.cst`](../../fpga/constraints/board.cst) | Table IV, §V-D |

The raw tool outputs listed as not found were searched for in every archive on the author's machines
(`handoff_20261025`, `handoff_20261101_CNN_vehicle`, `research_paper_20261101`, `C:\AICAR`); see
[`../../docs/PROVENANCE.md`](../../docs/PROVENANCE.md#known-gaps). They will be added here, unmodified, if recovered.
