# Defects exposed during LLM-assisted design (paper Table IV)

Each defect was exposed by a different oracle, and none was visible to the checks that ran before it. Times are KST.

| Defect | Exposed by | Evidence in this folder | What it shows | Paper |
|---|---|---|---|---|
| Integer saturation | Stage 2 numerical diff (integer vs. float model, 4,569 images) | [`saturation/20261025_081332_conversion.log`](saturation/20261025_081332_conversion.log), [`…081518…`](saturation/20261025_081518_conversion.log), [`…081616…`](saturation/20261025_081616_conversion.log) | First pass: steering Conv2 782, FC1 1,651, FC2 140, context Conv2 52,959 saturations (55,532 in total); final-class mismatches 69 → 1 → 0 over the two re-derivations; raw class 4,568 / 4,569 at the end | Table IV, §V-D |
| LUT overflow | Synthesis (Gowin `IF0008`) | [`lut_overflow/20261025_081758_GOWIN_IF0008.log`](lut_overflow/20261025_081758_GOWIN_IF0008.log), [`lut_overflow/20261025_081923-081944_GOWIN_success.log`](lut_overflow/20261025_081923-081944_GOWIN_success.log) | `fc1_w` inferred as logic: 32,768 LUT4 > 20,736; synthesis completes after the block-ROM change | Table IV, §V-D |
| Invalid clock constraint | Placement (Gowin `CT1130`) | [`clock_constraint/logs/led_bringup_build_20261030T235715Z.log`](clock_constraint/logs/led_bringup_build_20261030T235715Z.log), [`…235722Z.log`](clock_constraint/logs/led_bringup_build_20261030T235722Z.log), [`clock_constraint/physical_observations.json`](clock_constraint/physical_observations.json) | `Illegal PLL location 'PLL_L[0]'` in the LED bring-up build (08:57:15 KST), success 7 s later; LED blink, CNN self-test double blink, and the same after a power cycle from flash | Table IV, §V-D |

**Notes on the files.**
* The three conversion logs and the two synthesis logs were restored from the console output stored in the run records
  of 2026-10-25: line breaks were normalised and consecutive output of the same run was joined in order. No values from
  re-runs were used.
* The LED build logs and `physical_observations.json` are the original files of `fpga_board_test_20261031/`. Log file
  names are UTC (`20261030T235715Z` = 2026-10-31 08:57:15 KST). The Windows user name in the last line of both logs was
  replaced with `<USER>`.
* The LED and self-test observations are the author's visual reports, as recorded in the file.

Post-fix state: [`../fpga_release_20261025/quantization_report.json`](../fpga_release_20261025/quantization_report.json),
[`../fpga_release_20261025/synthesis_report.json`](../fpga_release_20261025/synthesis_report.json),
[`../../fpga/constraints/board.cst`](../../fpga/constraints/board.cst). Hashes: [`../../docs/PROVENANCE.md`](../../docs/PROVENANCE.md).
