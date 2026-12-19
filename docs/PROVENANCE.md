# Provenance

This repository was assembled on 2026-11-23 by **copying** files from the author's project archives (nothing was moved or deleted at the source). RTL, weights and firmware were byte-identical (SHA-256) across all archived copies.

## Sources

| Source archive | Used for |
|---|---|
| `handoff_20261101_CNN_vehicle/AICAR_CNN_Vehicle` (final hand-off, 2026-11-01) | `rtl/`, `rtl/weights/`, `fpga/constraints/`, `fpga/build.tcl`, `fpga/reports/direct_board/`, `firmware/`, `host/pi/` (newest versions of `vehicle_control`, with `--fpga-port`), `model/*.py`, final checkpoint, vehicle evidence |
| `research_paper_20261101` (paper evidence bundle) | `results/` (most JSON), `host/pi/pi_vision/`, `host/pi/cpu_comparison/`, training scripts, upstream checkpoints, `docs/figures/` |
| `handoff_20261025/AICAR` (FPGA release hand-off, 2026-10-25) | `verification/` (testbenches, 13 vectors, simulation logs, verify scripts), `results/fpga_release_20261025/synthesis_report.json` and related reports, `fpga/core_only_synthesis/`, `fpga/reports/core_only/`, Webots worlds/controllers/tooling |

The original directory names (e.g. `fpga_release_20261025`, `direct_link_20261031`) are kept under `results/` so that evidence files match the paths referenced inside them.

## Path adaptations

Only path constants were changed so that the code runs from this layout; no logic was changed.

| File | Change |
|---|---|
| `host/pi/CAR_START.py` | `ULT_CNN/vehicle_control_20261031` → `vehicle_control` |
| `host/pi/CAMERA_USB.py` | `ULT_CNN/rpi_receiver_20261031/vendor` → `rpi_receiver/vendor` (pyserial now comes from pip) |
| `host/pi/vehicle_control/*.py`, `host/pi/pi_vision/run_joint.py` | `rpi_receiver_20261031` → `rpi_receiver` |
| `host/pi/cpu_comparison/benchmark_cnn_on_pi.py` | receiver path `~/AICAR/ULT_CNN/rpi_receiver_20261031` → repository-relative `host/pi/rpi_receiver` |
| `host/pi/cpu_comparison/prepare_cnn_cpu_comparison.py` | `C:\AICAR\…` paths → repository-relative (`model/`, `verification/vectors/`, output next to the script) |
| `host/pi/requirements_control.txt` | comment updated (vendored pyserial not included) |
| `model/evaluate_images.py` | default dataset `C:\AICAR\main_classified_images` → `data/main_classified_images` |
| `verification/verify_rtl.py` | uses `../rtl` and `tb/`, finds Icarus Verilog on `PATH`/`IVERILOG_BIN` instead of a bundled copy, writes to `verification/out/` |
| `fpga/build.tcl` | runs from `rtl/` so `$readmemh("weights/…")` resolves; constraints from `fpga/constraints/` |

After these changes: `verification/verify_rtl.py` reproduced **26/26 PASS, 632,216 cycles** with Icarus Verilog, and the host unit tests (`python -m unittest discover vehicle_control`) passed **26 tests**. The adapted `fpga/build.tcl` has **not** been re-run (Gowin EDA was not available at assembly time).

## Sanitisation

* `results/rpi_receiver_20261031/pi_execution.json`: the Raspberry Pi LAN address and Linux user name were replaced with `<PI_HOST>` and `<PI_USER>`.
* No passwords, API keys, Wi-Fi credentials or e-mail addresses were found in the copied code. `token` in the UNO protocol is a per-session random number, not a secret.
* Absolute paths of the form `C:\AICAR\…` inside archived logs/JSON were left unchanged as part of the evidence; they contain no personal information.

## Not included

| Item | Reason |
|---|---|
| Training/evaluation images (23,948 labelled Webots images; raw captures; `AICAR_*데이터*.zip`, ~2.3 GB) | size — available on request |
| `cnn_direct_board.fs` bitstream (7.3 MB) | build artefact. Attached to GitHub release `v1.0-mcsoc2027`; copied from `handoff_20261101_CNN_vehicle/AICAR_CNN_Vehicle/ULT_CNN/direct_link_20261031/bitstreams/`, SHA-256 `65150b3cf6f58d8474c640959b46e0c9432ae4f189e427e9e2f2fe74660663f3` (equal to `cnn_direct_board_build.json`) |
| ESP32 build outputs (`.elf`, `.map`, `.merged.bin`), UNO `.hex` | build artefacts |
| Bundled Icarus Verilog binaries, Python `.venv`, vendored pyserial sources | third-party tools; install separately |
| `predictions.csv`, dataset split manifests (1–3 MB CSV) | derived from the dataset |
| Webots auto-collection job/status logs and episode metadata | runtime logs |
| Paper PDFs and LaTeX sources | withheld for now |

## Known gaps

* `verification/tb/stream_tb.sv` reads `test_data/*.hex` files that were not present in any archive; that testbench is included for reference only.
* Searched again on 2026-12-19 in `handoff_20261025`, `handoff_20261101_CNN_vehicle`, `research_paper_20261101` (Google Drive and USB copies), `C:\AICAR` and the user profile; still **not found**:
  * Defect evidence for paper Table IV (`results/defects/`): the saturating conversion outputs of 2026-10-25 08:13:32 / 08:15:18 / 08:16:16, the failing (`IF0008`) synthesis log of 08:17 and the 08:19 re-run, the LED build logs of 2026-10-31 08:57 (`CT1130`, `PLL_L[0]`) with the fixed build, and `physical_observations.json` (`fpga_board_test_20261031/`). The archived copies carry copy-time timestamps (10:17) and contain only post-fix outputs.
  * The fault-injection run `mutation_test_20261211/` (`report.json`, `summary.md`, 16 mutant diffs, `run_all.sh`, baseline and negative-control results) for `verification/mutation/`. Because `run_all.sh` is missing, no path adaptation was made and the 12 / 16 result was not re-run. The per-mutant table in `verification/mutation/README.md` is transcribed from the run report `KSEF_Stage3_RTL_변이시험_결과.docx` (SHA-256 `72c36a8c9b5595763bd3a1a40498c02426173e7a8aa944b21469a28d82a1ce97`), which is not committed because its hyperlinks contain a personal cloud-storage ID; its link to `report.json` points to a OneDrive folder where that file no longer exists.
  * `worked_mac_example.json` (Conv1 worked check, output 6,762 at index 190).
  * `asic_scenarios.json`. The paper's ASIC figures are calculations from the 632,216-cycle schedule.
  * Direct-link run `20261031_102534_556656`. The README round-trip row (128.723 ms) therefore cites `results/direct_link_20261031/direct_stage_status.json` (`direct_UART_round_trip_us.mean = 128723.2`).

* The direct-link run included here (`20261031_102155_709187`) has a 5-frame mean round trip of 128.692 ms; `direct_stage_status.json` records a separate 5-frame measurement with mean 128.723 ms (min 128.309, max 129.119 ms).

## Paper figures (added 2026-12-19)

`docs/figures/` was replaced with Figs. 1–6 of paper v12, copied unchanged from `figs/` of `MCSoC2027_FPGA_CNN_LaTeX_v12.zip`, with their sources from `figure_sources/` (only those of the six figures; `fig_fsm_en.tex` is not used in v12 and was not copied).

| File | SHA-256 |
|---|---|
| `docs/figures/fig_system_en.pdf` | `2274a8800a9ccf009ec192382e2dc1212133366c36ab5d0c2c2648b99da86b10` |
| `docs/figures/fig_preproc_en.pdf` | `4e8f87a528c381d6204f809249135f0ba6fe795b891656ce820eb644233cf13f` |
| `docs/figures/fig_process_en.pdf` | `82aa7144fdb8bdb0146c3e0a4152c4fc0887a39338460b2b47e1fe9d2ba70de9` |
| `docs/figures/fig_accel_en.pdf` | `890b9b76ff2cdbd53886dbd1cb3e44e9cc1d9862502b58efcd734dc1b3938f3c` |
| `docs/figures/fig_confusion_en.pdf` | `191dcecc5671611a117f2a92c1216f620a655ba3a203085a9c5a8764ef1e1dd1` |
| `docs/figures/fig_latency_en.pdf` | `05ae7aa5f7b2d5cbd3e7a5361ade336fe4e921249428168c823df8d81f6a4400` |
