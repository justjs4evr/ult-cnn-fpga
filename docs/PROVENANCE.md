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
* The README round-trip row (128.723 ms, as in the paper) cites `results/direct_link_20261031/direct_stage_status.json` (`direct_UART_round_trip_us.mean = 128723.2`).
* The direct-link run included here (`20261031_102155_709187`) has a 5-frame mean round trip of 128.692 ms; `direct_stage_status.json` records a separate 5-frame measurement with mean 128.723 ms (min 128.309, max 129.119 ms).

## Paper figures (replaced 2026-12-20)

`docs/figures/` holds Figs. 1–10 of the KSEF 2027 paper (v24), copied unchanged from `figs_v/` and `figs/` of its LaTeX bundle, with sources from `figure_sources/`. They replace the MCSoC 2027 v12 figures, which remain in tag `v1.1-mcsoc2027`.

| File | SHA-256 |
|---|---|
| `docs/figures/fig_process.pdf` | `a123602132cdc56e39aeed2d7c34aed3a0dbf67ed7a54b5e236c1c41a73bf081` |
| `docs/figures/fig_system.pdf` | `d82a9064b1fad70ee808495b877ad1376ce8d7568f75804a143a7c18b46f116d` |
| `docs/figures/fig_board.pdf` | `5750446c2cc3d51f6596690b1127147857d51a598cc032db357f931942ee67ab` |
| `docs/figures/photo1_track.png` | `9e9448614a8566cb7586f18f6da3aa392b071fba4f8550eea3c74287a5ebb0f3` |
| `docs/figures/photo1_cam.png` | `57d3d01cecd111024ea6e655866fc5f288a5801bcc39c5daf794da5b7151fd28` |
| `docs/figures/fig_preproc.pdf` | `450c8e1f3c0c983470c0505f60c7dc47ebd3394307a90c6dc3dc9748941493a0` |
| `docs/figures/fig_accel.pdf` | `92bd1f75c39d9ada277c48d63bbe4e26e7da69c44b2138157b45f180fa036cae` |
| `docs/figures/fig_fsm.pdf` | `0d7f9ff0794da87e5758006c1190afbc0ebce032cfa9e20e7209b4f112bfc214` |
| `docs/figures/fig_confusion.pdf` | `22160acd0d48316224ed2b878199e6055af54388da456728af9c4cf54e99afee` |
| `docs/figures/fig_latency.pdf` | `82ef15c642a9290b5bbf2ad29b43efc0b50e088d3cc45c31b201ccc21e37dbc4` |
| `docs/figures/photo2_car.png` | `8628c4e602a2f762fa0682f0e5981623c0293438b16a24a095e0eaedb290f0b1` |
| `docs/figures/photo2_track.png` | `aab0ae40418a18290a05244e31a734ad03ad623c08fbb11d5d7a7a188fb50d79` |

## Defect and fault-injection evidence (added 2026-12-19)

Copied from the author's evidence bundle `KSEF_ULT_CNN_Stage3_evidence` (its `SHA256SUMS.txt` verified: 86 / 86 files match).
`defect_logs/` → `results/defects/` (`saturation/`, `lut_overflow/`, `clock_constraint/`); `mutation_test_20261211/` → `verification/mutation/`.
The 2026-10-25 conversion and synthesis logs were restored by the bundle's author from console output in the run records (see `results/defects/README.md`); the 2026-10-31 board files are originals.

Sanitisation: in `results/defects/clock_constraint/logs/*.log` the Windows user name in `C:/Users/<name>/AppData/…` was replaced with `<USER>`; these two files therefore differ from the bundle's hashes. No other file was changed. `run_all.sh` was not adapted (its Python driver is not in the bundle).

| File | SHA-256 (as committed) |
|---|---|
| `results/defects/clock_constraint/logs/led_bringup_build_20261030T235715Z.log` | `482a133f86edd48d62888f4f80f99fdd49ea403aab8249e911c21452846db61e` |
| `results/defects/clock_constraint/logs/led_bringup_build_20261030T235722Z.log` | `748619430d1371c6976d75463f0d198eea771a71299d81e4ab21f0b46b7f5391` |
| `results/defects/clock_constraint/physical_observations.json` | `3dc5876ddaccd47d66abf75ad7420e47fdece61b8c2122069430c75dc0d69f53` |
| `results/defects/lut_overflow/20261025_081758_GOWIN_IF0008.log` | `7bb702cbeb139d55a948022dce0d64df3b234e811e5cd53cdbcab9b1dbdc04ef` |
| `results/defects/lut_overflow/20261025_081923-081944_GOWIN_success.log` | `e91b5803ac46b5fb7bcacc21c26a1304dd11d6c329645f0178aeb0999df985af` |
| `results/defects/saturation/20261025_081332_conversion.log` | `43217a2c5bd10291023874853a1a92d6c8f0e3685ae143ecffeb87cb4836403b` |
| `results/defects/saturation/20261025_081518_conversion.log` | `e7be0f86df66e620c1b83a47e102c0f3f75641aa8083f61ade548650593292a8` |
| `results/defects/saturation/20261025_081616_conversion.log` | `508ae51aeb2ebba05831ecbf3b73739e04ae23145271993b4f75cfc69f038054` |
| `verification/mutation/baseline/rtl_verification.json` | `2f517348f2416a3a37c25b0d9cccf9cccae44b264792730a740209fd74a83297` |
| `verification/mutation/baseline/simulation_final/class_left.log` | `3a417a3ae8b991db29e98afdf627ea95eb4c1b7736b01ba87776e9dce81ac3d3` |
| `verification/mutation/baseline/simulation_final/class_right.log` | `37fdfe2054d020580cd5a5c80a737d8e58ff4d4c45e6d7e5e48d093d1eea01c5` |
| `verification/mutation/baseline/simulation_final/class_sharp_left.log` | `000cdab4fa269fd1a74eb520d6da1f0fa0675dfe2645dc2784650da4f5ec1c0e` |
| `verification/mutation/baseline/simulation_final/class_sharp_right.log` | `e6298e864f174841868218c224e6ed08a13d582cad563a34229f17ae63fae627` |
| `verification/mutation/baseline/simulation_final/class_stop.log` | `b03b04664129d13dab958f9530bab3b2c05120671efcd46f6b51b62e267f56ff` |
| `verification/mutation/baseline/simulation_final/class_straight.log` | `12ee328f76bc0b8a3c849a8cd8868ccad47899e9cf0aedd37efe480d0b4f5949` |
| `verification/mutation/baseline/simulation_final/context_clear.log` | `b7dcaddf32db8fd66c9c9a80ff92876c0b5c71baffea32da4980868c3abcc6cd` |
| `verification/mutation/baseline/simulation_final/crossing_activate.log` | `0480f41262de9f5df2f85e6ddd02dae1af88ede53b8fc8e05130ddc7b66ee040` |
| `verification/mutation/baseline/simulation_final/stress_border.log` | `6b95105e0e668c468ba87a22c797d3d35c1f2c1294512841737a14e26c831752` |
| `verification/mutation/baseline/simulation_final/stress_checker.log` | `f8f391f0a3c2317e1868ecc66201684215ee4b9ac7e46e0fe34688498f988feb` |
| `verification/mutation/baseline/simulation_final/stress_random.log` | `9dff558c1ba5f19346b37c929529dba0648c08b8c5f06fe67a404e854d9b48fd` |
| `verification/mutation/baseline/simulation_final/stress_white.log` | `2a261fde77d2a5228f448d55e97d38d501717d144866b0c4880024ffedb0efcd` |
| `verification/mutation/baseline/simulation_final/stress_zero.log` | `afa5dc0fd8d20f61b148a6bf2fdcf5db5954c860fb90d4e0fbb37469cac1327a` |
| `verification/mutation/mutants/M01.diff` | `b4fd5c617bf06a45d807414351caa8d875377ae8275de7a42054250aeb1673c2` |
| `verification/mutation/mutants/M01/change.diff` | `b4fd5c617bf06a45d807414351caa8d875377ae8275de7a42054250aeb1673c2` |
| `verification/mutation/mutants/M02.diff` | `289c29b96e08db8fd8372bf4ff16e45b5b50f5d7285dbf5ab233b45a6ad3a681` |
| `verification/mutation/mutants/M02/change.diff` | `289c29b96e08db8fd8372bf4ff16e45b5b50f5d7285dbf5ab233b45a6ad3a681` |
| `verification/mutation/mutants/M03.diff` | `df71cd796033dba769c41c0b4ca71e507739043162dfda9d6db8212873b8499c` |
| `verification/mutation/mutants/M03/change.diff` | `df71cd796033dba769c41c0b4ca71e507739043162dfda9d6db8212873b8499c` |
| `verification/mutation/mutants/M04.diff` | `3f013933af79457ff21306a7b755b33a9c9a8df30415d0dd0c87062b95e2d499` |
| `verification/mutation/mutants/M04/change.diff` | `3f013933af79457ff21306a7b755b33a9c9a8df30415d0dd0c87062b95e2d499` |
| `verification/mutation/mutants/M05.diff` | `6c3c016d6dd09d7e90185f2ff17baa12a4a1b4baa1c20684f3204d31e306ce60` |
| `verification/mutation/mutants/M05/change.diff` | `6c3c016d6dd09d7e90185f2ff17baa12a4a1b4baa1c20684f3204d31e306ce60` |
| `verification/mutation/mutants/M06.diff` | `707fc20cdbeaae31ab4d97216573f1411631f725ff7975677105e0074f773ee6` |
| `verification/mutation/mutants/M06/change.diff` | `707fc20cdbeaae31ab4d97216573f1411631f725ff7975677105e0074f773ee6` |
| `verification/mutation/mutants/M07.diff` | `9ae2527cfceed51789e4ceef44c848653c09eeaf42a759bf42ae46db6c167098` |
| `verification/mutation/mutants/M07/change.diff` | `9ae2527cfceed51789e4ceef44c848653c09eeaf42a759bf42ae46db6c167098` |
| `verification/mutation/mutants/M08.diff` | `c3884fb51c297dfd1a31e37d77f4201f7c33e17152d6b82772439788e63161a8` |
| `verification/mutation/mutants/M08/change.diff` | `c3884fb51c297dfd1a31e37d77f4201f7c33e17152d6b82772439788e63161a8` |
| `verification/mutation/mutants/M09.diff` | `7a800b31cdefe3358c63ed4f1b64d487db13b146c5b024f7e544287801a12eb3` |
| `verification/mutation/mutants/M09/change.diff` | `7a800b31cdefe3358c63ed4f1b64d487db13b146c5b024f7e544287801a12eb3` |
| `verification/mutation/mutants/M10.diff` | `aa7c8d654d1c57754880bf81501509e70d3bc57bf3bf3121bef0267ac1ca04d3` |
| `verification/mutation/mutants/M10/change.diff` | `aa7c8d654d1c57754880bf81501509e70d3bc57bf3bf3121bef0267ac1ca04d3` |
| `verification/mutation/mutants/M11.diff` | `309414ac28cf3a287105fb812f70ea0ccaa62002d4b9c81913a0222e11315362` |
| `verification/mutation/mutants/M11/change.diff` | `309414ac28cf3a287105fb812f70ea0ccaa62002d4b9c81913a0222e11315362` |
| `verification/mutation/mutants/M12.diff` | `f423c9550677943cfabdbd569c0220b99515725a4b5b256823ec641e53edeb36` |
| `verification/mutation/mutants/M12/change.diff` | `f423c9550677943cfabdbd569c0220b99515725a4b5b256823ec641e53edeb36` |
| `verification/mutation/mutants/M13.diff` | `8bee9b9ee9185d9a539a1739b751d8e1c249bdf46156a10c4aaa0801b6e9fa95` |
| `verification/mutation/mutants/M13/change.diff` | `8bee9b9ee9185d9a539a1739b751d8e1c249bdf46156a10c4aaa0801b6e9fa95` |
| `verification/mutation/mutants/M14.diff` | `2957724c4959c7ef3553727626acfebcc8894080b0ea1f69203a5c334278b3b8` |
| `verification/mutation/mutants/M14/change.diff` | `2957724c4959c7ef3553727626acfebcc8894080b0ea1f69203a5c334278b3b8` |
| `verification/mutation/mutants/M15.diff` | `1f6ed2f86d1848e27958fe87992d0eb6caf97d7fb617146f52c64d62522675ff` |
| `verification/mutation/mutants/M15/change.diff` | `1f6ed2f86d1848e27958fe87992d0eb6caf97d7fb617146f52c64d62522675ff` |
| `verification/mutation/mutants/M16.diff` | `b458e99ee7f05a78d32562219577a201b9108ea0bb14c9177e6dc1744b66de47` |
| `verification/mutation/mutants/M16/change.diff` | `b458e99ee7f05a78d32562219577a201b9108ea0bb14c9177e6dc1744b66de47` |
| `verification/mutation/negative_controls/class_result_plus1/simulation.log` | `ec76e8c7d5c2fb1a47e51ff409d6e220d14e84de8c79c71d330c5ab720c27770` |
| `verification/mutation/negative_controls/context_conv1_plus1/simulation.log` | `4deb87854b7d17b2aa50232a4e19ec8df194dbc3a13de791f6f71054d1f6b851` |
| `verification/mutation/negative_controls/context_conv2_plus1/simulation.log` | `44e0c1d6a6af846ceb9d01c6afce99177a71f4aa3040a5f4680cf8097353a7be` |
| `verification/mutation/negative_controls/context_logit_plus1/simulation.log` | `f200d974c7e9d5d6823e597458f373ca35e78df25c96966aa4586375623b0dbf` |
| `verification/mutation/negative_controls/context_pool1_plus1/simulation.log` | `38f8d64a3a2b6d0e1e4b89efe58e83d391783bcd4a27c597c787f99d213c2fcf` |
| `verification/mutation/negative_controls/context_pool2_plus1/simulation.log` | `4cdd4dc382fd740e8ff12882142a6e596561fed562399fb20f656f2873516461` |
| `verification/mutation/negative_controls/legacy_conv1_plus1/simulation.log` | `7c6287fafc00ec5796b0a833fb289732102dc95d0c24da354f805e8db6fa437e` |
| `verification/mutation/negative_controls/legacy_conv1_short/simulation.log` | `0c77e2b7b312fd5c765760df635a7d6d09c37a2b6d735dab8069022f6fc69895` |
| `verification/mutation/negative_controls/legacy_conv2_plus1/simulation.log` | `121ac365f829e73575396ba0bda1edd133cf8e53184aa90d6ddca512ad6394e0` |
| `verification/mutation/negative_controls/legacy_fc1_plus1/simulation.log` | `7de1bdc01a8e09e6582c125ef58b49c7a8606a2c32c8656fe277cf0b3551972a` |
| `verification/mutation/negative_controls/legacy_logits_plus1/simulation.log` | `7f1b02506b145cebda087341441dfe6e5fea77c8f5227e2cda7895a34f30a16c` |
| `verification/mutation/negative_controls/legacy_pool1_plus1/simulation.log` | `e9944dcbff6ad1ed57ce989fd003e215788fe6024729ac17685ae039a6c9cb67` |
| `verification/mutation/negative_controls/legacy_pool2_plus1/simulation.log` | `02ba29acd61715f3e851ec69330dd516fb7f684aa6efd4ab463d04dab0c41af9` |
| `verification/mutation/negative_controls/raw_class_plus1/simulation.log` | `3699f3eaaace15a2485f95cb3105088d43a143511d2b384e603f8bd396c574d8` |
| `verification/mutation/negative_controls/results.json` | `bd9854290abcdab2ee48306f9fff4df5dddf996a40e353007f983917c4e65cb7` |
| `verification/mutation/report.json` | `f965e3804f68c3e545d57f67d447845e26cd63d32437fb0aa196e8ee426facc4` |
| `verification/mutation/run_all.sh` | `4f9b497c5976f2d9e2e32793c3bf9ab47cf0d5cbc0d16e371bb7d0083e33ef54` |
| `verification/mutation/summary.md` | `eafc5b56b1a4f87aff72e0554c407a8c987a718f8ed9d7bb578aa1d973fad471` |
