# ULT-CNN FPGA Accelerator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25433654.svg)](https://doi.org/10.5281/zenodo.25433654)

**LLM-assisted RTL design of a CNN inference accelerator on a low-cost FPGA (Sipeed Tang Nano 20K), deployed on a small autonomous vehicle to offload lane-scene inference from a Raspberry Pi.**

A 2,977-parameter dual-input CNN ("ULT CNN", the *dual-input lane CNN* in the paper) classifies the lane scene into six driving actions plus an intersection score. Its complete integer inference datapath runs in on-chip memory of a Gowin GW2AR-18C FPGA, receives preprocessed camera frames from a XIAO ESP32S3 over UART, and returns a 36-byte result packet to the Raspberry Pi 3B+, which drives the motors through an Arduino UNO. Correctness is established in six stages, each checked against its own oracle, plus a synthesis/placement build gate on every build: float model, integer reference validated against the float model, RTL simulation, board replay, live camera link, and the vehicle.

> **LLM disclosure.** See [Use of generative AI](#use-of-generative-ai-생성형-ai-활용-범위).

---

## System overview

```
 Camera A (OV5647, CSI) ──────────────────────────────► Raspberry Pi 3B+ ── YOLOv5n + control
                                                              ▲   │
 Camera B (OV3660) ─► XIAO ESP32S3 ─── UART 460,800 bps ──►  Tang Nano 20K │ USB serial
                      preprocessing    4,370-byte frame      CNN inference │ (36-byte result)
                      (contract 0x0201)                       20 MHz core   ▼
                                                             Arduino UNO + PCA9685 ─► 4 mecanum wheels
                                                             (400 ms watchdog, ultrasonic stop)
```

* **Steering input** – discards the top 25 % (30 rows) of a 160×120 grayscale frame, keeps the near field, downsamples to 64×64, binarises (≥ 127 → 255, else 0), box-downsamples to 16×16 (256 B).
* **Context input** – full frame → 64×64 (4,096 B).
* **Context gating** – a context score ≥ 5,810 activates the slow-down context (final class = stop); on the vehicle, ≥ 4,500 holds an active context, which is released 1.5 s after the last hold ([`rtl/quant_config.vh`](rtl/quant_config.vh): `CONTEXT_ACTIVATE_Q`, `CONTEXT_KEEP_Q`).
* **Accelerator** – one shared 16×16-bit MAC and one activation memory serve the steering path and then the context path; signed 16-bit weights/activations with per-layer Q-formats, 64-bit accumulator, 2,977 parameters stored as ten `$readmemh` files in block RAM. A frame always takes exactly 632,216 cycles (31.611 ms at 20 MHz).
* **Link** – stop-and-wait UART 8N1 frames (460,800 bps): 16-byte header + 4,352 bytes of image data + CRC16 (4,370 B). The FPGA returns each result packet to the XIAO on a second UART line (Tang pin 74), which closes the stop-and-wait handshake, and sends the same packet to the Pi over the board's USB serial bridge (pin 69). The 36-byte result carries frame ID, timestamp, cycle count, model ID, raw class, context flags, 32-bit context score and CRC16.

Figures (KSEF 2027 paper v24, Figs. 1–10, Korean labels): [`docs/figures/`](docs/figures/README.md) (design and verification flow, system overview, board and placement, Webots track, preprocessing, accelerator datapath, control sequence, confusion matrix, latency, vehicle). Table numbers in this README refer to the MCSoC 2027 submission (v12).

## Key results

Every number below is read from the JSON/report files linked in the last column.

| Item | Result | Evidence |
|---|---|---|
| Held-out accuracy (2,406 images, 6 classes) | **85.41 %** (macro F1 0.7772); integer model identical to float on all 2,406. Split by input hash, not by drive; not a generalization estimate for unseen drives | [`results/training/crossing_fix_20261011/verification_summary.json`](results/training/crossing_fix_20261011/verification_summary.json), [`results/fpga_release_20261025/quantization_report.json`](results/fpga_release_20261025/quantization_report.json) |
| Integer vs. float model (4,569 images, 5 sets) | final class 4,569 / 4,569, raw class 4,568 / 4,569, **0 saturations** | [`quantization_report.json`](results/fpga_release_20261025/quantization_report.json) |
| RTL simulation vs. integer reference | **26 / 26 frames** (13 vectors × 2), every layer tensor equal | [`results/fpga_release_20261025/rtl_verification.json`](results/fpga_release_20261025/rtl_verification.json) |
| Cycles per frame | **632,216 cycles @ 20 MHz** (31.611 ms), input-independent | `rtl_verification.json`, [`direct_link…/report.json`](results/direct_link_20261031/runs/20261031_102155_709187/report.json) |
| Board replay (PC → FPGA over UART) | **24 / 24 responses** equal (14 distinct inputs, all 6 classes); corrupted-CRC and truncated frames rejected (2 / 2) | [`results/fpga_uart_test_20261031/hardware_verification.json`](results/fpga_uart_test_20261031/hardware_verification.json) |
| Live camera link (OV3660 → XIAO → FPGA) | **5 / 5 frames**: all 4,352 preprocessed bytes and the FPGA output equal PC recomputation | [`results/direct_link_20261031/runs/20261031_102155_709187/report.json`](results/direct_link_20261031/runs/20261031_102155_709187/report.json) |
| Defects exposed during LLM-assisted design | **3** — integer saturation (55,532 clipped values), LUT overflow (IF0008), invalid clock-site constraint (CT1130); each exposed by a different oracle (paper Table IV) | [`results/defects/`](results/defects) |
| Fault injection into RTL/weights | **16** single faults: layer-wise checks detect **12**, final class alone would detect 5; comparator negative controls 14 / 14 | [`verification/mutation/`](verification/mutation) |
| Camera-link round trip (5-frame mean) | **128.723 ms** (serial sum 127.66 ms: 94.835 ms UART input bound + 31.611 ms core + input load + result packet) | [`results/direct_link_20261031/direct_stage_status.json`](results/direct_link_20261031/direct_stage_status.json) (`direct_UART_round_trip_us`) |
| Routed design (with camera link) | 2,970 / 20,736 logic, 962 / 15,750 registers, 44 / 46 BSRAM; 20 MHz met, Fmax 21.837 MHz, 0 setup / 0 hold violations | [`results/direct_link_20261031/cnn_direct_board_build.json`](results/direct_link_20261031/cnn_direct_board_build.json) |
| Pi CPU inference (OpenCV DNN, 1 thread, float32) | 7.363 ms per inference — faster than the FPGA core for this tiny model | [`results/cpu_comparison/pi_cpu_comparison.json`](results/cpu_comparison/pi_cpu_comparison.json) |
| **Host CPU at equal result rate** (32 results, ≈ 3.17 Hz) | one-core usage **4.541 % → 0.689 %** (−84.8 %); CPU time per result 14.190 ms → 2.160 ms¹ | `pi_cpu_comparison.json` (`paced_CPU`, `FPGA_receiver_only`) |
| Continuous reception on the Pi (30 s) | 95 valid results, 0 CRC errors, mean interval 315.150 ms | [`results/rpi_receiver_20261031/runs/pi_live_01/summary.json`](results/rpi_receiver_20261031/runs/pi_live_01/summary.json) |
| Supervised vehicle runs (5 s / 10 s, YOLO off) | 16 / 32 valid FPGA frames, 35 / 75 motor ACKs, stop ACK verified; the 5-s run passed a sharp-left section; the 10-s run left the lane | [`results/vehicle_control_20261031/runs/`](results/vehicle_control_20261031/runs) |
| Concurrent YOLO + FPGA (30 s, motors off) | 89 FPGA results (0 CRC errors) while YOLOv5n processed 12 frames; power-limit flag raised | [`results/pi_vision_20261031/runs/joint_after_cable/summary.json`](results/pi_vision_20261031/runs/joint_after_cable/summary.json) |

¹ In the Pi mode the inputs were preprocessed float32 planes (capture and preprocessing excluded from both modes); the CPU frequency was not fixed (1.4 GHz before, 600 MHz after the test).

**Scope.** This is a single-design proof-of-concept. The FPGA core is slower than the Pi CPU; its value is host-CPU offload. The vehicle runs were short and supervised and establish functional integration, not driving performance; no run combined YOLO, FPGA inference, and motors. The model was trained on Webots simulator images. The absence of saturation was confirmed in-sample (the same 4,569 images set and checked the Q-formats), and the result packet has no saturation flag. Power and energy were not measured.

## Repository layout

```
rtl/                 Verilog/SystemVerilog RTL, quant_config.vh
  weights/           ten weight/bias .hex files ($readmemh) + weights.bin
fpga/
  build.tcl          Gowin build script (top: cnn_direct_board)
  constraints/       board.cst (pins, PLL site), board.sdc (20 MHz)
  core_only_synthesis/  core-only synthesis script used during design
  reports/           archived Gowin reports (routed board design, core-only synthesis)
firmware/
  xiao/              XIAO ESP32S3 camera capture + preprocessing + UART sender (Arduino)
  uno/               Arduino UNO motor driver (PCA9685, watchdog, ultrasonic stop) + host-side unit test
host/pi/
  rpi_receiver/      result-packet decoder and receiver (CRC, staleness, policy)
  vehicle_control/   drive protocol, supervised/automatic driving, vehicle configs, unit tests
  pi_vision/         YOLOv5n worker + concurrent lane/vision run
  cpu_comparison/    ONNX export, fixtures and the Pi CPU-vs-FPGA benchmark
  CAR_START.py       launcher (check / ports / preview / fixed / drive / stop)
model/
  model.py, inference.py, train_*.py, finetune_*.py   PyTorch model, training and fine-tuning
  fpga_export/       fixed-point conversion (export_fpga.py) and integer reference (predict_integer.py)
  user_runs/         trained checkpoints (final: crossing_fix_20261011/best_model.pt, 18 KB)
  webots/            Webots worlds, track images, controllers and dataset tooling
verification/
  tb/                core_tb.sv, packet_tb.sv, stream_tb.sv
  vectors/           13 test vectors with every intermediate layer tensor
  logs/              archived simulation logs
  verify_rtl.py      runs all vectors through RTL simulation (Icarus Verilog)
results/             JSON evidence behind the numbers above
docs/                figures, hardware pin reference, provenance notes
```

See [`docs/PROVENANCE.md`](docs/PROVENANCE.md) for where every file came from and which path constants were adapted for this layout.

## Hardware

| Part | Role |
|---|---|
| Sipeed **Tang Nano 20K** (Gowin GW2AR-LV18QN88C8/I7, 20,736 LUT4, 46 BSRAM) | CNN inference accelerator, 27 MHz board clock → 20 MHz PLL |
| Seeed **XIAO ESP32S3** + **OV3660** camera | lane camera (B), preprocessing, UART frame sender |
| **Raspberry Pi 3B+** + OV5647 CSI camera | host: YOLOv5n object detection (camera A), result receiver, driving decisions |
| **Arduino UNO** + **PCA9685** PWM driver | motor control, 400 ms watchdog, ultrasonic stop at 5 cm (TRIG D11 / ECHO D12) |
| Four-wheel mecanum chassis (Roboduino V2 class) | vehicle |

Wiring (from [`direct_stage_status.json`](results/direct_link_20261031/direct_stage_status.json) and [`board.cst`](fpga/constraints/board.cst)):

| From | To |
|---|---|
| XIAO D6 / GPIO43 (TX) | Tang pin 73 (header J6-1, `xiao_rx`) |
| XIAO D7 / GPIO44 (RX) | Tang pin 74 (header J6-2, `xiao_tx`) |
| XIAO GND | Tang GND |
| Tang onboard USB (BL616 debugger UART, pin 69 `uart_tx`) | Raspberry Pi USB |
| Arduino UNO USB | Raspberry Pi USB |

Pin label reference: [`docs/hardware/Tang_pin_label.png`](docs/hardware/Tang_pin_label.png). Schematic: [Sipeed Tang Nano 20K wiki](https://wiki.sipeed.com/hardware/en/tang/tang-nano-20k/nano-20k.html).

## Build and run

### 1. RTL simulation (reproduces the 26/26 result)

Requires [Icarus Verilog](https://steveicarus.github.io/iverilog/) (`iverilog`, `vvp` on `PATH`, or set `IVERILOG_BIN`).

```bash
python verification/verify_rtl.py
# -> PASS lines for 13 vectors x 2 frames, cycles=632216; report in verification/out/rtl_verification.json
```

### 2. FPGA bitstream

Requires Gowin EDA (`gw_sh`).

```bash
gw_sh fpga/build.tcl          # outputs to rtl/impl/pnr/cnn_direct_board.fs
openFPGALoader -b tangnano20k -f rtl/impl/pnr/cnn_direct_board.fs   # write to flash
```

The original bitstream (SHA-256 `65150b3c…`, listed in `cnn_direct_board_build.json`) is not committed; it is attached to the [`v1.1-mcsoc2027` release](https://github.com/justjs4evr/ult-cnn-fpga/releases/tag/v1.1-mcsoc2027).

### 3. XIAO ESP32S3 firmware

```bash
arduino-cli compile --fqbn "esp32:esp32:XIAO_ESP32S3:PSRAM=opi,USBMode=hwcdc,CDCOnBoot=default,PartitionScheme=default_8MB" firmware/xiao/ULT_Direct_Camera
arduino-cli upload  --fqbn "esp32:esp32:XIAO_ESP32S3:PSRAM=opi,USBMode=hwcdc,CDCOnBoot=default,PartitionScheme=default_8MB" -p <PORT> firmware/xiao/ULT_Direct_Camera
```

### 4. Arduino UNO firmware

Requires the *Adafruit PWM Servo Driver* library.

```bash
arduino-cli compile --fqbn arduino:avr:uno firmware/uno/ULT_Vehicle_Control
arduino-cli upload  --fqbn arduino:avr:uno -p <PORT> firmware/uno/ULT_Vehicle_Control
```

### 5. Raspberry Pi host

```bash
cd host/pi
pip install -r requirements_control.txt
python3 CAR_START.py check              # configuration and file checks
python3 CAR_START.py ports              # list FPGA / UNO serial ports
python3 CAR_START.py preview            # receive FPGA results without driving motors
python3 rpi_receiver/receiver.py --seconds 30 --output run.json   # stand-alone receiver
python3 -m unittest discover vehicle_control   # host-side unit tests
```

Driving modes (`fixed`, `drive`) require `--clear-floor --motor-power-on` and should only be run under supervision. Speeds are set by the six PWM values in `DRIVE_SETTINGS.json`.

### 6. Model training and fixed-point export

```bash
pip install -r model/requirements.txt
python model/train_classified_images.py --help
python model/fpga_export/export_fpga.py      # Q-format conversion, weights, vectors, integer-vs-float report
```

`export_fpga.py` writes its outputs (weights, `quant_config.vh`, vectors, report) into `model/fpga_export/`; the committed copies live in `rtl/`, `verification/vectors/` and `results/`.

## Data

The training dataset (23,948 Webots images in six classes, hand-labelled, split by input hash into 19,169 / 2,373 / 2,406) is not included because of its size. **Data is available on request.**

## Citation

The current version is [`v1.3-mcsoc2027`](https://github.com/justjs4evr/ult-cnn-fpga/releases/tag/v1.3-mcsoc2027) (generative-AI disclosure for both papers, KSEF 2027 and MCSoC 2027; not archived on Zenodo); all versions: [10.5281/zenodo.25409737](https://doi.org/10.5281/zenodo.25409737). Latest archived: `v1.2-ksef2027` [10.5281/zenodo.25433654](https://doi.org/10.5281/zenodo.25433654). Earlier: `v1.1-mcsoc2027` [10.5281/zenodo.25410341](https://doi.org/10.5281/zenodo.25410341), `v1.0-mcsoc2027` [10.5281/zenodo.25409738](https://doi.org/10.5281/zenodo.25409738).

The accompanying paper (submitted to IEEE MCSoC 2027):

```bibtex
@unpublished{choi2027ultcnn,
  author = {Doyoun Choi},
  title  = {From {LLM}-Generated {RTL} to a Moving Vehicle: Staged Verification of a Low-Cost {FPGA} {CNN} Accelerator for Host-{CPU} Offload},
  note   = {Submitted to IEEE MCSoC 2027},
  year   = {2027}
}
```

## Use of generative AI (생성형 AI 활용 범위)

OpenAI Codex generated the design files and software listed in Section III-D of the paper, including the RTL, testbenches, and host and UNO software, and applied the injected faults. The author defined the specifications, model, oracles, and fault categories, and carried out the hardware integration and physical inspection. The author takes full responsibility for the content.

OpenAI Codex는 논문 III-D절에 열거된 설계 파일과 소프트웨어(RTL, 테스트벤치, 호스트·UNO 소프트웨어 포함)를 생성하고 결함 주입을 적용하였다. 연구자는 사양, 모델, 판정 기준(오라클), 결함 범주를 정의하고 하드웨어 통합과 물리적 점검을 수행하였다. 내용에 대한 모든 책임은 연구자에게 있다.

## License

Released under the [MIT License](LICENSE). Third-party components keep their own licenses.

## Acknowledgment

Third-party components: [pyserial](https://github.com/pyserial/pyserial) (BSD-3-Clause, installed via pip), Adafruit PWM Servo Driver library, ESP32 camera driver, YOLOv5n (Ultralytics), Webots.
