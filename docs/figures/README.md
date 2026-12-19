# Figures

Figures 1–6 of the MCSoC 2027 submission (paper v12), copied unchanged from `figs/` of the paper's LaTeX bundle
(`MCSoC2027_FPGA_CNN_LaTeX_v12.zip`). Their sources are in [`sources/`](sources): Python/matplotlib
(`python/`, shared style in `common.py`) and TikZ (`tikz/`, shared style in `common_en.tex`).
`sources/python/fig_preproc_en.py` reads a raw OV3660 frame (`im-003.png`) that is not part of the bundle.
Fig. 7 (vehicle and track photographs) is not included.

| Paper v12 | File | SHA-256 | Source | Replaces (2026-11-01 figure, removed) |
|---|---|---|---|---|
| Fig. 1 System overview | [`fig_system_en.pdf`](fig_system_en.pdf) | `2274a880…6b10` | `python/fig_system_en.py` | — (new) |
| Fig. 2 Preprocessing | [`fig_preproc_en.pdf`](fig_preproc_en.pdf) | `4e8f87a5…f13f` | `python/fig_preproc_en.py` | `preprocess.pdf/.svg`, `camera.png`, `steering16.png`, `context64.png` |
| Fig. 3 Design and verification flow | [`fig_process_en.pdf`](fig_process_en.pdf) | `82aa7144…0de9` | `tikz/fig_process_en.tex` | — (new) |
| Fig. 4 Accelerator datapath | [`fig_accel_en.pdf`](fig_accel_en.pdf) | `890b9b76…8f3c` | `tikz/fig_accel_en.tex` | `architecture.pdf/.svg`, `fsm.pdf/.svg` |
| Fig. 5 Confusion matrix | [`fig_confusion_en.pdf`](fig_confusion_en.pdf) | `191dcecc…1dd1` | `python/fig_confusion_en.py` | `confusion.pdf/.svg` |
| Fig. 6 Latency breakdown | [`fig_latency_en.pdf`](fig_latency_en.pdf) | `05ae7aa5…4400` | `tikz/fig_latency_en.tex` | `intervals.pdf/.svg` |
| — | — | — | — | `cpu_comparison.pdf/.svg`, `resources.pdf/.svg` (not in v12; data in Table VII and the Key results table of the top-level README) |

Full hashes are in [`../PROVENANCE.md`](../PROVENANCE.md). The removed figures remain in the git history (commit `4a1d95c`).
