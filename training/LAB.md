# Lab notes

Results and findings from the training work, oldest first.

## PyTorch on the GPU (2026-12-08)

### Setup

| What | Value |
|---|---|
| Machine | Windows 11, AMD Radeon RX 9070 XT |
| Python | 3.12.10 (`C:\drew-data\.venv`), matching `.python-version` |
| PyTorch (GPU) | `2.9.1+rocmsdk20260116`, HIP 7.2.26024, from AMD's ROCm 7.2 Windows wheels |
| PyTorch (CPU) | `2.9.1+cpu`, for CI and the tests in WSL |

Both are pinned as wheel links with their sha256 in `requirements-rocm.txt` and `requirements-cpu.txt`. The ROCm file
holds only what torch needs (`rocm[libraries]`, `rocm-sdk-core`, `rocm-sdk-libraries-custom`); AMD's page also installs
torchvision, torchaudio and `rocm-sdk-devel`, which Drew doesn't use.

### GPU check

`C:\drew-data\gpu_check.py`: one 4096×4096 float32 matrix multiply, averaged over 5 runs after a warm-up.

| | Time | Notes |
|---|---|---|
| GPU | 8.9 ms | About 15 TFLOPS |
| CPU | 4100.7 ms | Slow for this size (see Findings) |

The results agree within 0.001.

### Tiny MLP

`C:\drew-data\mlp_check.py`: 128 → 1024 → 10 with ReLU, Adam (lr 1e-3), 4096 random samples with random labels,
batches of 512, 10 warm-up steps, then 60 seconds.

| Run | Steps/s | Loss after warm-up | Loss later |
|---|---|---|---|
| GPU, float32 | 1822.0 | 2.2351 | 0.0002 at step 5000 |
| GPU, bfloat16 autocast | 1473.3 | 2.2347 | 0.0002 at step 5000, no `nan` |
| CPU, float32 | 11.1 | 2.2169 | 0.0186 at the end (about 670 steps) |

The loss falls on every run, as the model memorizes the random labels. The warm-up losses differ because the CPU and GPU draw
different random data from the same seed.

### Findings

- **The GPU works.** PyTorch sees the RX 9070 XT as `cuda:0` and trains on it: about 160 times the CPU's steps per
  second on the tiny MLP.
- **bfloat16 autocast works** (no errors, no `nan`, the loss falls as in float32), but on the tiny MLP it was slower:
  1473 against 1822 steps/s. A model this small spends its steps on overhead (launching small kernels, Adam's
  updates), and autocast adds casts every step. Train in float32 for now.
- **The CPU is slow in this venv.** 4.1 s for a 4096×4096 multiply is far slower than PyTorch usually is on a CPU,
  likely because AMD's Windows build uses slower CPU math libraries. Keep heavy work on the GPU; for CPU-only work,
  the WSL venv's `+cpu` build is the better reference.

### Open

- Time bfloat16 against float32 again on the real model, where the matrix multiplies are large enough to matter.
