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

## Doodles, word vectors and WordNet (2026-12-08)

### Setup

| What | Value |
|---|---|
| NLTK | 3.10.4, pinned in `requirements.txt`, installed in both venvs |
| WordNet | 3.0, `C:\drew-data\raw\corpora\wordnet.zip` (10.3 MB), read from the zip |
| `NLTK_DATA` | `C:\drew-data\raw`, set as a user environment variable on Windows |
| GloVe | `glove.6B.100d.txt` (332 MB) from `glove.6B.zip`, in `C:\drew-data\raw\` |
| Doodles | Quick, Draw! simplified `.ndjson`, one file per subject, in `C:\drew-data\raw\doodles\` |

### Quick, Draw! subjects

Ten subjects, chosen to look unlike each other. Each line of a file is one doodle.

| Subject | Doodles | Size (MB) | GloVe rank |
|---|---|---|---|
| car | 182,764 | 93 | 570 |
| flower | 144,818 | 80 | 6,505 |
| tree | 144,721 | 77 | 2,655 |
| star | 137,619 | 43 | 754 |
| house | 135,420 | 47 | 167 |
| fish | 134,150 | 49 | 2,121 |
| sun | 133,781 | 62 | 1,663 |
| bicycle | 126,527 | 70 | 8,434 |
| cat | 123,202 | 74 | 5,451 |
| clock | 120,536 | 52 | 4,975 |
| **Total** | **1,383,538** | **647** | |

GloVe rank is the subject's line number in `glove.6B.100d.txt`, which is sorted by word frequency.

### Checks

- `C:\drew-data\doodle_check.py` reads the first line of `cat.ndjson` with `json.loads`: subject `cat`, 9 strokes.
- `C:\drew-data\glove_check.py` streams `glove.6B.100d.txt` to the line for `cat` and builds a tensor from it: 100
  values, starting `0.23088 0.28283 0.6318 -0.59411`.
- WordNet has 10 synsets for `cat`, among them `cat.n.01` (the animal), `guy.n.01` and `cat.n.03`.

### Findings

- **GloVe holds 400,001 distinct words**, each followed by exactly 100 values. The file is UTF-8 and has to be opened as
  such on Windows.
- **All ten subjects fall within GloVe's 10,000 most frequent words** (the rarest, `bicycle`, at 8,434), so trimming the
  vocabulary to the top 10,000 or more keeps every subject.
- **Most of WordNet's senses for a word are off-topic.** Of the 10 synsets for `cat`, `guy.n.01` (a man) and others
  are not the animal, so synonyms need picking by sense, not by word.
- **The data is unevenly spread.** `car` has 52% more doodles than `clock`, and file size doesn't follow count:
  `star` and `cat` have similar counts at 43 and 74 MB, so cats are drawn with more points.

### Open

- How often a stroke has a single point (a tap), and so whether dots are worth keeping.
- What share of each subject has `recognized` false.
