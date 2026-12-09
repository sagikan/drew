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
  updates), and autocast adds casts every step.
- **The CPU is slow in this venv.** 4.1 s for a 4096×4096 multiply is far slower than PyTorch usually is on a CPU,
  likely because AMD's Windows build uses slower CPU math libraries. The WSL venv's `+cpu` build is the better
  reference for CPU speed.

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
  are not the animal, so a word's synonyms span unrelated senses.
- **The data is unevenly spread.** `car` has 52% more doodles than `clock`, and file size doesn't follow count:
  `star` and `cat` have similar counts at 43 and 74 MB, so cats are drawn with more points.

## Doodle exploration and the long tail (2026-12-09)

### Setup

`C:\drew-data\doodle_explore.py` reads each subject's file once and:

- draws 25 random doodles on a 5×5 sheet, each stroke in a lighter shade than the one before it and
  unrecognized doodles on a grey cell;
- prints the counts below, over every doodle;
- draws the 10 doodles with the most points and the 10 with the most strokes.

The sheets are in `C:\drew-data\runs\explore\`, and the whole run takes about 10 s. A second pass with recognized doodles
only drew a random 10 from above that subject's 99th percentile of points.

### Counts

Median / 95th / 99th percentile. Points are those of Google's simplified files.

| Subject | Unrecognized | Strokes per doodle | Points per stroke | Points per doodle | Points per doodle, recognized | Unrecognized share of the top 1% by points |
|---|---|---|---|---|---|---|
| car | 12.0% | 4 / 11 / 16 | 9 / 28 / 37 | 50 / 84 / 113 | 49 / 77 / 98 | 69% |
| flower | 4.1% | 3 / 9 / 14 | 9 / 50 / 66 | 60 / 90 / 117 | 60 / 88 / 110 | 39% |
| tree | 4.3% | 3 / 9 / 16 | 6 / 49 / 111 | 48 / 130 / 224 | 48 / 123 / 214 | 21% |
| star | 3.5% | 1 / 4 / 10 | 18 / 32 / 39 | 24 / 38 / 61 | 24 / 36 / 45 | 82% |
| house | 2.2% | 3 / 9 / 13 | 6 / 18 / 25 | 25 / 50 / 70 | 25 / 47 / 64 | 48% |
| fish | 5.8% | 3 / 8 / 13 | 6 / 27 / 31 | 30 / 55 / 78 | 30 / 50 / 65 | 76% |
| sun | 3.1% | 8 / 13 / 18 | 3 / 19 / 33 | 39 / 69 / 93 | 39 / 66 / 84 | 56% |
| bicycle | 3.2% | 7 / 15 / 19 | 4 / 17 / 22 | 53 / 85 / 108 | 53 / 84 / 103 | 28% |
| cat | 16.4% | 9 / 17 / 21 | 4 / 20 / 28 | 58 / 93 / 118 | 56 / 85 / 102 | 84% |
| clock | 1.6% | 4 / 10 / 16 | 4 / 27 / 30 | 38 / 59 / 80 | 38 / 57 / 71 | 52% |

### Findings

- **Unrecognized doodles crowd the tail.** They are 1.6–16.4% of a subject but 21–84% of its longest 1%. The top 10
  by points are mostly unrecognized, and some are pure noise (tangles, a shaded rectangle).
- **Dropping them doesn't fix tree.** Its 99th percentile falls only from 224 to 214 points, against at most 110 for
  every other subject once unrecognized doodles are gone. Tree's tail is recognized trees whose canopy is a dense
  scribble, often over 100 points in one stroke.
- **The recognized tail is mostly real drawing.** Above the 99th percentile, recognized bicycles and flowers are
  careful, detailed drawings (spokes, petals, leaves), not noise.
- **`recognized` doesn't screen content.** One of the 10 recognized flowers drawn from above the 99th percentile is
  an offensive drawing.
- **Stroke order varies by subject.** On the car sheet, some doodles have the body drawn after the wheels, so
  "outline first" is a tendency, not a rule.

### Decisions

- **Unrecognized doodles are dropped.**
- **No cutoff on the simplified files' point counts.** The recognized tail is mostly good drawings.
- **A doodle over the maximum sequence length is dropped, never truncated.** The maximum is measured in tokens and
  covers about 99% of recognized doodles across all subjects. A truncated doodle ends partway through the drawing.
