# Lab notes

Results and findings from the training work, oldest first.

> `drew-data` is a local folder outside the repo: it holds the datasets, the scripts that explore them, and every run's output, none of which is committed.

## PyTorch on the GPU (2026-12-08)

### Setup

| What | Value |
|---|---|
| Machine | Windows 11, AMD Radeon RX 9070 XT |
| Python | 3.12.10 (`drew-data\.venv`), matching `.python-version` |
| PyTorch (GPU) | `2.9.1+rocmsdk20260116`, HIP 7.2.26024, from AMD's ROCm 7.2 Windows wheels |
| PyTorch (CPU) | `2.9.1+cpu`, for CI and the tests in WSL |

Both are pinned as wheel links with their sha256 in `requirements-rocm.txt` and `requirements-cpu.txt`. The ROCm file
holds only what torch needs (`rocm[libraries]`, `rocm-sdk-core`, `rocm-sdk-libraries-custom`); AMD's page also installs
torchvision, torchaudio and `rocm-sdk-devel`, which Drew doesn't use.

### GPU check

`drew-data\gpu_check.py`: one 4096×4096 float32 matrix multiply, averaged over 5 runs after a warm-up.

| | Time | Notes |
|---|---|---|
| GPU | 8.9 ms | About 15 TFLOPS |
| CPU | 4100.7 ms | Slow for this size (see Findings) |

The results agree within 0.001.

### Tiny MLP

`drew-data\mlp_check.py`: 128 → 1024 → 10 with ReLU, Adam (lr 1e-3), 4096 random samples with random labels,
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
| WordNet | 3.0, `drew-data\raw\corpora\wordnet.zip` (10.3 MB), read from the zip |
| `NLTK_DATA` | `drew-data\raw`, set as a user environment variable on Windows |
| GloVe | `glove.6B.100d.txt` (332 MB) from `glove.6B.zip`, in `drew-data\raw\` |
| Doodles | Quick, Draw! simplified `.ndjson`, one file per subject, in `drew-data\raw\doodles\` |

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

- `drew-data\doodle_check.py` reads the first line of `cat.ndjson` with `json.loads`: subject `cat`, 9 strokes.
- `drew-data\glove_check.py` streams `glove.6B.100d.txt` to the line for `cat` and builds a tensor from it: 100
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

`drew-data\doodle_explore.py` reads each subject's file once and:

- draws 25 random doodles on a 5×5 sheet, each stroke in a lighter shade than the one before it and
  unrecognized doodles on a grey cell;
- prints the counts below, over every doodle;
- draws the 10 doodles with the most points and the 10 with the most strokes.

The sheets are in `drew-data\runs\explore\`, and the whole run takes about 10 s. A second pass with recognized doodles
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

## Fitting doodles to the grid (2026-12-10)

### Setup

`drew_training/drawings/fit.py` turns a doodle into a drawing on the 32×32 grid: it scales the doodle by one factor so
its longer side spans the grid inside a margin, centers the shorter side, rounds every point to the nearest dot, drops
repeated points, and simplifies each stroke with Ramer–Douglas–Peucker at grid scale. A doodle that breaks the API's
limits afterwards is rejected with the rule it breaks, never cut. `drew_training/drawings/check.py` applies the rules of
the API's `Drawing` (`backend/drew/drawer/base.py`), and a test fails if the two sets of limits ever differ.

`drew-data\fit_explore.py` fits every doodle of every subject, prints the counts below, and draws the same 25
doodles as the exploration sheets on the dot grid, into `drew-data\runs\fit\` (`<subject>_m1_e0.75.png`). This run
used a margin of 1 dot and an epsilon of 0.75 dots.

### Counts

Median / 95th / 99th percentile over every doodle, recognized or not. Raw counts are those of Google's simplified
files, from the exploration above.

| Subject | Rejected | Points per stroke, raw | Points per stroke, fitted | Points per doodle, raw | Points per doodle, fitted |
|---|---|---|---|---|---|
| car | 20 | 9 / 28 / 37 | 5 / 16 / 21 | 50 / 84 / 113 | 30 / 52 / 69 |
| flower | 10 | 9 / 50 / 66 | 6 / 28 / 36 | 60 / 90 / 117 | 35 / 52 / 68 |
| tree | 19 | 6 / 49 / 111 | 4 / 27 / 59 | 48 / 130 / 224 | 28 / 73 / 123 |
| star | 8 | 18 / 32 / 39 | 10 / 17 / 21 | 24 / 38 / 61 | 13 / 22 / 40 |
| house | 8 | 6 / 18 / 25 | 4 / 10 / 14 | 25 / 50 / 70 | 15 / 33 / 46 |
| fish | 4 | 6 / 27 / 31 | 4 / 15 / 17 | 30 / 55 / 78 | 18 / 33 / 48 |
| sun | 10 | 3 / 19 / 33 | 2 / 11 / 19 | 39 / 69 / 93 | 27 / 43 / 59 |
| bicycle | 9 | 4 / 17 / 22 | 3 / 10 / 12 | 53 / 85 / 108 | 33 / 54 / 67 |
| cat | 15 | 4 / 20 / 28 | 3 / 12 / 16 | 58 / 93 / 118 | 37 / 59 / 74 |
| clock | 1 | 4 / 27 / 30 | 3 / 15 / 16 | 38 / 59 / 80 | 23 / 37 / 51 |
| **Total** | **104 (0.0075%)** | | | | |

Strokes per doodle are the same before and after fitting, at every percentile and for every subject.

### Rejections

| Rule broken | Doodles | Unrecognized | What they are |
|---|---|---|---|
| A stroke has 1 to 256 points | 66 | 62 | One stroke of 303 to 1,102 raw points that still has over 256 after fitting |
| A drawing has at most 64 strokes | 38 | 38 | 66 to 226 strokes |

No doodle has an empty stroke.

### Findings

- **Fitting cuts points by 31–46% at the median** and by 34–45% at the 99th percentile, without dropping a stroke.
  Star loses the most at the median (24 to 13), sun the least (39 to 27): its rays were already two-point lines.
- **Rejections are negligible.** 104 of 1,383,538 doodles, and 100 of them are unrecognized. Four recognized doodles
  are lost across all ten subjects, each for one stroke of several hundred points.
- **Every fitted drawing passes the checker:** 0 failures in every subject.
- **Tree keeps the longest tail.** Its 99th percentile is 123 points per doodle, against at most 74 for every other
  subject. On its sheet, scribbled canopies stay tangles of crossing lines.
- **Circles become polygons.** Wheels and clock faces come out with about 6 to 8 sides; clock's points per stroke
  levels off at 15–16 from the 95th percentile up. On the bicycle sheet, small wheels with spokes crowd into a few
  dots, while frames and handlebars stay clear.
- **Every subject stays recognizable** on the 32×32 grid: all ten sheets, set against the exploration sheets of the
  same doodles.

### Decisions

- **The margin stays at 1 dot and epsilon at 0.75 dots.**
- **A doodle that breaks the API's limits after fitting is dropped**, with the rule it breaks recorded.

## Drawing tokens (2026-12-11)

### Setup

`drew_training/drawings/codec.py` turns a fitted drawing into a list of tokens and back. The vocabulary has 1,028 tokens
(`VOCAB_SIZE`, in `codec.py`):

| Token | Id |
|---|---|
| `PAD` | 0 |
| `START` | 1 |
| `LIFT` | 2 |
| `END` | 3 |
| Grid point (x, y) | 4 + 32·y + x, from 4 to 1,027 |

`encode` writes `START`, each stroke's points with `LIFT` between strokes, then `END`. `decode` reads the tokens back
and rejects, with the rule broken, any sequence that is not `START`, one or more strokes of at least one point, then
`END`: `PAD`, `START` or `END` inside, an empty stroke, the same point twice in a row within a stroke, an id outside the
vocabulary, more than 64 strokes or more than 256 points in a stroke. `tests/drawings/test_codec.py` covers each rule.

The grid size, the API's limits and the grid point and stroke types now live in `drew_training/drawings/drawing.py`,
shared by `check.py`, `fit.py` and `codec.py`.

`drew-data\codec_check.py` fits every doodle of every subject, encodes and decodes each fitted drawing, and counts
those that come back different or that `decode` rejects.

### Round trip

| Subject | Fitted drawings | Failures |
|---|---|---|
| car | 182,744 | 0 |
| flower | 144,808 | 0 |
| tree | 144,702 | 0 |
| star | 137,611 | 0 |
| house | 135,412 | 0 |
| fish | 134,146 | 0 |
| sun | 133,771 | 0 |
| bicycle | 126,518 | 0 |
| cat | 123,187 | 0 |
| clock | 120,535 | 0 |
| **Total** | **1,383,434** | **0** |

### Findings

- **Encoding loses nothing.** Every fitted drawing in all ten subjects decodes back to the same strokes.
- **Fitting never breaks the token grammar.** `decode` rejected none of the 1,383,434 fitted drawings, so none has an
  empty stroke or the same point twice in a row.

### Decisions

- **Strokes are written as absolute grid points**, one token per dot, with `LIFT` only between strokes.
- **`PAD` is not part of a drawing.** It only fills out batches, and `decode` rejects it.

## Sequence lengths (2026-12-11)

### Setup

`drew-data\tokens_explore.py` fits every recognized doodle of every subject, encodes it, and measures its length in
tokens, `START` and `END` included. Unrecognized doodles and those `fit` rejects are left out. It prints two cutoffs,
each rounded up to a multiple of 16, and the drawings longer than each: the 99th percentile of all subjects pooled,
and the largest of the subjects' own 99th percentiles.

### Counts

Tokens per drawing are median / 95th / 99th percentile.

| Subject | Drawings | Tokens per drawing | Longest | Over 80 tokens | Over 128 tokens |
|---|---|---|---|---|---|
| car | 160,789 | 35 / 56 / 71 | 190 | 647 (0.40%) | 9 (0.01%) |
| flower | 138,836 | 39 / 57 / 73 | 194 | 677 (0.49%) | 27 (0.02%) |
| tree | 138,510 | 32 / 76 / 124 | 287 | 5,969 (4.31%) | 1,208 (0.87%) |
| star | 132,814 | 16 / 24 / 33 | 183 | 16 (0.01%) | 2 (0.00%) |
| house | 132,383 | 19 / 39 / 55 | 177 | 100 (0.08%) | 3 (0.00%) |
| fish | 126,420 | 21 / 37 / 49 | 173 | 37 (0.03%) | 1 (0.00%) |
| sun | 129,631 | 35 / 52 / 65 | 182 | 306 (0.24%) | 14 (0.01%) |
| bicycle | 122,540 | 41 / 68 / 82 | 160 | 1,555 (1.27%) | 23 (0.02%) |
| cat | 103,031 | 46 / 70 / 83 | 151 | 1,344 (1.30%) | 7 (0.01%) |
| clock | 118,643 | 28 / 45 / 59 | 169 | 227 (0.19%) | 5 (0.00%) |
| **All** | **1,303,597** | **32 / 58 / 78** | **287** | **10,878 (0.83%)** | **1,299 (0.10%)** |

80 tokens is the pooled 99th percentile (78) rounded up; 128 is the largest subject's, tree's (124).

### Findings

- **Sequences are short.** Half of all drawings take 32 tokens or fewer, and 99% take 78 or fewer.
- **Tree has the longest tail.** Its 99th percentile is 124 tokens, against at most 83 (cat) for every other
  subject, and its longest drawing takes 287.
- **A pooled cutoff falls on the detailed subjects.** At 80 tokens, 0.83% of all drawings are over, but 4.31% of
  tree, 1.30% of cat and 1.27% of bicycle.
- **At 128 tokens, 0.10% of all drawings are over:** 0.87% of tree, and at most 0.02% of any other subject.

### Decisions

- **The maximum sequence length is 128 tokens**, `START` and `END` included. A longer drawing is dropped, never
  truncated.
- **The maximum covers at least 99% of every subject**, not 99% of all subjects pooled, so the detailed drawings of
  tree, cat and bicycle stay in the data. This replaces the pooled 99% set when exploring the doodles.

## Token dataset (2026-12-11)

### Setup

`drew_training/drawings/dataset.py` keeps a doodle when it is recognized, `fit` accepts it and its tokens number at most
`MAX_TOKENS` (128, in `codec.py`), and writes the kept sequences into one folder:

| File | Holds |
|---|---|
| `tokens.bin` | Every kept sequence back to back, as little-endian 16-bit integers, one subject after another |
| `index.npy` | One row per drawing: where its tokens start, how many, its subject and its Quick, Draw! `key_id` |
| `meta.json` | The subject names, the totals, the grid and vocabulary sizes, the maximum, `fit`'s settings, and per subject how many doodles were kept and why the rest were left out |

`meta.json` is written last, so a run that fails partway leaves no dataset that loads. `load_dataset` maps
`tokens.bin` read-only without reading it into memory, and refuses a dataset written for another grid, vocabulary or
maximum, or whose files disagree with its meta. Only the subject is stored, never a caption. NumPy 2.5.5 is pinned in
`requirements.txt`.

`drew-data\tokens_prepare.py` writes the dataset of all ten subjects into `drew-data\processed\tokens\`, then loads it
back.

### Counts

| Subject | Kept | Unrecognized | Over 128 tokens | Rejected by `fit` |
|---|---|---|---|---|
| car | 160,780 | 21,975 | 9 | 0 |
| flower | 138,809 | 5,982 | 27 | 0 |
| tree | 137,302 | 6,207 | 1,208 | 4 |
| star | 132,812 | 4,805 | 2 | 0 |
| house | 132,380 | 3,037 | 3 | 0 |
| fish | 126,419 | 7,730 | 1 | 0 |
| sun | 129,617 | 4,150 | 14 | 0 |
| bicycle | 122,517 | 3,987 | 23 | 0 |
| cat | 103,024 | 20,171 | 7 | 0 |
| clock | 118,638 | 1,893 | 5 | 0 |
| **All** | **1,302,298** | **79,937** | **1,299** | **4** |

| File | Size |
|---|---|
| `tokens.bin` | 85.6 MB (42,776,278 tokens) |
| `index.npy` | 24.7 MB (19 bytes a drawing) |
| `meta.json` | 1.8 KB |

### Findings

- **The dataset keeps 94.1% of the doodles.** Almost all of the rest are unrecognized (5.8%); the 128-token maximum
  drops 0.09% and `fit` 4 doodles. Every count agrees with the earlier runs: the kept and over-128 drawings add up to
  each subject's recognized fitted drawings from the sequence-length run.
- **All four recognized doodles `fit` rejects are trees**, each for a stroke of more than 256 points.
- **The whole dataset takes 110 MB**, against 647 MB of raw files, at 32.8 tokens a drawing on average.

## Train, validation and test split (2026-12-11)

### Setup

`assign_parts` in `drew_training/drawings/dataset.py` puts each drawing in a part by a hash of its Quick, Draw! `key_id`
alone: the first 8 bytes of its BLAKE2b hash, as a fraction of 2⁶⁴, below 0.95 for train, below 0.975 for
validation, and test above. `write_split` saves the parts as `split.npy` (one byte a drawing, in the index's order)
next to the dataset; `load_split` returns each part's drawing numbers and refuses a split that doesn't cover the
dataset. Writing a dataset removes the split of the one it replaces. A test pins the parts of key_ids 1 to 100,000,
so a change to the hash fails it.

`drew-data\tokens_split.py` saves the split of `drew-data\processed\tokens\`, prints each part's share, overall and
per subject, and counts the `key_id`s that appear more than once.

### Counts

| Subject | Train | Validation | Test |
|---|---|---|---|
| car | 95.035% | 2.451% | 2.514% |
| flower | 94.951% | 2.521% | 2.528% |
| tree | 94.939% | 2.533% | 2.528% |
| star | 95.043% | 2.428% | 2.528% |
| house | 94.972% | 2.506% | 2.522% |
| fish | 95.021% | 2.504% | 2.474% |
| sun | 95.005% | 2.514% | 2.482% |
| bicycle | 94.983% | 2.553% | 2.464% |
| cat | 94.938% | 2.477% | 2.585% |
| clock | 94.994% | 2.444% | 2.562% |
| **All** | **1,237,049 (94.990%)** | **32,465 (2.493%)** | **32,784 (2.517%)** |

`split.npy` takes 1.3 MB.

### Findings

- **Every subject is split within 0.09 points of 95 / 2.5 / 2.5** (the farthest: cat's test share, 2.585%), without
  splitting per subject.
- **No `key_id` repeats** across the 1,302,298 drawings, so each drawing is in exactly one part.

### Decisions

- **A drawing's part depends on its `key_id` alone.** Rewriting the dataset with other settings keeps every drawing
  that stays in it in the same part, so no validation or test drawing ever reaches training.

## Subject names and captions (2026-12-12)

### Setup

`drew_training/text/caption.py` turns a subject into a caption: `sample_caption` picks one of the subject's names and
one of seven templates at random, from a seeded generator, and `templatize` fills the template in. `add_article` puts
"a" or "an" before a name by its first letter, unless `ARTICLE_EXCEPTIONS` (empty today) says otherwise.

The names are in two files with the same layout, subject → names, both next to the code:

| File | Holds |
|---|---|
| `names.toml` | The names used in training, each subject's own label first |
| `holdouts.toml` | Names kept out of training, to test whether the model draws a word it never trained on |

The templates are `{name}`, `{a_name}`, `the {name}`, `draw {a_name}`, `drawing of {a_name}`, `sketch {a_name}` and
`{name} please`, where `{a_name}` is the name with its article.

Candidates came from each subject's noun synsets in WordNet, the broader terms up to three levels above the right one,
the narrower terms below it, and the 25 words nearest to the subject in GloVe. Each was then compared with its subject
by the cosine similarity of their `glove.6B.100d.txt` vectors.

### Names

Similarity is to the subject's own label.

| Subject | Other training names (similarity) | Held out (similarity) |
|---|---|---|
| bicycle | bike (0.90) | |
| car | auto (0.67) | automobile (0.68), sedan (0.56) |
| cat | kitty (0.45) | feline (0.49), kitten (0.56) |
| clock | | |
| fish | | salmon (0.76), trout (0.69) |
| flower | bloom (0.54) | blossom (0.54), orchid (0.57) |
| house | residence (0.62) | dwelling (0.44), cottage (0.51) |
| star | | |
| sun | | sunshine (0.55) |
| tree | | oak (0.64), maple (0.49) |

The 15 training names and seven templates make 105 captions.

### Names left out of training

| Name | Subject | Why |
|---|---|---|
| vehicle | car | Fits a bicycle too |
| motorcar | car | Very rare in GloVe (rank 121,211), similarity 0.15 |
| cycle | bicycle | Closer to clock (0.48) than to bicycle (0.38): its neighbors are "phase" and "process" |
| wheel | bicycle | Only a part of one, and closer to car (0.67) than to bicycle (0.62) |
| watch | clock | Mostly the verb: its neighbors are "watching" and "see" |
| timepiece | clock | Fits a wristwatch too, and is rare in GloVe (rank 85,536) |
| home | house | Too general: its neighbors are "away", "went" and "back" |
| building | house | Fits any building |
| asterisk | star | A printing character |
| sunshine, sunlight | sun | The light, not the sun itself (`sunshine` is held out) |

### Checks

- All 105 captions are grammatical.
- Every name, held out or not, and every template word is among GloVe's 40,000 most frequent words. The rarest is
  `feline`, at 39,609.
- `tests/text/test_caption.py` fails if two subjects share a name, if a name isn't plain lowercase words, or if a
  held-out word appears in any caption the training names and templates can make.

### Findings

- **WordNet adds few training names for these subjects.** The right synset gives a usable one only for bicycle, car and
  flower; in clock, fish, house and tree, it holds only the word itself. `kitty` and `residence` came from the
  narrower terms.
- **Most narrower terms are true of only some doodles.** A sedan is a car, but not every doodle of a car is a sedan, so
  such words are held out rather than trained on.
- **Broader terms are rarely specific enough.** Only `feline` and `dwelling` mostly name their own subject; the others
  are shared with other subjects (`vehicle`, `building`, `plant`) or technical (`aquatic vertebrate`, `angiosperm`).
- **A correct synonym can have an unrelated GloVe vector.** `cycle` is WordNet's synonym for a bicycle, but its vector
  follows the word's more common meaning.
- **The first letter decides the article for all but one of Quick, Draw!'s 345 labels**, `hourglass`. Another 28 don't
  take "a" or "an" at all: 15 are plural (`scissors`), 10 can't be counted (`grass`) and 3 are landmarks
  (`The Eiffel Tower`).

### Decisions

- **A name has to be true of every doodle of its subject** and mostly name that subject alone. A caption never adds a
  description or a plural.
- **Thirteen words are held out, across seven subjects.** `automobile`, `blossom`, `feline` and `dwelling` name the
  subject itself. The rest are narrower, such as `salmon`, or related, such as `sunshine`: a drawing of the subject
  still answers them. Bicycle, clock and star have none.
- **`bike` stays in training**, as it is too close to `bicycle` to be a real test.
- **A subject with no suitable synonym keeps its label alone.**
- **Captions are sampled, not stored.** The dataset holds only each drawing's subject.

## Prompt vocabulary (2026-12-12)

### Setup

`drew_training/text/vocab.py` turns a prompt into word ids. `tokenize` lowercases it, turns every character that isn't
a letter or a digit into a space, splits on spaces and keeps the first 24 words (`MAX_WORDS`). `Vocab.encode` then looks
up each word's id and skips the words outside the vocabulary.

`write_vocab` trims GloVe to its 40,000 most common words that `tokenize` can produce, plus any required word further
down, and refuses to write when GloVe lacks a required word. `load_vocab` refuses words and vectors whose counts don't
match. `drew-data\vocab_prepare.py` writes the vocabulary into `drew-data\processed\vocab\`, requiring every word the
templates make of the training and held-out names, then loads it back.

| File | Holds | Size |
|---|---|---|
| `vocab.txt` | One word per line; the word on line n has id n | 0.3 MB |
| `vectors.npy` | 40,001 rows of 100 16-bit floats; row 0 is zeros, for padding (`PAD_ID`) | 8.0 MB |

### Checks

- The vocabulary holds 40,000 words, among them all 36 words the captions use.
- `tokenize` was compared with its JavaScript equivalent, `/[^\p{L}\p{N}]/gu`, on every Unicode character. They differ
  on 9,661 characters, all of them added to Unicode after the version Python 3.12 knows (15.0).

### Findings

- **5% of GloVe's most common entries can't come from a prompt.** 2,091 of its first 42,091 are skipped, such as `,`,
  `'s` and `full-scale`, so the 40,000th word kept is at rank 42,091 (`urals`).
- **The caption words add nothing to the 40,000.** They are all common enough to be kept without being required.

### Decisions

- **Accented letters are kept**, so `café` stays one word. The vocabulary has 111 words with characters outside ASCII.
- **Vectors are stored as 16-bit floats** and converted to 32-bit in the encoder.
- **Held-out names are in the vocabulary.** They are kept out of training captions, but the model has to be able to read
  them.

## Text encoder (2026-12-12)

### Setup

`Encoder` in `drew_training/model/encoder.py` is a Deep Averaging Network (Iyyer et al., 2015). It averages the GloVe
vectors of a prompt's words, leaving out the padding, and passes the average through an MLP (linear, GELU, linear)
whose output is reshaped into a prefix of 4 vectors (`PREFIX_LENGTH`) of the given width. A prompt with no known words
uses a trainable vector in place of the average.

The word vectors are frozen. `tests/model/test_encoder.py` takes one training step and checks that everything changes
but them.

### Similarity of averages

`drew-data\encoder_check.py` prints the cosine similarity between the prompts' averages, before the MLP:

| | cat | kitten | a cat | house |
|---|---|---|---|---|
| cat | 1.00 | 0.56 | 0.80 | 0.38 |
| kitten | 0.56 | 1.00 | 0.34 | 0.11 |
| a cat | 0.80 | 0.34 | 1.00 | 0.60 |
| house | 0.38 | 0.11 | 0.60 | 1.00 |

A one-off comparison weighted each word by the logarithm of its rank, so that rarer words count for more. Similarity to
cat / kitten / house:

| Prompt | Plain average | Weighted by rank |
|---|---|---|
| a cat | 0.80 / 0.34 / 0.60 | 0.97 / 0.50 / 0.48 |
| draw a cat | 0.67 / 0.21 / 0.59 | 0.77 / 0.29 / 0.52 |
| drawing of a cat | 0.60 / 0.16 / 0.65 | 0.78 / 0.31 / 0.57 |

### Findings

- **A bare name lands near its synonym.** `cat` is closer to `kitten` (0.56) than to `house` (0.38).
- **Template words pull the average away from the subject.** `a cat` is closer to `house` (0.60) than to `kitten`
  (0.34), as "a" is half of its average, and `drawing of a cat` is closer to `house` (0.65) than to `cat` (0.60).
- **Weighting by rank helps, but doesn't remove the effect.** Every prompt moves closer to `cat` and away from `house`,
  yet `kitten` overtakes `house` only for `a cat`, and narrowly (0.50 against 0.48).

### Decisions

- **Every word counts equally in the average.** The similarities are from before any training, and the template words
  come with every subject, so the MLP can learn to discount them.

## Drawing transformer (2026-12-13)

### Setup

`Transformer` in `drew_training/model/transformer.py` is a decoder-only transformer. Its input is one sequence: the
prompt's prefix of 4 vectors, then the drawing tokens from `START` on, each embedded and given a learned position
vector. It returns logits over the 1,028 tokens at the drawing positions only, where the logits at a token predict the
token after it.

Shapes are per drawing, for `SMALL`; T is the number of drawing tokens read.

```mermaid
flowchart TB
    prompt["Prompt word ids"] --> encoder["Encoder"]
    encoder --> prefix["Prefix<br/>4 × 256"]
    tokens["Drawing tokens<br/>START, points, LIFT, …<br/>T tokens"] --> embed["Token embedding<br/>1,028 × 256"]
    prefix --> concat["Concatenate<br/>(4 + T) × 256"]
    embed --> concat
    concat --> addpos(("+"))
    pos["Position vectors<br/>132 × 256"] --> addpos
    addpos --> drop["Dropout"]
    drop --> x0
    subgraph blocks["Block × 6"]
        direction TB
        x0(("x")) --> ln1["LayerNorm"]
        ln1 --> attn["Causal self-attention<br/>8 heads of 32"]
        attn --> res1(("+"))
        x0 --> res1
        res1 --> ln2["LayerNorm"]
        ln2 --> mlp["MLP<br/>256 → 1,024 → 256, GELU"]
        mlp --> res2(("+"))
        res1 --> res2
    end
    res2 --> norm["LayerNorm"]
    norm --> slice["Drawing positions only<br/>T × 256"]
    slice --> head["Head<br/>256 → 1,028"]
    head --> logits["Logits<br/>T × 1,028"]
    embed -. "same weight" .- head
```

| Part | Choice |
|---|---|
| Blocks | Pre-LN: LayerNorm, causal multi-head self-attention, residual; LayerNorm, MLP (d → 4d → d, GELU), residual |
| Attention | Written out (not `scaled_dot_product_attention`), masked by a lower-triangular matrix over the whole sequence |
| Positions | 132: the prefix's 4, plus `MAX_TOKENS` (128) |
| Output | A final LayerNorm, then a linear layer whose weight is the token embedding's (tied) |
| Biases | None, in the linear layers and in the LayerNorms |
| Dropout | On the embeddings, the attention weights and each residual branch; 0 by default |
| Initialization | Every linear and embedding weight from a normal distribution with standard deviation 0.02; LayerNorm scales at 1 |

Two sizes are defined:

| Size | Layers | Width | Heads | Formula 12·L·d² + 1028·d + P·d | Parameters |
|---|---|---|---|---|---|
| `SMALL` | 6 | 256 | 8 | 5,015,552 | 5,018,880 |
| `MEDIUM` | 8 | 384 | 8 | 14,601,216 | 14,607,744 |

### Checks

`tests/model/test_transformer.py` checks each part's output shape, the mask by hand on 5 positions, and causality two
ways: in attention, no position gets gradient from a later one; in the whole model, changing a token leaves the logits
before it unchanged. It also checks that the prefix reaches every drawing position, that every parameter gets a
gradient, that the head and the token embedding are one tensor, the parameter count against the formula, and the loss
at initialization.

Each of these was confirmed to fail with a fault put back in a copy of the code: no position vectors, no mask or a
negated one, no tie, no slice before the head, PyTorch's default initialization, and the missing checks on the width,
the prefix length and the sequence length.

`drew-data\transformer_check.py` runs the untrained `SMALL` model and an untrained encoder on 64 drawings from the
training part, each with a caption sampled from its subject's names, on the GPU:

| Measure | Value |
|---|---|
| Longest sequence in the batch | 82 tokens |
| Tokens predicted (padding left out) | 1,961 |
| Loss at initialization | 6.984 |
| Loss of a uniform guess, ln 1028 | 6.935 |

### Findings

- **The parameter count is 0.07% above the formula.** The 3,328 extra are the LayerNorm scales: 2 × 256 in each of the
  6 blocks, plus 256 in the final LayerNorm. The formula counts no biases or norms.
- **The untrained model guesses almost uniformly.** Its loss is 0.049 above ln 1028. That matches logits with a
  standard deviation of about 0.02 × √256 ≈ 0.32, whose expected excess over a uniform guess is about 0.32² / 2 ≈ 0.05.
- **The tie saves 263,168 parameters**, 5% of `SMALL`.

### Decisions

- **No biases anywhere.** The linear layers and LayerNorms have only weights.
- **No padding mask.** Sequences are padded on the right, so the causal mask already keeps every real position from
  reading the padding; padded targets are left out of the loss.
- **`START` is an input token.** Its output predicts the first point; the prefix positions predict nothing and are
  dropped before the head.

## Batches and the one-batch check (2026-12-14)

### Setup

`make_batch` in `drew-data\transformer_check.py` builds a batch from a list of drawing ids. For each drawing it samples
a new caption from the subject's names, encodes it to word ids, and reads the drawing's tokens from the dataset. Prompts
are padded with `PAD_ID` and drawings with `PAD`, each to the longest in the batch. At the rate `drop_caption`, a
drawing gets an empty prompt in place of its caption; at a rate of 0 no random number is drawn, so captions match those
of runs made before the option existed.

The loss feeds the model `tokens[:, :-1]` and scores it against `tokens[:, 1:]`, with cross-entropy that ignores `PAD`.

`drew-data\overfit_check.py` trains on one fixed batch of 32 training drawings, over and over: no caption dropout, no
dropout, AdamW at a learning rate of 3e-4 with no weight decay, for 300 steps.

### Checks

`make_batch` on 64 training drawings, over 50 seeds:

| Rate | Share of empty prompts | Prompt ids |
|---|---|---|
| 0 | 0.000 | 64 × 4 |
| 1 | 1.000 | 64 × 0 |
| 0.1 | 0.111 | 64 × 4 |

The same seed gives the same batch. A batch whose prompts are all empty has no word positions at all, and the encoder
gives every row its learned empty-prompt vector.

The one-batch check:

| Step | 1 | 25 | 50 | 75 | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|---|---|
| Loss | 6.973 | 4.557 | 2.284 | 0.773 | 0.270 | 0.094 | 0.056 | 0.030 |

### Findings

- **The model memorizes one batch in about 100 steps.** The loss falls below 0.3 by step 100 and to 0.03 by step 300,
  with no plateau above zero.
- **Padding adds nothing to a prompt's average.** Row 0 of the word vectors, `PAD_ID`, is all zeros and frozen, so the
  sum over a padded prompt equals the sum over its words; the average divides by the count of real words.
- **The encoder has to run inside the training loop.** Run once before it, its output carries a graph that the second
  backward pass can't reuse, and its weights would never learn.

### Decisions

- **The loss masks padding with `ignore_index`**, not a separate mask tensor. `END` is a target, so the model learns
  where to stop.
- **The optimizer trains the encoder and the transformer together**: every parameter of both that requires a gradient,
  which leaves out the frozen word vectors.

## First training run (2026-12-14)

### Setup

`drew-data\train_10.py` trains the encoder and the `SMALL` transformer together on the GPU, on the 10 subjects:

| Setting | Value |
|---|---|
| Training drawings | 3,000 per subject, 30,000 in all, sampled with seed 0 from the training part |
| Batches | 128 drawings, reshuffled each epoch: about 234 steps an epoch, so 10,000 steps make about 43 epochs |
| Optimizer | AdamW, betas (0.9, 0.95); weight decay 0.1 on the 2-D parameters (5,303,296 values), none on the rest (4,708) |
| Learning rate | Linear from 0 to 3e-4 over 1,000 steps, then cosine down to 3e-5 at step 10,000 |
| Gradient clipping | Norm 1.0 |
| Dropout | 0.1 in the transformer |
| Caption dropout | 0.1: an empty prompt in place of the caption |
| Validation | 20 fixed batches of 128 from the validation part, captions seeded and never dropped, every 500 steps |
| Sheets | 20 prompts, 2 per subject, one drawing each, sampled at temperature 1 with a fixed seed, every 500 steps |
| Checkpoint | Models, optimizer, schedule, step and settings, kept at the lowest validation loss |

This run left five training names out of its captions: `bike`, `auto`, `kitty`, `bloom` and `residence`. Its captions
used the 10 labels alone, and the sheets used those five names as each subject's second prompt, in place of the words
in `holdouts.toml`.

The 10,000 steps took 19 minutes.

### Losses

The training loss is the average of the 25 steps before each step shown, with dropout and caption dropout on; the
validation loss has both off.

| Step | Training loss | Validation loss | Gradient norm | Learning rate |
|---|---|---|---|---|
| 500 | 5.134 | 5.061 | 0.77 | 1.50e-4 |
| 1,000 | 4.508 | 4.455 | 1.06 | 3.00e-4 |
| 2,000 | 4.152 | 4.117 | 1.01 | 2.92e-4 |
| 3,000 | 3.991 | 3.993 | 0.99 | 2.68e-4 |
| 4,000 | 3.866 | 3.938 | 1.09 | 2.33e-4 |
| 5,000 | 3.768 | 3.909 | 1.13 | 1.88e-4 |
| 6,000 | 3.686 | 3.896 | 1.26 | 1.42e-4 |
| **6,500** | 3.641 | **3.891** | 1.29 | 1.19e-4 |
| 7,000 | 3.624 | 3.894 | 1.33 | 9.75e-5 |
| 8,000 | 3.526 | 3.906 | 1.50 | 6.16e-5 |
| 9,000 | 3.496 | 3.915 | 1.58 | 3.81e-5 |
| 10,000 | 3.483 | 3.924 | 1.62 | 3.00e-5 |

### Sheets

At the lowest validation loss, step 6,500:

| Result | Prompts |
|---|---|
| The subject, recognizably | `bicycle` (two wheels), `drawing of a bike`, `car`, `cat` (ears, whiskers), `drawing of a kitty`, `fish`, `drawing of a fish`, `flower`, `house`, `drawing of a residence`, `drawing of a sun` (rays), `tree` |
| Weak | `clock` (no dial), `star` and `drawing of a star` (crossing lines, no points), `sun` (a partial ring) |
| Rejected | `drawing of an auto`, `drawing of a clock`, `drawing of a bloom`, `drawing of a tree` |

Five of 20 were rejected at step 1,000, four at step 6,500 and five at step 10,000, every one for repeating a point.

### Findings

- **The two losses fell together until step 3,000**, where both were 3.99. After that the validation loss flattened,
  reached its lowest, 3.891, at step 6,500, and rose to 3.924 by step 10,000, while the training loss kept falling to
  3.48. With dropout on during training, the real gap is wider than the table shows.
- **A loss of 3.89 is a perplexity of about 49** (e^3.89): at each step the model spreads its guess over about 49 of the
  1,028 tokens.
- **The gradient norm rose from 0.77 to 1.62**, so clipping was active from about step 1,000 on. The loss had no spikes
  and no `nan`.
- **Every rejected sample repeated a point.** No training drawing does: fitting removes repeats. Sampling at
  temperature 1 still picks such low-probability tokens.
- **Clocks and stars are the weakest subjects.** The other eight drew recognizably from at least one prompt.
- **Names the run never trained on behaved unevenly.** `bike`, `kitty` and `residence` drew their subjects. `auto` drew
  a bicycle at step 10,000 and was rejected at step 6,500; `bloom` was rejected at both. Each is one sample.
- **Several cells are identical from step 6,500 to step 10,000** (`house`, `tree`, a fish, `flower`). The sheets
  sample with a fixed seed, and the late updates, at a low learning rate, rarely change which token a draw picks.

### Decisions

- **Training captions use every name in `names.toml`**, and held-out words come from `holdouts.toml` alone.
- **The sheets pair each subject's label, as "drawing of a …", with its first held-out word**: `automobile`, `feline`,
  `salmon`, `blossom`, `dwelling`, `sunshine` and `oak`. Bicycle, clock and star have none, and use `bike`, `clock` and
  `star`.
- **The kept checkpoint is the one at the lowest validation loss**, step 6,500.
- **Each run writes to its own folder**, named by its start time and its drawings per subject, and never reuses one.

## Training on every drawing (2026-12-14)

### Setup

The same script, model and settings as the first run, with three differences:

| Setting | Value |
|---|---|
| Training drawings | All 1,237,049 of the training part: 9,664 steps an epoch, so 30,000 steps make about 3.1 epochs |
| Steps | 30,000, with the cosine decay reaching 3e-5 at step 30,000 |
| Names | Every name in `names.toml` in the captions; the sheets pair each label with its first held-out word |

The validation batches are the same 20 as in the first run, so the two runs' validation losses compare directly. The
run trained in float32 and took 58 minutes.

### Losses

| Step | Training loss | Validation loss | Gradient norm | Learning rate |
|---|---|---|---|---|
| 500 | 5.139 | 5.061 | 0.78 | 1.50e-4 |
| 1,000 | 4.532 | 4.452 | 1.11 | 3.00e-4 |
| 3,000 | 4.072 | 3.965 | 0.90 | 2.97e-4 |
| 5,000 | 3.927 | 3.825 | 0.86 | 2.88e-4 |
| 10,000 | 3.754 | 3.683 | 0.86 | 2.41e-4 |
| 15,000 | 3.676 | 3.611 | 0.87 | 1.72e-4 |
| 20,000 | 3.624 | 3.564 | 0.91 | 1.02e-4 |
| 25,000 | 3.609 | 3.535 | 0.98 | 4.93e-5 |
| **30,000** | 3.589 | **3.520** | 1.00 | 3.00e-5 |

### Sheets

By step 30,000 every subject but star drew recognizably from at least one of its two prompts: bicycles with
frames, cars with wheels, cats with whiskers, clocks with hands and tick marks, suns with rays, trees with a crown on a
trunk. Five of 20 were rejected at step 10,000 and three at step 30,000, every one for repeating a point.

### Findings

- **The validation loss fell through the whole run**, to 3.520 at the last step, 0.371 below the first run's lowest.
  That is a perplexity of about 34 (e^3.52), against about 49. It was still falling at the end, by 0.007 over the last
  2,500 steps, with the learning rate at its floor.
- **No overfitting.** The validation loss stayed below the training loss at every step; the training loss is
  measured with dropout and caption dropout on.
- **The gradient norm stayed between 0.78 and 1.11**, against a rise to 1.62 in the first run, where the model was
  memorizing a small set.
- **Six of the seven held-out words drew their subject at step 30,000**: `automobile`, `feline`, `salmon`, `blossom`,
  `sunshine` and `oak`. `dwelling` was rejected at both steps shown. Each is one sample.
- **Clocks improved the most**: hands and tick marks, against shapes without a dial in the first run.
- **Stars remain the weakest subject**, crossing lines at both steps and from both prompts.

### Decisions

- **The kept checkpoint is the last one**, step 30,000, also the lowest validation loss.

## Training speed (2026-12-14)

### Setup

`drew-data\speed_check.py` runs the same 120 training batches of 128 drawings twice, from the same seeded weights: once
in float32, once with the forward pass and the loss under `torch.autocast` in bfloat16. It times 100 steps after 20
untimed ones, splitting each into building the batch (CPU) and training on it (GPU, synchronized before the timer
stops). It then profiles 50 calls of `make_batch`. The GPU is an AMD Radeon RX 9070 XT, which PyTorch reports as
supporting bfloat16.

### Counts

| Measure | float32 | bfloat16 |
|---|---|---|
| Building the batch | 2.1 ms | 1.9 ms |
| Training on it | 114.4 ms | 24.4 ms |
| Whole step | 116.5 ms | 26.2 ms |
| Tokens a second | 35,218 | 156,397 |
| Padding in the batches | 64% | 64% |
| Loss at the first and last step | 6.983, 5.573 | 6.981, 5.580 |

`make_batch` takes 2.6 ms a batch under the profiler. No function dominates: `pad_sequence` takes 17% of it, and the
rest is spread over creating tensors, reading the memmap and tokenizing captions.

### Findings

- **The GPU sets the pace, not the data.** Building a batch is 2% of a float32 step.
- **bfloat16 makes a step 4.4 times faster** with the same losses: 0.002 apart at the first step, 0.007 after 120.
- **The float32 step matches the runs.** 116.5 ms against the 0.116 s a step of the run on every drawing.
- **Two thirds of each batch is padding.** Drawings average about 31 tokens, and each batch is padded to its longest,
  so 64% of the positions the GPU computes are left out of the loss.

### Decisions

- **Training steps run under bfloat16 autocast.** Validation and sheets stay in float32, so validation losses compare
  with the float32 runs. The checkpoint's settings record the precision.
- **Batches are built in the training loop**, with no worker processes.

## Names for every subject (2026-12-14)

### Setup

`names.toml` and `holdouts.toml` now cover all 345 Quick, Draw! subjects, with the same rules and the same candidate
search as the first 10: each subject's noun synsets in WordNet, their synonyms, the narrower terms two levels down and
the broader terms three levels up, and the nearest words in GloVe, each compared with the subject's label by the cosine
similarity of their `glove.6B.100d.txt` vectors. Every kept name was then compared with all 345 labels, to see which
label it lands closest to. The 10 earlier subjects keep their names and held-out words unchanged.

### Counts

| Measure | Count |
|---|---|
| Training names | 429, on 345 subjects |
| Subjects with a name beyond their label | 78, with 84 extra names |
| Held-out words | 95, on 81 subjects |
| Label words past GloVe's 40,000 most common | 32, the rarest `squiggle` (rank 162,756) |

### Labels

The first name is the label as a caption writes it: lowercase, a leading "The" dropped (`eiffel tower`), and hyphens as
spaces (`t shirt`, `teddy bear`). Six labels are joined words that GloVe lacks or knows only rarely, so their first
name splits them:

| Label | First name | The joined word in GloVe |
|---|---|---|
| bottlecap | bottle cap | Missing |
| bowtie | bow tie | Rank 149,780 |
| firetruck | fire truck | Rank 127,579 |
| rollerskates | roller skates | Rank 395,362 |
| streetlight | street light | Rank 124,131 |
| waterslide | water slide | Rank 188,066 |

`see saw` is the opposite case: its two words are the verbs "see" and "saw", and `saw` is another subject's label, so
its name is the joined `seesaw` (rank 49,174).

### Names

The names are in `names.toml` and `holdouts.toml`, and aren't repeated here. Typical extra training names are
spelling variants (`ax`, `doughnut`, `mustache`), the short form (`plane`, `tv`, `rhino`, `puck`) and plain
synonyms (`sofa`, `prison`, `trousers`, `twister`). Held-out words are the subject itself under a rarer word
(`knapsack`, `penitentiary`, `typhoon`), or a narrower or related kind that a drawing of the subject still answers
(`puppy`, `kayak`, `alligator`, `cheeseburger`).

### Names left out

| Name | Subject | Why |
|---|---|---|
| alarm | alarm clock | Names a fire alarm or the sound as much as the clock |
| balloon | hot air balloon | Mostly a party balloon |
| phone | telephone | Names a cell phone as much as a desk telephone |
| gun | rifle | Mostly names a pistol |
| bat | baseball bat | Another subject's label |
| plant | house plant | Mostly a factory or plants in general |
| palm | palm tree | Also the palm of a hand |
| glass | wine glass | Mostly the material |
| football | soccer ball | Names an American football too; held out instead |
| chest of drawers | dresser | "chest" is mostly the body part (similarity 0.34, nearest label `hand`) |
| cushion | pillow | A different object (similarity 0.31) |
| mic | microphone | Its vector is unrelated (0.26, nearest label `blueberry`) |
| wrist watch | wristwatch | Its average lands on `hand` (0.68) |
| teeter totter | see saw | `totter` is past GloVe rank 130,000 |
| hotdog, houseplant, lightbulb, paperclip and six more | | Rare joined words (past rank 98,000) with vectors unrelated to their subject |

27 held-out candidates were dropped for a similarity to their label under 0.35 or a rank past 100,000, such as
`cherub`, `bumblebee` and `teacup`.

### Checks

- `tests/text/test_caption.py` passes against the new files: no name is shared by two subjects, every name is plain
  lowercase words, every held-out subject has training names, and no held-out word appears in any training caption.
- `drew-data\vocab_prepare_345.py` writes the vocabulary to `processed\vocab_345`: 40,060 words, holding all 547
  caption words. Its first 40,000 words and vectors are those of `processed\vocab`, so every word keeps its id; the 60
  added are rarer label and held-out words such as `giraffe` and `squiggle`.

### Findings

- **A label's own vector is sometimes the problem, not its synonym's.** `shrub` scores 0.07 against `bush`, whose
  vector follows the president; `minivan` scores 0.24 against `van`, whose vector follows the Dutch "van"; `watch`
  scores 0.10 against `wristwatch` and lands nearest `saw`, as both follow verbs. These names stay: they name their
  subject in plain usage, and training ties them to it.
- **Many synonyms land nearest another subject**: `tub` on `hot tub`, `sea` on `sea turtle`, `burger` on `pizza`,
  `skillet` on `oven`, `squad car` on `car`. The label each one names is still the one it trains with.
- **Held-out words are often closer to a neighboring subject than to their own.** Of the 95, 31 land nearest another
  label, such as `football` on `basketball` (0.86, against 0.80 for `soccer ball`), `dagger` on `sword` and `lamb` on
  `steak`. Those are the hardest tests of whether the encoder generalizes.
- **The first letter gives the wrong article for 37 training names**: `hourglass` takes "an" and `ufo` "a", four
  landmarks take "the" (`eiffel tower`), and 31 plurals and nouns that can't be counted take none (`scissors`,
  `grass`).

### Decisions

- **A name is kept when it names the subject in plain usage**, even if its GloVe vector follows another meaning, as
  long as no other subject shares that meaning (`watch`, `shrub`, `minivan`). A name that names another subject as
  well is left out (`phone`, `alarm`, `balloon`).
- **A held-out word must be placeable from its vector**: similarity to its label of at least 0.35 and rank within
  100,000.
- **Labels made of joined words that GloVe lacks are split**, and the split form is the subject's first name.
- **`ARTICLE_EXCEPTIONS` lists 45 names**: those 37 and 8 held-out words (`jeans`, `sunshine`). An empty article
  leaves the name bare ("drawing of scissors"). A test fails if an exception names a word in neither names file.

## Dataset of every subject (2026-12-14)

### Setup

All 345 Quick, Draw! subjects, 24.0 GB of simplified `.ndjson`, went through the same fitting, tokenizing and split as
the 10-subject dataset, by `drew-data\tokens_prepare_345.py` into `processed\tokens_345`. The subject field of the
index is now 16 bits wide (`MAX_SUBJECTS` 65,536); datasets written with the 8-bit field still load.

### Counts

| Measure | Value |
|---|---|
| Doodles read | 50,426,266 |
| Kept | 46,069,400 (91.4%) |
| Left out: not recognized by the game | 4,289,450 |
| Left out: over 128 tokens | 65,923 |
| Left out: rejected by fit | 1,493 |
| Tokens | 1,451,059,856 (2.9 GB) |
| Train, validation, test | 43,764,226, 1,152,081, 1,153,093 |
| Training drawings per subject | 88,162 (panda) to 307,669, median 115,919 |
| Tokens per drawing | Mean 31.5, median 28, 99th percentile 86 |
| Batch of 128, longest drawing | 96.7 on average, against 87.9 for the 10 subjects: 67% padding, against 63% |

### Findings

- **The game's own rejections dominate.** Most subjects lose about 22,000 doodles the game didn't recognize; fitting
  rejects 1,493 in all.
- **Few subjects run long.** `blackberry` loses 9.0% of its doodles to the 128-token limit (dense dots), `camouflage`
  4.4%, and no other subject more than 2.2%. `blackberry` keeps the smallest share, 79.7%.
- **Every subject has well over 35,000 training drawings**, so a cap of 35,000 a subject trains on 12,075,000
  drawings, 94,335 batches of 128 an epoch.

## Training on every subject (2026-12-15)

### Setup

`drew-data\train_345.py` trains the same `SMALL` model on `processed\tokens_345`, with the vocabulary of
`processed\vocab_345` and every name in `names.toml`:

| Setting | Value |
|---|---|
| Training drawings | At most 35,000 a subject, sampled with seed 0: 12,075,000, as every subject has more |
| Steps | 3 epochs of 94,335 batches of 128: 283,005 |
| Optimizer, schedule, dropout | As before: AdamW, warmup over 1,000 steps to 3e-4, cosine down to 3e-5, clipping at 1.0, dropout 0.1, caption dropout 0.1 |
| Precision | bfloat16 autocast for training steps; validation and sheets in float32 |
| Validation | 50 fixed batches of 128 from the validation part of all 345 subjects, every 2,500 steps |
| Sheets | 29 prompts, one drawing each: the 10 first subjects with their first held-out words, and 10 new subjects (airplane, apple, butterfly, dog, guitar, hot air balloon, ladder, snowman, The Eiffel Tower, umbrella) with theirs (`jet`, `puppy`) |

The run took 2 hours 16 minutes.

### Losses

The training loss is the average of the 250 steps before each step shown.

| Step | Training loss | Validation loss | Gradient norm | Learning rate |
|---|---|---|---|---|
| 2,500 | 4.530 | 4.418 | 0.94 | 3.00e-4 |
| 10,000 | 4.094 | 3.999 | 0.92 | 2.99e-4 |
| 50,000 | 3.848 | 3.758 | 0.92 | 2.80e-4 |
| 95,000 | 3.795 | 3.704 | 1.07 | 2.33e-4 |
| 150,000 | 3.744 | 3.657 | 1.27 | 1.53e-4 |
| 190,000 | 3.710 | 3.622 | 1.49 | 9.62e-5 |
| 250,000 | 3.674 | 3.584 | 1.78 | 3.90e-5 |
| **283,005** | 3.674 | **3.573** | 1.94 | 3.00e-5 |

### Samples

Beyond the sheets, the kept checkpoint drew 4 samples at temperature 1 for each subject's first name (1,380) and for
each held-out word (380):

| Prompts | Decoded | Rejected: a repeated point | Rejected: other rules | Mean tokens |
|---|---|---|---|---|
| First names | 83.3% | 16.6% | 0.1% | 34.7 |
| Held-out words | 80.8% | 17.6% | 1.6% | 39.3 |

No prompt had all 4 of its samples rejected. The sheets rejected 6 of 29 cells on average, from step 2,500 to the end,
with no trend.

At step 283,005, the sheet drew recognizably: a cat's head with ears, a clock's dial with tick marks, two fish, a house
with a door, a five-pointed star, a dog's face with ears, a puppy, an apple, a butterfly, an airplane, a hot air
balloon, a snowman and the Eiffel Tower. The sun, the oak and the umbrella were loose lines, and the bicycle, car,
automobile, feline, flower and tree cells were rejected.

### Findings

- **The validation loss fell through the whole run**, to 3.573 at the last step, but slowly at the end: by 0.003 over
  the last 5,000 steps. It isn't comparable with the 10-subject runs, whose validation set held 10 subjects.
- **No overfitting.** The validation loss stayed 0.08 to 0.10 below the training loss from step 50,000 on, and the
  epoch boundaries left no mark on either loss, though each epoch repeats the same 12 million drawings.
- **The gradient norm rose steadily**, from 0.92 at step 50,000 to 1.94 at the end, so clipping was active for the
  second half. Unlike the first run, the validation loss kept falling while it rose.
- **About one sample in six repeats a point.** Training drawings never do, so this is sampling at temperature 1
  picking low-probability tokens, about once in 200 tokens. It is the only common way samples fail.
- **Samples run slightly long**: 34.7 tokens for first names against 31.5 in the data, and 39.3 for held-out words.
- **Stars now draw**: five points at step 283,005, against crossing lines in the 10-subject runs.

### Decisions

- **The kept checkpoint is the last one**, step 283,005, also the lowest validation loss.

## Sampling (2026-12-15)

### Setup

`drew_training/model/sampler.py` draws one token at a time and adjusts the model's logits before each draw:

| Part | What it does |
|---|---|
| Grammar mask | A `Pen` per drawing (last token, length, strokes begun, points in the current stroke) gives the tokens allowed next: points after START or LIFT; a different point, LIFT or END after a point; END alone at the 128th token; no LIFT without room for a point and END after it, nor past 64 strokes; no point past 256 in a stroke |
| Classifier-free guidance | Each prompt runs beside the empty prompt in one batch of twice the size, both rows taking the same drawing tokens; the logits become `l_u + w · (l_c − l_u)` |
| Order | Guidance, then the mask, then temperature, then top-p (nucleus) sampling |

The mask comes after guidance, as masking both sets of logits first computes −∞ − (−∞). Sampling runs in float32 with
the models in eval mode. `tests/model/test_sampler.py` covers each part, and checks that every drawing an untrained
model samples decodes.

`drew-data\sample_check.py` loads the kept checkpoint (step 283,005). Each run samples 1,000 drawings, cycling through
the first name of each of the 345 subjects, 250 prompts a batch, and decodes and checks each; draws 8 samples each of
`cat`, `house`, `star` and `bicycle`; and draws the 29 prompts of the training sheets, with the same seed on every
sheet. It ran twice:

| Run | Settings | Sheets in `drew-data\runs\` |
|---|---|---|
| One setting at a time | Guidance 2.0, temperature 0.8 and top-p 0.9 (the defaults then), then a sheet per value of one setting, the others at those values | `sample_20261215-191823\` |
| Combined (`--combined`) | Temperature 0.6 and top-p 0.8, the best single-setting sheets, together at guidance 2.0, 2.5 and 3.0 | `sample_20261215-193133\` |

A second script timed one batch of 250 prompts at the settings of the first run, with the GPU synchronized around each
timed call.

### Counts

| Guidance | Temperature | Top-p | Drawings that pass | Mean tokens, first names | Mean tokens, sheet | Different drawings of 8 | Time for 1,000 |
|---|---|---|---|---|---|---|---|
| 2.0 | 0.8 | 0.9 | 1,000 of 1,000 | 29.6 | 33.6 | 8 for each prompt | 143.9 s |
| 2.0 | 0.6 | 0.8 | 1,000 of 1,000 | 33.0 | 37.2 | 8 for each prompt | 177.5 s |
| 2.5 | 0.6 | 0.8 | 1,000 of 1,000 | 32.0 | 39.9 | 8 for each prompt | 64.6 s |
| 3.0 | 0.6 | 0.8 | 1,000 of 1,000 | 32.2 | 37.8 | 8 for each prompt | 64.6 s |

Mean tokens per sheet in the first run, one setting changed at a time from guidance 2.0, temperature 0.8 and top-p
0.9 (33.6):

| Setting | Values and mean tokens |
|---|---|
| Guidance | 1.0: 38.5 · 1.5: 32.0 · 2.0: 33.6 · 3.0: 32.7 |
| Temperature | 0.6: 37.7 · 0.8: 33.6 · 1.0: 33.9 |
| Top-p | 0.8: 33.9 · 0.9: 33.6 · 1.0: 32.2 |

The first run's three sheets at its own settings (`guidance_2.0`, `temperature_0.8`, `top_p_0.9`) are identical.

One batch of 250 prompts:

| Part | Time | Share |
|---|---|---|
| Transformer, 127 steps | 25.7 s | 95% |
| `allowed` | 0.3 s | 1% |
| `advance` | 0.2 s | 1% |
| Everything else | 0.9 s | 3% |
| **Whole batch** | **27.1 s** | |

The batch's longest drawing reached the 128-token limit, against a mean of 29.4 tokens.

### Sheets

The 8 samples of each variety prompt in the first run are all on-subject and differ in shape and detail: cat faces
with ears, with or without eyes and whiskers; houses with and without a door; five-pointed stars drawn as an outline or
as crossing lines; bicycles with two wheels, with or without spokes.

One setting at a time, on the guidance 1.0, 2.0 and 3.0 and temperature 0.6 sheets:

- **Guidance 1.0** draws most subjects, more loosely than 2.0: the oak and the dwelling are partial frames.
- **Guidance 2.0 and 3.0** draw the clock with hands, the fish, the airplane, the jet and the umbrella cleanly. At 3.0
  the star is a clean five-pointed star and the Eiffel Tower has crossbars.
- **Temperature 0.6** draws the star, the fish, the airplane, the jet, the apple and the umbrella the most cleanly of
  the four, and the dwelling as a castle with battlements.

Combined, at temperature 0.6 and top-p 0.8:

- **Guidance 2.0** draws the clock with two hands, the Eiffel Tower with crossbars, the dwelling as a castle, and the
  dog with a body and legs. All 8 cats have eyes and whiskers, and the 8 stars vary from an outline to crossing lines.
- **Guidance 2.5** is close to 2.0. The clock has one short hand and the salmon is an outline without stripes.
- **Guidance 3.0** loses parts: the clock has no hands, the Eiffel Tower is a single line, and two of the 8 bicycles
  have no frame. Its 8 stars are all drawn as crossing lines.

On every sheet examined in both runs, **`feline` and `sunshine` are never drawn as a cat or a sun**: `feline` as a
flower on a stem, a bird or a swan, and `sunshine` as a zigzag or scribble over a horizontal line. The other held-out
words (`automobile`, `salmon`, `blossom`, `dwelling`, `oak`, `jet`, `puppy`) draw as their subjects on at least one
sheet.

### Findings

- **Every sample is valid.** Against the earlier samples at temperature 1 with no mask, of which 16.6% repeated a
  point and 0.1% broke another rule, all 4,000 pass.
- **Guidance shortens drawings and makes them more recognizable, up to a point.** Going from 1.0 to 1.5 cuts the mean
  from 38.5 to 32.0 tokens, the largest change of any setting; from 1.5 to 3.0 the mean stays within 32.0 to 33.6.
  Combined with temperature 0.6 and top-p 0.8, drawings lose parts above guidance 2.0 and stars lose variety, on these
  sheets of one sample per prompt.
- **Lower temperature lengthens drawings**, from 33.6 tokens at 0.8 to 37.7 at 0.6, and adds detail.
- **Top-p changes length little**: 32.2 to 33.9 tokens across 0.8 to 1.0.
- **Temperature 0.6 and top-p 0.8 combine without losing variety**: every prompt gives 8 different drawings at every
  guidance weight.
- **The combined settings bring the length close to the data's**: 32.0 to 33.0 tokens for first names, against 31.5
  in the data, 29.6 at guidance 2.0, temperature 0.8 and top-p 0.9, and 34.7 in the earlier samples at temperature 1.
- **The transformer takes 95% of the sampling time.** Each step runs it over the whole sequence so far, for twice the
  batch, and a batch runs until its longest drawing ends: 127 steps for a mean drawing of 29.4 tokens. The mask and
  the pens, at 2%, are not a cost.
- **The time for 1,000 drawings varies by almost three times between runs of the same size.** The first run of the
  combined process was the slowest; the run times weren't broken down by part.
- **Sampling on the GPU is reproducible**: the same seed and settings drew identical sheets.

### Decisions

- **The sampler's defaults are guidance 2.0, temperature 0.6 and top-p 0.8**, in place of 2.0, 0.8 and 0.9: the
  combined sheets drew the most complete subjects at guidance 2.0, with the variety and the length of the data kept.

## Key-value cache (2026-12-15)

### Setup

`drew_training/model/cache.py` keeps each attention layer's keys and values for the positions already computed.
`Transformer.forward` takes the cache: the first call reads the prefix and START, and each later call reads only the
newest token, at the next position, attending to every cached position. `sample` uses it when `Settings.cache` is on,
the default. The tests compare cached and plain outputs of `Attention`, `Block` and `Transformer`, filled one position
a step, two then two then one, and all at once.

`drew-data\sample_check.py --cache`, on the kept checkpoint at guidance 2.0, temperature 0.6 and top-p 0.8:

- draws the 29 sheet prompts, then runs those drawings and their empty-prompt rows through the transformer whole and
  a token at a time with the cache, and compares the logits at every position;
- draws 8 prompts each way untimed, then times 1,000 drawings of the subjects' first names without and with the cache,
  in the same process.

### Counts

| Measure | Without the cache | With the cache |
|---|---|---|
| Time for 1,000 drawings | 71.4 s | 5.3 s |
| Drawings that pass the checker | 1,000 of 1,000 | 1,000 of 1,000 |
| Mean tokens | 33.0 | 33.0 |

| Logits compared | Largest difference |
|---|---|
| Tiny untrained model, CPU, three ways of filling the cache | 6.0 × 10⁻⁸ |
| Kept checkpoint, GPU, every position of the 29 sheet drawings | 4.6 × 10⁻⁵ |

### Findings

- **The cache gives the same logits within rounding**, 4.6 × 10⁻⁵ at most on the GPU, under the tolerance of 10⁻⁴.
- **Sampling is 13.5 times faster with the cache.** Each step now runs the transformer on one position instead of the
  whole sequence.

## Judge and evaluation (2026-12-22)

### Setup

`drew_training/drawings/raster.py` turns a drawing into a 32×32 image of 0s and 1s, read `image[y, x]`. `plot_line`
draws each line between consecutive points with Bresenham's algorithm, in integers only. It always runs from the
smaller endpoint, compared as an `(x, y)` tuple, so a line gives the same cells in both directions. A one-point stroke
inks one pixel. The tests check the eight octants against the rounded true line, and, for every pair of points on a
6×6 grid, that a line has no gaps, has one point per step, keeps every point within half a cell of the true line and
gives the same cells backward.

`drew_training/evaluation/judge.py` is the judge, a CNN that names a rasterized drawing's subject: three blocks of a
3×3 convolution (padding 1), ReLU and 2×2 max-pooling, with 1 → 32 → 64 → 128 channels, then a linear layer from the
128 × 4 × 4 = 2,048 features to the 345 subjects. That's 799,577 parameters. `features` returns the 2,048-number
vector the linear layer reads.

`drew_training/evaluation/measures.py`:

| Measure | What it computes |
|---|---|
| `accuracy` | Share of rows whose highest logit is at their target |
| `diversity` | Mean Euclidean distance over every pair of different rows of one prompt's features; `nan` below two rows |
| `validity` | Share of samples that decode and pass the checker; an empty list raises |
| `confident_failures` | The wrong rows, ranked by the probability of the wrong guess, highest first |

The scripts in `drew-data`:

- **`judge_prepare.py`** rasterizes up to 3,000 training, 100 validation and 300 test drawings of each subject from
  the split of the 345-subject dataset (seed 0). That's 1,035,000, 34,500 and 103,500 images, each packed to 128
  bytes, in `processed\rasters_345\`.
- **`judge_train.py`** trains the judge with Adam (learning rate 10⁻³, batches of 512) for 10 epochs. It keeps the
  epoch with the best validation accuracy and records its test accuracy.
- **`evaluate.py`** loads a checkpoint and samples 50 drawings for each prompt. The prompts are each subject's first
  name (345 prompts) and every held-out word in the vocabulary (95 prompts). Sampling uses guidance 2.0, temperature
  0.6 and top-p 0.8, from seed 0. The judge then judges every drawing. The script prints the table and saves, in its
  run folder, a CSV of each prompt's accuracy and diversity, a sheet of the 20 surest failures, and a sheet of 8
  drawings each of words chosen by hand. The reference row is the judge on the test rasters, the diversity of 50 test
  doodles of each subject, and the test split's median length.

### Judge

| Epoch | Training loss | Validation accuracy |
|---|---|---|
| 1 | 1.978 | 61.3% |
| 2 | 1.369 | 64.5% |
| 3 | 1.229 | 66.0% |
| 4 | 1.147 | 66.8% |
| 5 | 1.089 | 67.2% |
| 6 | 1.048 | 67.1% |
| 7 | 1.014 | 67.3% |
| 8 | 0.986 | 67.6% |
| 9 | 0.963 | 67.4% |
| 10 | 0.944 | 67.4% |

The kept judge is from epoch 8, `runs\judge_20261222-191548\judge.pt` (sha256 starting `187f8e95585c`). **Its test
accuracy is 67.4%**, against chance at 0.29%.

The subjects it is least sure of on real test doodles, with the subject each is most often mistaken for:

| Subject | Accuracy | Most often taken for |
|---|---|---|
| marker | 13% | crayon, 13% |
| garden hose | 21% | snake, 6% |
| bear | 25% | panda, 11% |
| squiggle | 25% | ocean, 16% |
| aircraft carrier | 26% | cruise ship, 11% |
| pool | 26% | pond, 10% |
| dog | 31% | horse, 10% |
| coffee cup | 32% | mug, 41% |

### Counts

The kept checkpoint (step 283,005):

| Drawings | Prompt accuracy | Diversity | Validity | Median tokens |
|---|---|---|---|---|
| Trained wordings (345 prompts) | 90.2% | 19.28 | 100.0% | 25 |
| Held-out words (95 prompts) | 29.2% | 21.93 | 100.0% | 34 |
| Real test doodles | 67.4% | 25.62 | 100.0% | 28 |

Accuracy across prompts:

| Prompts | Mean | Median | At 100% | At 0% | Below 50% |
|---|---|---|---|---|---|
| Trained wordings | 90.2% | 98% | 136 of 345 | 0 | 16 |
| Held-out words | 29.2% | 6% | 5 of 95 | 28 | 69 |

The lowest trained wordings, with the judge's own accuracy on real doodles of the subject and what it most often
takes them for:

| Prompt | Accuracy of drawings | Judge on real doodles | Most often taken for, on real doodles |
|---|---|---|---|
| hurricane | 8% | 39% | tornado, 30% |
| coffee cup | 12% | 32% | mug, 41% |
| school bus | 14% | 46% | bus, 31% |
| face | 20% | 68% | smiley face, 12% |
| cup | 24% | 37% | mug, 28% |
| marker | 26% | 13% | crayon, 13% |
| violin | 34% | 51% | guitar, 19% |

The held-out words at the extremes:

| | Words |
|---|---|
| 96% to 100% | earphones, clinic, slacks, sneaker, stairway (100%); airliner, kayak, sunglasses, penitentiary (98%); jet, squid, yacht (96%) |
| 0% | 28 words, among them feline, sunshine, oak, dwelling, biscuit, quill, trout, spaceship, toad, lyre, pony, crayfish, jeans, parakeet |

The held-out words named in the sampling sheets: `feline` 0%, `sunshine` 0%, `oak` 0%, `dwelling` 0%, `puppy` 2%,
`salmon` 8%, `kitten` 38%, `automobile` 62%, `blossom` 74%, `jet` 96%.

### Sheets

**The 20 surest failures all come from held-out words, and the judge is sure of each to 1.00.** They are 9 words
repeated: `pony` drawn as roller skates (4), `moped` as a bicycle (3), `smartphone` as a calculator (3), `drizzle` as a
beard (3), `dwelling` as a castle (2), `orchid` as a spider (2), `sunshine` as rain, `dagger` as a popsicle and
`spaceship` as a sink.

- **The model drew the wrong subject** for `pony` (an L-shaped boot on wheels), `moped` (a bicycle), `dwelling` (a
  castle with battlements), `sunshine` (a cloud with rain), `dagger` (a popsicle) and `spaceship` (a sink with a tap).
- **The judge is wrong about `drizzle`**: the three drawings are rain clouds with falling lines, which it reads as a
  beard. On real test doodles it takes 0% of rain for beard.
- **`smartphone` and `orchid` are unclear**: the phones have a screen and a keypad, much like a calculator; the
  flowers are a center with long thin petals, much like a spider.

The hand-picked words, in GloVe and in no caption:

- **`limousine`** draws 8 vehicles: long bodies on two wheels, some with windows.
- **`puppies`** draws 8 animal faces with large ears, closer to a bear or a mouse than a dog in most.
- **`hound`** draws mixed animals: 4 of 8 are a body on legs, the others heads, one with whiskers like a cat.

### Findings

- **The model's drawings of trained wordings are easier to recognize than human doodles.** The judge names 90.2% of
  them against 67.4% of real test doodles. At temperature 0.6 and guidance 2.0 the drawings are closer to each
  subject's typical shape. They are also less varied: their diversity, 19.28, is 75% of the real doodles' 25.62. The
  judge's test accuracy is therefore not a ceiling on the model's accuracy.
- **The trained wordings that fail are mostly subjects with a near twin**: hurricane and tornado, coffee cup, cup and
  mug, school bus and bus, face and smiley face, violin and guitar. The judge confuses the same pairs on real doodles,
  so these scores measure the judge as much as the model.
- **Held-out words reach 29.2%, 100 times chance, but split in two.** 12 words reach 96% or more, while 28 are never
  recognized. The words that work are mostly close synonyms or near-compounds of their subject's name (earphones,
  slacks, sneaker, airliner, kayak). In the sheet of failures, every wrong drawing of a word is the same wrong
  subject, but that sheet holds only the 9 words the judge is surest of; across all failing words, most draw a mix
  (see the next section).
- **Held-out drawings are longer and more varied than trained ones**: a median of 34 tokens against 25, and diversity
  21.93 against 19.28.
- **The judge is overconfident**: all 20 failures are at a probability of 1.00, including the rain clouds it calls a
  beard.
- **The judge stops improving after epoch 5**: validation accuracy stays within 67.1% to 67.6% while the training
  loss falls from 1.089 to 0.944.
- **Every one of the 22,000 drawings is valid.**

### Decisions

- **The judge is fixed** at `runs\judge_20261222-191548\judge.pt` (`187f8e95585c`), the default in `evaluate.py`, for
  every comparison of checkpoints.
- **Evaluation runs at guidance 2.0, temperature 0.6 and top-p 0.8, from seed 0, with 50 drawings a prompt**, the
  sampler's defaults.

## Held-out words in GloVe and the encoder (2026-12-22)

### Setup

`drew-data\neighbors_check.py` takes the 95 held-out words of the evaluation and ranks the 345 subjects for each word
in two spaces:

- **GloVe:** the averaged word vectors the encoder reads (`Encoder.average`). Each subject scores the cosine
  similarity of its closest name in `names.toml`.
- **The encoder:** its output prefix for the word against the prefix of every name, flattened, with the same rule.

It then samples 50 drawings of each word, on the kept checkpoint at the evaluation settings, and records the subject
the judge sees most often in them and that subject's share of the drawings. The output, one row per word, is
`neighbors.csv` in the evaluation's run folder.

### Counts

| Space | Subject nearest | Subject in the top 5 | Median rank |
|---|---|---|---|
| GloVe | 65 of 95 (68.4%) | 91 (95.8%) | 1 |
| Encoder | 62 (65.3%) | 86 (90.5%) | 1 |

Model accuracy, grouped by the rank of the word's subject:

| Rank | GloVe: words | Mean accuracy | Encoder: words | Mean accuracy |
|---|---|---|---|---|
| 1 | 65 | 38.0% | 62 | 40.0% |
| 2 to 5 | 26 | 9.1% | 24 | 9.2% |
| 6 to 20 | 3 | 22.7% | 7 | 8.3% |
| Over 20 | 1 | 0.0% | 2 | 8.0% |

| GloVe | Encoder | Words | Mean accuracy |
|---|---|---|---|
| Subject nearest | Subject nearest | 54 | 44.1% |
| Subject nearest | Another nearest | 11 | 8.0% |
| Another nearest | Subject nearest | 8 | 12.2% |
| Another nearest | Another nearest | 22 | 9.4% |

Of the 54 words whose subject is nearest in both, 13 reach 90% or more, 29 are below 50% and 9 are at 0%.

Of the 69 words below 50%, the subject drawn most often is the encoder's nearest subject for 17 and GloVe's for 11.
The most-drawn subject takes a median of 28% of a word's drawings; 20 of the 69 words have one subject in half their
drawings or more.

The 28 words at 0%:

| Word (subject) | GloVe rank, nearest | Encoder rank, nearest | Drawn most |
|---|---|---|---|
| feline (cat) | 1 | 2, bird | bird, 34% |
| biscuit (cookie) | 1 | 1 | basketball, 18% |
| quill (feather) | 1 | 23, syringe | spoon, 8% |
| trout (fish) | 1 | 1 | golf club, 14% |
| spaceship (flying saucer) | 2, airplane | 4, airplane | cruise ship, 90% |
| toad (frog) | 1 | 1 | snake, 12% |
| lyre (harp) | 1 | 2, trombone | squiggle, 16% |
| pony (horse) | 5, rollerskates | 5, rollerskates | rollerskates, 38% |
| dwelling (house) | 5, barn | 6, bed | castle, 68% |
| crayfish (lobster) | 2, snake | 5, peas | feather, 40% |
| jeans (pants) | 1 | 1 | shorts, 86% |
| parakeet (parrot) | 1 | 1 | mouse, 20% |
| lake (pond) | 1 | 1 | river, 58% |
| hare (rabbit) | 2, elephant | 1 | sheep, 24% |
| shears (scissors) | 1 | 2, broom | rake, 64% |
| lamb (sheep) | 25, steak | 1 | bread, 18% |
| football (soccer ball) | 2, basketball | 3, basketball | basketball, 86% |
| tarantula (spider) | 1 | 7, cat | golf club, 26% |
| teaspoon (spoon) | 2, onion | 4, onion | pear, 56% |
| chipmunk (squirrel) | 1 | 2, raccoon | bear, 16% |
| sunshine (sun) | 2, rain | 2, rain | rain, 24% |
| cardigan (sweater) | 1 | 1 | golf club, 40% |
| needle (syringe) | 1 | 1 | crayon, 12% |
| molar (tooth) | 1 | 15, hexagon | hexagon, 50% |
| oak (tree) | 1 | 2, leaf | matches, 20% |
| maple (tree) | 5, leaf | 19, leaf | ice cream, 48% |
| urn (vase) | 1 | 17, skull | pond, 46% |
| melon (watermelon) | 1 | 1 | pear, 22% |

### Findings

- **GloVe mostly points the right way.** For 68% of held-out words the subject is the nearest of 345, and for 96% it
  is in the top 5.
- **The encoder mostly keeps GloVe's neighbors**: the subject is nearest for 65% of words after it, against 68%
  before. 11 words lose their subject in the encoder and 8 gain it.
- **The largest loss comes after the encoder.** When the subject is nearest in both spaces, the model draws it 44% of
  the time on average, and 9 of those 54 words are never drawn as their subject.
- **A word whose subject is not the nearest is almost never drawn**: 9% on average with the subject second to fifth,
  in either space.
- **Most failing words draw a mix, not one wrong subject.** The most-drawn subject takes a median of 28% of a failing
  word's drawings, and it matches the encoder's or GloVe's nearest subject for only 17 and 11 of the 69 words. The
  drawn subjects are often unrelated to the word (cardigan as a golf club, needle as a crayon, oak as matches).
- **The consistent failures are mostly near neighbors**: jeans as shorts (86%), football as basketball (86%), lake as
  river (58%), dwelling as a castle (68%), spaceship as a cruise ship (90%). Several of these are pairs the judge
  also finds hard to tell apart.
- **GloVe's own neighbors explain a few failures**: `sunshine` is nearer to rain than to sun, `pony` to roller skates,
  `football` to basketball, and `teaspoon` to onion.

## Transformer text encoder (2026-12-27)

### Setup

`drew_training/model/encoder.py` now reads a prompt's words in order, where it averaged their GloVe vectors before:

| Part | Value |
|---|---|
| Words | The frozen GloVe vectors (100 wide), projected to the model's width, 256 |
| Positions | A learned vector for each of the 24 word slots (`MAX_WORDS`) |
| Blocks | 2 transformer blocks, 8 heads, no causal mask: each word reads every real word of the prompt |
| Padding | Masked: no word reads a padded slot. An empty prompt gets a learned vector in slot 0, so it has one real slot |
| Output | One prefix vector per word slot (24, not 4), with the mask of which slots are real |
| Trained parameters | 1,606,400, the GloVe table excluded |

The drawing transformer's attention now takes its mask from the caller, and it combines the causal mask with the
prefix's padding: no drawing token reads a padded prefix slot, with or without the key-value cache.

`drew-data\train_345.py` trained it from scratch with every setting of the 2026-12-15 run unchanged: the same 12,075,000
drawings, 283,005 steps, seed, schedule and validation batches. Prompts are padded to 24 slots. The run took 3 hours 2
minutes, against 2 hours 16 minutes before: the prefix is 6 times longer and the encoder has two blocks.

### Losses

| Step | Training loss | Validation loss | Before (validation) | Gradient norm |
|---|---|---|---|---|
| 2,500 | 4.497 | 4.382 | 4.418 | 0.96 |
| 10,000 | 4.082 | 3.986 | 3.999 | 0.85 |
| 50,000 | 3.846 | 3.756 | 3.758 | 0.87 |
| 100,000 | | 3.692 | 3.697 | |
| 150,000 | 3.742 | 3.653 | 3.657 | 1.21 |
| 200,000 | | 3.611 | 3.616 | |
| 250,000 | 3.671 | 3.581 | 3.584 | 1.74 |
| **283,005** | 3.672 | **3.572** | 3.573 | 1.88 |

### Counts

`evaluate.py` on the last checkpoint (step 283,005), with the same judge, settings and seed as before:

| Drawings | Prompt accuracy | Before | Diversity | Before | Validity | Median tokens | Before |
|---|---|---|---|---|---|---|---|
| Trained wordings (345 prompts) | 90.1% | 90.2% | 19.16 | 19.28 | 100.0% | 24 | 25 |
| Held-out words (95 prompts) | 28.0% | 29.2% | 23.29 | 21.93 | 100.0% | **127** | 34 |
| Real test doodles | 67.4% | | 25.62 | | 100.0% | 28 | |

The held-out words' median of 127 tokens led to a check: 25 drawings each of 8 trained names and 8 held-out words,
at three guidance settings, with a one-off script that isn't kept.

| Guidance | Trained: median tokens | At the 128 limit | Held-out: median tokens | At the 128 limit |
|---|---|---|---|---|
| 0 | 42 | 24% | 42 | 24% |
| 1 | 30 | 4% | 128 | 54% |
| 2 | 29 | 0% | 128 | 52% |

The long drawings start like a normal drawing, then repeat one-point strokes, a point and a lift again and again,
on or next to the same dot, until the sampler's limit ends them.

### Findings

- **Single-subject numbers hold.** The validation loss ends 0.001 below the old run, and stayed 0.002 to 0.005 below
  it from step 50,000 on. Accuracy on trained wordings is 90.1% against 90.2%, and held-out words 28.0% against 29.2%.
- **Held-out words now end in a loop of dots half the time.** At guidance 1 and 2, about half the drawings of a
  held-out word run to the 128-token limit, against none of the trained names at guidance 2. The judge still names the
  drawing's first part, so accuracy barely moves, but the drawings are worse than the numbers say. The diversity rises
  for the same reason: the dots spread the features.
- **The loop comes from the prompt, not from guidance.** Guidance 0 draws from the empty prompt alone, and loops 24% of
  the time for both kinds of prompt. Guidance 1 draws from the prompt alone, with no guidance at all: a trained name
  loops 4% of the time there, a held-out word 54%. So the model itself loops on a prefix built from an unseen word,
  which sits further from what it trained on than the old average of vectors did.

### Decisions

- **The transformer encoder stays**: it keeps the single-subject numbers and reads word order, which scenes need.
- **The dot loop is open.** Scenes go ahead; the loop is checked again on the scenes run, whose prompts are longer and
  more varied.

## Dot loops on unseen words (2026-12-27)

### Setup

The transformer encoder's checkpoint ends half its drawings of held-out words in a loop of one-point strokes (see the
previous entry). Three checks, all at the evaluation settings (guidance 2.0, temperature 0.6, top-p 0.8, seed 0):

- **The data:** the longest run of one-point strokes in each of 200,000 random training drawings.
- **The prefix:** for each of the 95 held-out words, its prefix averaged over its real slots, against the nearest of
  every trained name's (cosine distance), and the share of 25 drawings with a run of 8 or more one-point strokes.
- **Fixes:** a rule in a copy of the sampler that refuses more than N one-point strokes in a row, on the kept
  checkpoint; then four runs of 30,000 steps with `train_345.py`'s settings and schedule, each measured on 10 drawings
  of every trained name and 25 of every held-out word:

| Run | Change |
|---|---|
| Baseline | None |
| Noise 0.5 | Gaussian noise added to each caption word's GloVe vector while training, scaled to the vector's size: the noisy vector keeps a cosine of about 0.89 with it |
| Noise 1.0 | The same at 1.0: a cosine of about 0.71 |
| Averaged path | The average of the projected words added to every slot of the encoder's output |

### Counts

Runs of one-point strokes in real drawings:

| Longest run | 1 or more | 2 or more | 3 or more | 5 or more | 8 or more |
|---|---|---|---|---|---|
| Drawings | 13.6% | 3.4% | 1.4% | 0.4% | 0.1% |

Against 41.5% of the kept checkpoint's held-out drawings with a run of 8 or more.

The loop rate follows the prefix's distance from the nearest trained name (Spearman 0.79 over 95 words):

| Held-out words | Mean distance | Loop rate |
|---|---|---|
| Nearest third | 0.125 | 8% |
| Middle third | 0.378 | 47% |
| Farthest third | 0.545 | 70% |

The worst: `kitten` and `biscuit` 100%, `feline` and `rat` 96%, `stallion`, `crayfish`, `salmon` and `locomotive` 92%.

The sampler rule, on held-out words:

| Rule | Accuracy | Median tokens | At the 128 limit | Runs of 8 or more |
|---|---|---|---|---|
| None | 26.7% | 127 | 44% | 42% |
| At most 4 in a row | 27.2% | 88 | 39% | 0% |
| At most 2 in a row | 26.5% | 83 | 37% | 0% |

Trained names stay at 89% to 91% accuracy under every rule.

The short runs:

| Run | Validation loss | Trained: accuracy | Trained: runs of 8 or more | Held-out: accuracy | Held-out: runs of 8 or more | Held-out: at the 128 limit |
|---|---|---|---|---|---|---|
| Baseline | 3.778 | 83.1% | 9% | 29.9% | 15% | 14% |
| **Noise 0.5** | 3.778 | 83.0% | 9% | **35.5%** | **9%** | **9%** |
| Noise 1.0 | 3.782 | 80.4% | 9% | 32.6% | 20% | 18% |
| Averaged path | 3.780 | 84.3% | 10% | 29.0% | 18% | 15% |

### Findings

- **The loop is the model's, not the data's.** Real drawings almost never have 8 one-point strokes in a row (0.1%).
- **An unfamiliar prefix sets it off.** Words whose prefix sits far from every trained name loop most, 70% for the
  farthest third against 8% for the nearest.
- **A sampler rule only moves the loop.** It removes the runs of dots, but most of those drawings still reach the
  128-token limit some other way, and accuracy doesn't change.
- **Noise 0.5 is the only change that helps.** In the short runs it raises held-out accuracy from 29.9% to 35.5% and
  brings held-out loops down to the trained names' level (9%), with the same validation loss and trained accuracy.
  Noise 1.0 blurs the subjects (trained accuracy falls to 80.4%) and loops more; the averaged path changes nothing.
- **Short runs loop less**: the baseline's held-out drawings loop 15% of the time at 30,000 steps, against 42% after
  283,005. The loop grows with training, so the short runs show the direction of each change, not its size.

### Decisions

- **`Encoder` takes `word_noise`**, applied only while training, and the scenes run (`train_scenes.py`) trains with
  0.5. Its evaluation checks whether held-out words still loop after a full run.
- **No sampler rule**: it hides the dots without fixing the drawings.

## Scenes with two and three objects (2026-12-28)

### Setup

`drew_training/scenes/` builds drawings of several subjects from single doodles:

| Part | Value |
|---|---|
| Layouts | Left of, right of, above, below and next to (side by side, either order), each in two half-grid cells; two or three copies of one subject, three as a triangle |
| Boxes | 14 to 16 dots, placed at random in their cell; each doodle is refit from its raw strokes into its box |
| Order | The strokes are joined in the caption's order, so the first-named subject is drawn first; a scene over 128 tokens or 64 strokes is drawn again |
| Captions | Written fresh every time a scene is seen: 6 relation templates with 2 to 4 phrasings a relation, 4 count templates, plurals with 12 exceptions, and only countable names for counts |
| Held-out pictures | 5% of subject pairs on each axis (side by side, one above the other), and of subjects for each count, by a hash: never in training or validation |
| Vocabulary | `vocab_scenes`: `vocab_345` plus 92 plurals, 40,152 words |

`drew-data\scenes_prepare.py` wrote 5,000,000 training scenes (52.5 tokens a scene on average), 20,000 validation
scenes and 10,000 test scenes of held-out pictures, from 1,000 training, 200 validation and 200 test doodles of every
subject (the same parts as the single-subject split). Writing took 19 minutes.

`drew-data\train_scenes.py` trained from scratch with `train_345.py`'s model and settings, and:

- every batch of 128 holds 90 single-subject drawings and 38 scenes (30%);
- 3 epochs over the single-subject drawings, 402,498 steps, each scene seen 3.1 times;
- `word_noise` 0.5 (see the previous entry);
- validation on single subjects (the same batches and captions as `train_345.py`) and on scenes, the best checkpoint
  picked on the two weighted 90 to 38.

The run took 5 hours 9 minutes.

### Losses

Single subjects are compared at the same share of each run's schedule, since this run's schedule is 42% longer:

| Step | Training loss | Validation loss | Single subjects | Encoder run, same share | Scenes | Gradient norm |
|---|---|---|---|---|---|---|
| 2,500 | 4.269 | 4.233 | 4.438 | | 3.749 | 0.82 |
| 25,000 | 3.621 | 3.608 | 3.853 | 3.887 | 3.027 | 0.79 |
| 50,000 | 3.530 | 3.527 | 3.778 | 3.793 | 2.931 | 0.85 |
| 100,000 | 3.471 | 3.471 | 3.725 | 3.725 | 2.869 | 0.98 |
| 200,000 | 3.405 | 3.410 | 3.667 | 3.660 | 2.801 | 1.26 |
| 300,000 | 3.353 | 3.358 | 3.616 | 3.605 | 2.749 | 1.66 |
| 350,000 | 3.331 | 3.337 | 3.594 | 3.582 | 2.726 | 1.86 |
| **402,498** | 3.319 | **3.328** | **3.585** | 3.572 | **2.718** | 2.13 |

### Counts

`evaluate.py` on the last checkpoint (step 402,498), with the same judge, settings and seed as before:

| Drawings | Prompt accuracy | Encoder run | Diversity | Encoder run | Validity | Median tokens | Encoder run |
|---|---|---|---|---|---|---|---|
| Trained wordings (345 prompts) | 88.1% | 90.1% | 19.23 | 19.16 | 100.0% | 24 | 24 |
| Held-out words (95 prompts) | 33.2% | 28.0% | 22.06 | 23.29 | 100.0% | **48** | 127 |
| Real test doodles | 67.4% | | 25.62 | | 100.0% | 28 | |

Dot loops, with the previous entry's check (10 drawings of every trained name, 25 of every held-out word):

| Drawings | Accuracy | Median tokens | At the 128 limit | Runs of 8 or more | Encoder run: runs of 8 or more |
|---|---|---|---|---|---|
| Trained names | 88.4% | 24 | 4% | 5% | |
| Held-out words | 32.9% | 48 | 36% | 31% | 42% |

`scene_evaluate.py`, with 8 drawings a prompt. A drawing's strokes go to the cell whose center is nearest their
middle, each cell's strokes are refit to the grid and judged; "in place" means every subject is named in its own
cell, "swapped" that the two are named in each other's. The same split and judge on 2,000 real validation scenes give
the last two columns:

| Prompts | Both subjects in place | Swapped | Objects named right | Real scenes: in place | Real scenes: objects |
|---|---|---|---|---|---|
| Trained pictures, left/right/above/below (120) | 62.4% | 0.0% | 79.6% | 30.8% | 54.9% |
| Trained pictures, next to (40) | 69.4% | | 83.4% | 28.7% | 54.9% |
| Held-out pictures, left/right/above/below (120) | 63.1% | 0.0% | 78.3% | 30.8% | 54.9% |
| Held-out pictures, next to (40) | 64.1% | | 79.5% | 28.7% | 54.9% |
| Counts, every copy the subject (60) | 71.5% | | 83.4% | 26.2% | 56.1% |

The swap test (a pair passes when its subjects are in place more often than swapped, in both orders) passes for 57 of
60 trained pairs and 57 of 60 held-out pairs.

### Sheets

`runs\scene_eval_trainscenes_20261228-154445_20261228-205828\sheet.png`: 10 pairs in both orders, three drawings
each, and five counts. Every relation drawing puts its subjects in the captioned places, and swapping the words swaps
them (necklace and pear, grapes and shovel, sheep and circle, tent and snowman, and the rest). Two drawings miss: a
"hurricane below a palm tree" with no palm tree, and a "three crayons" with two crayons and a dot. Some pandas in
"three pandas" look like other animals' faces.

### Findings

- **The model learned the relations, not the pairs.** Held-out pictures, pairs it never saw in that arrangement, are
  in place as often as trained ones (63.1% against 62.4%), and no drawing of either kind is swapped.
- **The real scenes are no ceiling.** The model's scenes score twice the real ones (62% against 31% in place), as its
  single subjects beat real doodles (88% against 67%): it draws each subject's most typical doodle, which the judge
  knows best. The real-scene column shows that the split and refit work, not the most a model can reach.
- **Single subjects cost a little.** The single-subject loss ends 0.013 above the encoder run, and trained wordings
  lose 2 points (88.1% against 90.1%), the price of giving 30% of every batch to scenes.
- **Word noise halves the held-out drawings' length and helps their accuracy.** Held-out words rise from 28.0% to
  33.2%, and their median length falls from 127 tokens to 48. The loop is smaller, not gone: 31% of held-out drawings
  still have a run of 8 one-point strokes, against 42%.

### Decisions

- **The scenes model is kept**: the right subjects land in the right places, swapping the words swaps them, and the
  relations carry over to unseen pairs.
- **No object separator.** Splitting by cell is enough to judge scenes; the model keeps objects apart without one.
- **The dot loop stays open** for held-out words: a third of their drawings still loop.

## ONNX export (2026-12-30)

### Setup

`drew_training/export/` writes the scenes model (`trainscenes_20261228-154445`, step 402,498) as ONNX files for
onnxruntime, with `drew-data\export_model.py`:

| File | Inputs | Outputs |
|---|---|---|
| `encoder.onnx` | Word ids, padded with 0 | The prefix vectors and which slots are real |
| `decoder.onnx` | The prefix, its real slots and the drawing so far | The logits after every drawing token |
| `decoder_cached.onnx` | The prefix (24 slots on the first call, 0 after), its real slots, the new tokens and every layer's past keys and values (6 pairs, length 0 on the first call) | The logits after the new tokens, and every layer's keys and values so far |
| `vocab.txt` | | The 40,152 words, one per line, in the order of their rows in the GloVe table |

| Choice | Value |
|---|---|
| Exporter | `torch.onnx.export` with the TorchScript exporter (`dynamo=False`), opset 18. The newer exporter can't yet leave the cached decoder's batch and token dimensions open at sizes 0 and 1 |
| GloVe table | Inside `encoder.onnx` as 16-bit floats, which is how `vectors.npy` stores it, so nothing rounds |
| Open dimensions | Batch, word slots, tokens and past positions |
| Sizes | Each file records its own (layers, heads, width, prefix slots, token limit) in its metadata |
| 8-bit | onnxruntime's dynamic quantization of every `MatMul` weight to 8-bit integers; the lookup tables (GloVe, tokens, positions) stay as they are |

Parity runs 100 random prompts, from empty to all 24 words, then the drawings PyTorch samples from them (up to 127
tokens). Each decoder gets PyTorch's prefix, so its difference is its own; the cached decoder goes one token at a time.

The evaluation samples through onnxruntime on the CPU (`evaluate.py --onnx`), with the same judge, settings and seed.
The drawings differ from the PyTorch run's only because the random draws happen on the CPU rather than the GPU.

### Counts

Largest differences from PyTorch:

| Files | Encoder (prefix) | Decoder (logits) | Cached decoder, token by token (logits) | Same most likely token |
|---|---|---|---|---|
| Full | 6.6e-5 | 6.0e-5 | 5.0e-5 | 100.00% |
| 8-bit | 3.65 | 10.5 | 6.58 | 89.87% |

Sizes:

| Files | `encoder.onnx` | `decoder.onnx` | `decoder_cached.onnx` | The page's download (encoder, cached decoder, vocabulary) |
|---|---|---|---|---|
| Full | 13.8 MB | 20.3 MB | 20.2 MB | 34.4 MB |
| 8-bit | 9.3 MB | 6.1 MB | 6.0 MB | **15.6 MB** |

The 8-bit encoder is mostly the 16-bit GloVe table (7.7 MB). The vocabulary is 0.3 MB.

`evaluate.py`:

| Drawings | PyTorch (GPU) | Full ONNX | 8-bit ONNX | Median tokens: PyTorch, full, 8-bit |
|---|---|---|---|---|
| Trained wordings (345 prompts) | 88.1% | 88.2% | **87.5%** | 24, 24, 25 |
| Held-out words (95 prompts) | 33.2% | 32.8% | **33.4%** | 48, 48, 50 |

Every drawing is valid in all three. Speed on this machine's CPU, 20 drawings one at a time, each the prompt
and the empty prompt together, through `sample` with the cached decoder:

| Files | Threads | A token | A drawing | Tokens a drawing |
|---|---|---|---|---|
| Full | All | 0.99 ms | 38 ms | 39 |
| Full | One | 1.13 ms | 44 ms | 39 |
| 8-bit | All | 0.87 ms | 31 ms | 35 |
| 8-bit | One | 0.73 ms | 26 ms | 35 |

The times include the Python sampling loop.

### Findings

- **The full files are the model.** Every difference is under 1e-4, with and without the cache, at every prompt
  length, and the most likely token always matches.
- **8 bits move the logits a lot but not the drawings.** The most likely token changes at 1 step in 10, yet trained
  wordings lose 0.7 points against the full files (87.5% against 88.2%) and held-out words gain 0.6. Most likely the
  changed steps are those where several tokens were already close, and top-p sampling picks among them anyway.
- **Small and fast enough for a page.** 15.6 MB to download, half of it the GloVe table, and about 30 ms a drawing
  here, even on one thread. A phone several times slower still draws in well under a second.

### Decisions

- **The page gets the 8-bit `encoder.onnx` and `decoder_cached.onnx`, and `vocab.txt`**: within a point of the full
  model, and less than half its size.
- **`decoder.onnx` is only for checking**: the page always uses the cache.

## The model in the browser (2026-12-30)

### Setup

The page runs the 8-bit `encoder.onnx` and `decoder_cached.onnx` with onnxruntime-web 1.31.1 (WebAssembly, one
thread: GitHub Pages can't send the headers threads need), in a worker. The tokenizer, the grammar, the sampling loop
and the tokens-to-strokes decoding are written again in JavaScript (`frontend/src/lib/model/`). The loop adjusts the
logits in 64-bit floats in Python's order (guidance, grammar, temperature, top-p) and picks each token from a uniform
number by inverse CDF, the first token whose cumulative probability passes it.

`sample` takes that same path when it's given a function of uniform numbers instead of a torch generator (`pick`), so
both loops draw the same tokens from the same logits and numbers. `drew_training/export/cases.py` writes the cases
the page's tests share, with `drew-data\write_page_cases.py`:

| File | Holds | Size |
|---|---|---|
| `tokenizer.json` | 200 prompts (35 picked for Unicode, punctuation, spacing and length, 165 random vocabulary words) with Python's words and ids | 98 KB |
| `sampling.json` | 4 drawings from the real 8-bit files (3 with the page's settings, 1 with guidance 0, temperature 1, top-p 1), each step's logits rounded to 16 bits before the loop sees them, the uniform numbers and the tokens | 534 KB |

On the real files, `drew-data\page_check.py` draws 99 prompts through onnxruntime (70 single-subject captions, 25
two-subject scenes, and an empty, an unknown, a shouted and an over-long prompt), keeping each one's numbers, and
a local script draws them again with the page's code and onnxruntime-web (in Node).

### Counts

| Check | Result |
|---|---|
| Tokenizer cases: same words, same ids | 200 of 200 |
| Recorded drawings: same tokens | 4 of 4 |
| Real full-precision files: same tokens as Python | **99 of 99** |
| Real 8-bit files: same tokens as Python | 50 of 99 (the rest part ways 9 to 35 tokens in) |

The logits on the first 30 prompts' own tokens (1,068 steps, the prompt's and the empty prompt's rows):

| Compared | Mean difference | Largest | Same most likely token |
|---|---|---|---|
| Web full and native full | 2.2e-6 | 3.1e-5 | 100.00% |
| Web 8-bit and native 8-bit | 0.030 | 0.54 | 99.02% |
| Native 8-bit and native full | 0.253 | 1.85 | 75.05% |
| Web 8-bit and native full | 0.254 | 1.85 | 75.09% |

Speed, one thread, the page's 8-bit files:

| Where | A drawing | A token |
|---|---|---|
| Node (onnxruntime-web), 99 prompts | 63 ms | 1.58 ms |
| Headless Edge, built page, Enter to finished drawing (7 prompts) | 35 to 123 ms, about 70 | |
| Headless Edge, first drawing of a fresh visit (download, compile, open, draw; local server) | 964 ms | |
| Headless Edge, first drawing of a later visit (files from the cache) | 376 ms | |

The first point shows about 20 ms after Enter. DevTools' CPU throttling (4 and 6 times) barely changed the times, so
it doesn't seem to slow the worker and gives no phone estimate.

### Findings

- **The page's loop is Python's.** With the full files every drawing matches token for token, so the tokenizer, the
  grammar, the cache handling and the sampling math agree.
- **onnxruntime-web's 8-bit kernels round differently from native onnxruntime's.** Its 8-bit logits sit 0.03 from
  native 8-bit's on average, which turns about half the drawings onto another path somewhere along the way. They are
  no further from the full model than native 8-bit's (75.09% against 75.05% the same most likely token), so the
  8-bit evaluation (87.5% trained, 33.4% held-out) stands for the page.
- **Drawing is fast; loading is the wait.** About 70 ms a drawing on this machine, against nearly a second for the
  first drawing of a visit and 0.4 s once the files are cached, most of it compiling the WebAssembly and opening the
  sessions.

### Decisions

- **Same tokens only for the full files.** For the 8-bit files the check is how close the logits are, not the tokens.
- **The page starts loading the model on the first keystroke**, so typing a prompt hides most of the download.
- **The browser keeps the files** in Cache Storage under the model's version, and drops older versions' files.

## Release `model-v1` (2026-12-30)

### Setup

The GitHub Release `model-v1` holds the page's three files from `trainscenes_20261228-154445` (step 402,498). Its tag
points at `2a20ceb`, the last change to `training/` before that run, so the tag names the code that trained it.

| File | Bytes | SHA-256 |
|---|---|---|
| `encoder.onnx` (8-bit) | 9,723,138 | `e1baa2e1088bcf8465946d748033b7fd95e2d124db34710d232320e5964f0380` |
| `decoder_cached.onnx` (8-bit) | 6,317,728 | `5129271b4fba6b3f0a7b9760a9b3f6f479a4e5510305cceca63d8fe8da4683d7` |
| `vocab.txt` | 322,969 | `eda90240ff50752fcf5c45253ce212dce0eb6163e6820ee336640f1682bf8de9` |

`frontend/src/lib/model/release.json` pins the release: its name, its download URL and each file's SHA-256. The
deploy downloads the files into the page's `model/` folder before the build and checks them with
`sha256sum --check --strict`, so a missing or changed file stops the deploy. The page's model version is the release
name, so drawings are stored as `drew@model-v1` and the browser's cache is named after it.

`MODEL_CARD.md` describes the model: data, sizes, training settings, sampling, the evaluation and the known gaps.

### Checks

- The three files downloaded from the release match the hashes of the files exported from the run.
- The deploy's download step, run by hand against the release, passes, and refuses the files once one byte is added
  to `vocab.txt`.

### Decisions

- **A new model is a new release with new pins**, never a replaced file under the same name. The old release stays,
  so drawings stored under its label keep a source.
- **The release tag points at the training code, not at the commit that pins it.** The pins land later, in the
  commit that wires the page to the release.
