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
