# Model card: Drew `model-v1`

Drew turns a short English prompt into a doodle on a 32×32 grid of dots. It draws the strokes one point at a time,
in the visitor's browser.

| | |
|---|---|
| Release | [`model-v1`](https://github.com/sagikan/drew/releases/tag/model-v1), tagged at the training code that made it (`2a20ceb`) |
| Runs in | The page, with ONNX Runtime Web (WebAssembly, one thread, in a worker) |
| Input | A prompt: lowercased, split into words at anything that isn't a letter or a digit, the first 24 words kept, words outside the vocabulary dropped |
| Output | A drawing: up to 64 strokes of up to 256 points, each point a dot from (0, 0) at the top left to (31, 31) |
| Language | English |

## Files

The page downloads three files, 15.6 MB in all. The deploy fetches them from the release and stops if any file's
SHA-256 differs from its pin in `frontend/src/lib/model/release.json`.

| File | Size | SHA-256 |
|---|---|---|
| `encoder.onnx` | 9.7 MB | `e1baa2e1088bcf8465946d748033b7fd95e2d124db34710d232320e5964f0380` |
| `decoder_cached.onnx` | 6.3 MB | `5129271b4fba6b3f0a7b9760a9b3f6f479a4e5510305cceca63d8fe8da4683d7` |
| `vocab.txt` | 0.3 MB | `eda90240ff50752fcf5c45253ce212dce0eb6163e6820ee336640f1682bf8de9` |

## Model

| Part | What it is |
|---|---|
| Text encoder | Frozen GloVe vectors (`glove.6B.100d`) for 40,152 words, projected to 256 wide, with a learned position for each of 24 word slots, then 2 transformer blocks with 8 heads. It gives one prefix vector per word, and an empty prompt gets a learned vector of its own |
| Drawing transformer | 6 transformer blocks, 256 wide, 8 heads, reading the prefix and the drawing so far. It predicts the next of 1,028 drawing tokens: `START`, `LIFT`, `END`, padding, and one token for each of the 1,024 dots. A drawing is at most 128 tokens |
| Parameters | 6.89 million trained (1.61 million in the encoder, 5.29 million in the transformer), plus 4.02 million frozen GloVe values |
| Precision | Trained in bfloat16 autocast. The released files are 8-bit: every matrix multiply's weights are quantized dynamically, while the GloVe, token and position tables stay at 16 and 32 bits |

## Sampling

Each step runs the prompt and an empty prompt together and combines their logits with classifier-free guidance at
2.0. The page then applies a grammar mask, so every drawing is well formed, and samples at temperature 0.6 with top-p
0.8. The page computes each step in 64-bit floats, in the same order as the Python sampler.

## Training data

- **Doodles:** [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) (simplified), all 345 subjects.
  Of 50.4 million doodles, 46.1 million were kept. Dropped: those the game didn't recognize (4.3 million), those over
  128 tokens (66,000) and those that broke the drawing limits after fitting (1,500). Each was scaled to the grid with a
  margin of 1 dot and simplified (Ramer–Douglas–Peucker at 0.75 dots).
- **Split:** each doodle goes to train, validation or test (95%, 2.5%, 2.5%) by a hash of its `key_id`, so a doodle
  never changes part. Training reads 35,000 doodles of each subject an epoch (12.1 million), for 3 epochs.
- **Captions:** written fresh each time a drawing is seen, from templates and 429 names for the 345 subjects. The names
  come from the Quick, Draw! labels, [WordNet](https://wordnet.princeton.edu/) and
  [GloVe](https://nlp.stanford.edu/projects/glove/) neighbors. 95 more words for 81 subjects are held out of every
  caption, to test words the model never trained on. 10% of captions are dropped to an empty prompt, which guidance
  needs. While training, each word's GloVe vector gets Gaussian noise at 0.5 of its size.
- **Scenes:** 5 million drawings of two or three objects ("a cat left of a tree", "three stars"), built from 1,000
  training doodles of each subject. They take 38 of every 128 drawings in a batch. Left of, right of, above, below and
  next to, plus counts of two and three. 5% of subject pairs on each axis, and of subjects for each count, are kept out
  of training.

## Training

| Setting | Value |
|---|---|
| Steps | 402,498, batches of 128 |
| Optimizer | AdamW, betas 0.9 and 0.95, weight decay 0.1 (not on biases, norms or tables), gradients clipped at 1.0 |
| Learning rate | Linear warmup over 1,000 steps to 3e-4, then cosine down to 3e-5 |
| Dropout | 0.1 |
| Seed | 0 |
| Hardware | One AMD Radeon RX 9070 XT (PyTorch 2.9.1 with ROCm 7.2), 5 hours 9 minutes |
| Kept checkpoint | The last one, with the lowest validation loss: 3.328 (single drawings and scenes, weighted 90 to 38) |

## Evaluation

A separate CNN judge names the subject of each drawing. On real test doodles it is right 67.4% of the time, against
0.29% by chance. Each prompt gets 50 drawings at the sampling settings above, from seed 0.

| Prompts | PyTorch | 8-bit files | Median tokens, 8-bit |
|---|---|---|---|
| Trained names, one per subject (345) | 88.1% | **87.5%** | 25 |
| Held-out words (95) | 33.2% | **33.4%** | 50 |
| Real test doodles (for reference) | 67.4% | | 28 |

Every drawing is valid. The model's drawings of trained names beat real doodles because it draws each subject's most
typical form. For the same reason they vary less: their diversity under the judge is 19.2, against 25.6 for real
doodles.

Scenes (8 drawings a prompt). Each object is judged in its own half of the grid. "In place" means every object was
named right, in the right place:

| Prompts | In place | Swapped | Objects named right |
|---|---|---|---|
| Trained pairs: left, right, above, below (120) | 62.4% | 0.0% | 79.6% |
| Held-out pairs: left, right, above, below (120) | 63.1% | 0.0% | 78.3% |
| Trained pairs: next to (40) | 69.4% | | 83.4% |
| Counts of two and three (60) | 71.5% | | 83.4% |

## Known gaps

- **Words it never trained on work a third of the time.** A held-out word is drawn as its subject 33% of the time.
  When GloVe puts another subject nearer the word ("pony" near roller skates, "football" near basketball), the model
  draws that subject or a mix.
- **Unfamiliar prompts can end in loops of dots.** 31% of drawings of held-out words have a run of 8 or more one-dot
  strokes, and 36% run to the 128-token limit. Real doodles almost never do this (0.1%).
- **Near-twin subjects get mixed up**: cup and mug, hurricane and tornado, bus and school bus. The judge mixes them up
  too, so the scores understate the model there.
- **Scenes are limited**: only the five relations and counts of two or three. Colors, sizes, actions and larger
  groups aren't understood. A third of scene drawings get at least one object wrong.
- **Prompts are mostly a list of words.** Words outside the 40,152-word vocabulary are dropped, prompts past 24
  words are cut, and anything not in English is lost.
- **The browser's 8-bit math differs slightly from native 8-bit math.** With the same random numbers, onnxruntime-web
  and native onnxruntime give the same drawing about half the time. The web logits are no further from the full model
  than native 8-bit's, so the scores above stand for the page.
- **It inherits Quick, Draw!'s conventions.** The doodles were made in a 20-second game by its players, and the model
  draws the way they did.

## Reproducing

1. **Code:** the `drew_training` package at the `model-v1` tag. Its tests run on the CPU (`pytest` in `training/`).
2. **Data:**
   - Quick, Draw!'s simplified `.ndjson` files
   - `glove.6B.100d.txt` from `glove.6B.zip`
   - WordNet 3.0 through NLTK
3. **Steps, in order** (the scripts that call the package for each step aren't in the repo):
   - fit and tokenize the doodles
   - write the split
   - write the vocabulary (the 40,000 most common GloVe words a prompt can produce, plus every caption word and
     plural)
   - write the scenes
   - train with the settings above
   - export to ONNX at opset 18 and quantize to 8 bits
4. **Expected result:** the run's validation loss ends near 3.33, with the evaluation within a point or two of the
   table above. Bit-for-bit equal weights aren't expected: GPU kernels aren't deterministic.

## Credits

- Doodles: [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, CC BY 4.0
- Word vectors: [GloVe](https://nlp.stanford.edu/projects/glove/) (Pennington, Socher and Manning, 2014), Public
  Domain Dedication and License
- Names: [WordNet](https://wordnet.princeton.edu/) 3.0, Princeton University, WordNet License
