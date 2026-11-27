# One-Shot Sign Language Recognition

Recognise a sign from **one example video**, without retraining.

A normal classifier must be retrained every time you add a new sign.
This project learns a **distance** between sign videos instead.
To add a new sign, you record it once and store its embedding.
A new video gets the label of the closest stored embedding.
In the literature this is one-shot learning with a Siamese network (metric learning).

The model works on **body and hand keypoints** from MediaPipe, not on raw pixels.
This makes it small and less sensitive to background, clothes and lighting.

College mini project.

## Results

> **TODO (fill in):** dataset (INCLUDE? which subset?), number of signs in train and in test,
> whether test signs are unseen during training, number of videos, one-shot test accuracy,
> and the best hyper-parameters from the sweeps.

No numbers are in this repository. Training logged metrics to a local MLflow server,
and those runs are not committed.

## How it works

```mermaid
flowchart LR
    V[Sign video] --> MP[MediaPipe Holistic<br/>258 values per frame]
    MP --> R[Resample to 60 frames]
    R --> N[Make relative to nose]
    N --> E[Transformer encoder<br/>shared weights]
    E --> Z[Embedding<br/>2048 values, length 1]
    Z --> NN{Closest stored<br/>embedding}
    G[(One stored embedding<br/>per known sign)] --> NN
    NN --> P[Predicted sign]
```

### 1. Data pipeline (with shapes)

| Step | Script | Shape | What happens |
|---|---|---|---|
| Video | | `T` frames | Folder layout: `<root>/<class_id>/<video>`; `class_id` is an integer |
| Keypoints | `extract_keypoint.py` | `(T, 258)` | MediaPipe Holistic per frame. Missing part = zeros |
| Fixed length | `preprocess.py` | `(60, 258)` | Long videos: keep frame 0 + the 59 frames with the most movement. Short videos: insert averaged frames at random places |
| Augment (optional) | `augment.py` | `(60, 258)` × 6 files | Original + time shift, mirror, left/right shift, scale (0.7–1.3 on x or y), ±7° rotation |
| Load | `dataloader.py` | `(60, 258)` | Subtract the nose position of frame 0 from all x, y, z values |

The 258 values of one frame:

| Part | Points | Values per point | Total |
|---|---|---|---|
| Pose | 33 | x, y, z, visibility | 132 |
| Left hand | 21 | x, y, z | 63 |
| Right hand | 21 | x, y, z | 63 |
| | | | **258** |

### 2. Model (`src/model.py`)

Shapes for one batch with the default sizes (`B` = batch size):

```
input                                   (B, 60, 258)
LayerNorm + Linear 258 -> 512           (B, 60, 512)
3 x transformer block                   (B, 60, 512)
    x = x + Dropout(SelfAttention(LayerNorm(x)))   4 heads
    x = x + Dropout(FeedForward(LayerNorm(x)))     512 -> 1024 -> 512
    x = GELU(Linear(x))                            512 -> 512
max over the 60 frames                  (B, 512)
MLP head: 2 x [LayerNorm, Linear, GELU, Dropout] + Linear
                                        (B, 2048)
divide each row by its length           (B, 2048)   every row has length 1
```

- About 16.7M parameters with the defaults.
- Both inputs of the Siamese pair go through the **same** encoder (shared weights).
- Because rows have length 1, a dot product of two embeddings is their cosine similarity.
- Widths are set with `--encoding-steps` (e.g. `512 512 512 512` = input projection + 3 blocks)
  and `--fcc` (e.g. `2048 2048` = head widths; the last value is the embedding size).

### 3. Training

**Batch.** Each training step builds `B` matching pairs (`src/dataloader.py`):

| Row | set1 | set2 |
|---|---|---|
| 0 | anchor video (class 7) | other video of class 7 |
| 1 | video of class 3 | other video of class 3 |
| 2 | video of class 12 | other video of class 12 |
| … | each row a different class | |

So row `i` of set1 matches row `i` of set2, and every other row is a wrong match.
One epoch uses every training file once as the anchor.

**Loss** (`src/loss.py`). Triplet loss with two negatives per anchor:
the hardest negative (most similar wrong match) and the mean negative.
It has the same form as the triplet loss in the deeplearning.ai NLP Specialization (Siamese networks lab).

Small example, `B = 3`, margin `0.25`. `scores[i][j]` = cosine similarity of set1 row `i` and set2 row `j`:

| | set2 row 0 | set2 row 1 | set2 row 2 | positive | hardest neg | mean neg | loss |
|---|---|---|---|---|---|---|---|
| set1 row 0 | **0.9** | 0.3 | 0.5 | 0.9 | 0.5 | 0.40 | 0 + 0 = 0 |
| set1 row 1 | 0.2 | **0.8** | 0.1 | 0.8 | 0.2 | 0.15 | 0 + 0 = 0 |
| set1 row 2 | 0.4 | 0.6 | **0.7** | 0.7 | 0.6 | 0.50 | 0.15 + 0.05 = 0.20 |

Each row: `max(0, margin - positive + hardest) + max(0, margin - positive + mean)`.
Final loss = mean of the rows = 0.20 / 3 ≈ 0.067.
Only row 2 adds to the loss: its wrong match (0.6) is too close to its right match (0.7).

**Optimizer.** Adam. Default learning rate 1e-6 (train_mlflow) or 1e-5 (train, sweeps).

**Evaluation** (`src/engine.py`), after every epoch:

1. Gallery: embed **one** reference video per class (the first file in sorted order).
2. Embed every video and predict the class of the most similar gallery entry.
3. Accuracy = correct / total.

Test accuracy uses the train gallery plus the test gallery, so the test task is
"pick the right sign among all known signs".

### 4. Hyper-parameter sweeps (MLflow)

| Script | What it searches | Runs |
|---|---|---|
| `sweep_one_at_a_time.py` | Greedy: encoder width {128, 256, 512} → encoder depth {2, 4, 6} → head width {512, 1024, 2048} → head depth {2, 4, 6}. Keeps the best value of each before moving on | 12 |
| `sweep_grid.py` | Batch size {16, 32} × learning rate {1e-5, 1e-6} × dropout {0.2, 0.3, 0.4, 0.5} | 16 |

Each run logs `train_loss`, `train_acc` and `test_acc` per epoch.
`sweep_grid.py` and `train_mlflow.py` also save the model each time test accuracy improves.

## How to run

Python 3.9–3.12 (MediaPipe has no wheels for newer versions).

```bash
pip install -r requirements.txt
cd src

# 1. Videos -> keypoints            data/videos/<class_id>/<video>.mp4
python extract_keypoint.py --src ../data/videos --dst ../data/keypoints

# 2. Same length for every sample (60 frames)
python preprocess.py --src ../data/keypoints --dst ../data/fixed --num-frames 60

# 3. Optional: augmented copies (train split only)
python augment.py --src ../data/fixed/train --dst ../data/fixed/train_augmented

# 4. Train
python train.py --train-data ../data/fixed/train --eval-data ../data/fixed/test --save-model model.pt

#    or with MLflow (start a server first: mlflow server --port 5000)
python train_mlflow.py --train-data ../data/fixed/train_augmented --eval-data ../data/fixed/test \
    --tracking-uri http://localhost:5000

# 5. Sweeps
python sweep_one_at_a_time.py --train-data ... --eval-data ... --tracking-uri http://localhost:5000
python sweep_grid.py          --train-data ... --eval-data ... --tracking-uri http://localhost:5000
```

Run `python <script>.py --help` for all options. `--device cpu` works without a GPU.

One-shot use of a trained model (keypoint files must already be preprocessed):

```python
from inference import SignLanguageModel

model = SignLanguageModel("models:/<model_id>")      # any MLflow model URI
model.add_new_sign("hello", "hello.npy")             # one example per sign
model.add_new_sign("thank_you", "thank_you.npy")
model.predict("query.npy")                           # -> ["hello"]
```

Requirements for the data:
- Class folder names must be integers.
- Every class needs at least 2 samples (training picks a second sample of the same class).
- Training batch size must be at most the number of training classes.

## Project structure

```
src/
  extract_keypoint.py     video -> (T, 258) keypoints with MediaPipe Holistic
  preprocess.py           (T, 258) -> (60, 258)
  augment.py              5 keypoint augmentations
  fileutils.py            walk a folder tree and write one .npy per file
  dataloader.py           datasets and the pair-batch sampler
  model.py                transformer Siamese encoder
  loss.py                 triplet loss (hardest + mean negative)
  metrics.py              nearest-neighbour prediction, accuracy, confusion matrix
  engine.py               shared train / evaluate loop and config
  train.py                one run, saves confusion-matrix plots
  train_mlflow.py         one run, logged to MLflow
  sweep_one_at_a_time.py  greedy architecture sweep
  sweep_grid.py           batch size x lr x dropout grid
  inference.py            add a sign from one example, predict
```

## Limitations

These are known from reading the code. They are not fixed here, so that the method stays the one that was run.

- **Frame order is not used.** There is no positional encoding by default and the encoder
  ends with a max over frames. So the model sees a video as a *set* of frames:
  shuffling the frames gives exactly the same embedding (checked with random weights).
  A sign and the same sign played backwards look identical. `--use-positional-encoding` turns order on, but was not used in the original runs.
- **The reference video is also scored.** In evaluation, the one reference video per class
  is also in the query set, and it always matches itself. This raises accuracy, most when a class
  has few videos (with 3 videos per class, at least 1 in 3 is correct for free).
- **Augmented copies can be positives.** With augmented data, the "other sample of the same class"
  can be an augmented copy of the anchor itself, which is an easy pair.
- **Mirror flip does not swap hands.** `flip` mirrors x but keeps the left-hand values in the
  left-hand slot. Shift, scale, flip and rotation are also applied to the zeros of a
  missing hand, so a missing hand no longer reads as zeros.
- **Rotation is around the image corner** (0, 0), not the body or image centre.
- **Frame reduction** picks frames by the largest *signed* change, not the absolute change.
- **Inference needs preprocessed keypoints.** `inference.py` does not run MediaPipe itself.
- No fixed random seed; no separate validation split (the best model is chosen on the test split).

## Credits

- Keypoints: [MediaPipe Holistic](https://github.com/google/mediapipe).
- Triplet loss form: deeplearning.ai NLP Specialization, Siamese networks lab.
