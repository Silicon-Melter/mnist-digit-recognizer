# MNIST Digit Recognizer

Draw a digit (0–9) with your mouse and a CNN ensemble predicts it.

| | Errors | Accuracy |
|---|---|---|
| Validation (6,300) | 13 | 99.79% |
| Test (7,000) | 18 | 99.74% |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501.

---

## Method report

### 1. Task and data

The task is to classify a 28×28 greyscale handwritten digit into one of 10 classes. In the app, the input is a drawing on a 420×420 canvas, not a scanned digit.

The 60,000 training and 10,000 test images of MNIST are pooled into 70,000 and split once, with seed 42:

| Split | Images | Used for |
|---|---|---|
| Train | 56,700 | fitting weights |
| Validation | 6,300 | choosing members and ensemble; all diagnostics in this report |
| Test | 7,000 | the final number only, read twice in total |

The pool is shuffled with `RandomState(42)` and the last 10% becomes the test set. `train_test_split(test_size=6300, random_state=42)` then splits the rest into train and validation. Because of the pooling, 13.5% of the test set comes from the original MNIST test file and the rest from the original training file. Pixels are scaled to [0, 1] and standardised with the global mean 0.1310 and standard deviation 0.3085, which are saved in `preprocess.json`.

### 2. Input preprocessing in the app

MNIST digits were normalised in a particular way: the digit is scaled so its longest side fits a 20×20 box, keeping the aspect ratio. It is then placed in a 28×28 frame with its centre of mass at the centre. A drawing that skips these steps looks unlike the training data: too thick, off-centre or the wrong size. `mnist_digit/preprocess.py` applies the same steps to the canvas:

1. take the brightest RGB channel, and treat a canvas with fewer than 20 ink pixels as empty;
2. crop to the ink's bounding box;
3. resize so the longest side is 20 px (Lanczos);
4. paste into a 28×28 frame and shift so the centre of mass is at (14, 14);
5. standardise with the training mean and standard deviation.

The brush width (27 px on 420 px) was chosen so that strokes end up about as thick as MNIST strokes after the resize.

### 3. Architectures

Three CNN families of deliberately different design, so that their errors are less correlated:

| Family | Params | Design |
|---|---|---|
| `branch` | 2,571,754 | Inception-style blocks: parallel 3×3, 5×5 and 1×1 convs, each followed by ReLU and BN, then concatenated. 3 stages (32→64→128 filters), a 4×4 conv down to 1×1×256, then a Dense 256 head |
| `vgg` | 346,442 | Two 3×3 conv+BN layers per stage (32, 64 filters), a 4×4 valid conv to 4×4×128, then flatten and softmax |
| `resnet` | 679,882 | Pre-activation ResNet (He et al., 2016), where each block is BN→ReLU→conv twice. 5 blocks (32, 64↓, 64, 128↓, 128), 1×1 strided projection shortcuts, global average pooling |

None of them uses max-pooling. Every 2× downsampling is a learned stride-2 convolution: 5×5 plus BN and dropout 0.4 in `branch` and `vgg`, and 3×3 in the ResNet. A learned downsampler can keep stroke-position detail that pooling throws away. Dropout is 0.3–0.4 before the classifier.

The code in `mnist_digit/models.py` rebuilds these graphs layer for layer. `tests/test_models.py` loads the shipped weights into them and asserts identical outputs.

### 4. Training

| Setting | Value | Why |
|---|---|---|
| Optimiser | Adam, peak LR 1e-3, batch 128 | |
| LR schedule | linear warm-up for 3 epochs, then cosine decay to 0 | warm-up avoids large early steps while Adam's moment estimates and BN statistics settle; the cosine tail anneals into a flat minimum without hand-tuned drops |
| Loss | cross-entropy with label smoothing 0.05 | discourages the over-confident logits that make members agree on wrong answers |
| Epochs | 45–50 | |
| Weights kept | final epoch, no early stopping | validation is reserved for choosing the ensemble |
| Reproducibility | `set_random_seed` + `enable_op_determinism` | same seed gives the same member |

**Augmentation**, applied on the fly to every training batch:
- *Affine*: rotation ±10°, zoom ±10%, shift ±10%, with the background value used as fill.
- *Elastic distortion* (Simard, Steinkraus & Platt, 2003), used for the 10 round-3 members. It is applied to a random half of each batch, before the affine step. A uniform random displacement field in [−1, 1] is smoothed with a Gaussian (σ = 4 px), scaled by α = 34 and used to resample the image bilinearly. This imitates the uneven wobble of real handwriting, which an affine transform cannot produce. The implementation is vectorised over the batch in SciPy.

The 20 members come from two rounds:

| Round | Members | Augmentation |
|---|---|---|
| 1 | `branch` and `vgg`, seeds 1–5 (10 members) | affine |
| 3 | `branch` and `vgg`, seeds 11–13; `resnet`, seeds 11–14 (10 members) | affine + elastic on half of each batch |

### 5. Ensembling

The prediction is the unweighted mean of the 20 members' softmax outputs. Averaging works because the members make different mistakes. On validation:

| | Errors |
|---|---|
| Mean single member | 20.65 |
| Best single member (`vgg_s4`) | 13 |
| Ensemble of 20 | 13 |

The best single member also scores 13, but that member was chosen by looking at the same 6,300 images it is scored on, so 13 is an optimistic estimate of its real error rate. The ensemble's 13 involves no such per-member selection, so it is the more trustworthy figure.

The membership rule was fixed in advance and used only validation predictions. `mnist_digit/ensemble.py` implements three rules:
- `all`: keep every member;
- `top-k`: keep the k members with the fewest validation errors;
- `greedy`: Caruana et al. (2004) forward selection, which keeps adding the member that most lowers the ensemble's validation NLL.

It also reports how diverse the chosen members are: how many images every member gets wrong, and how much their error sets overlap.

**float16 export.** The 26 M parameters are stored as float16, giving a 48 MB file under GitHub's 100 MB limit, and Keras casts them back to float32 on load. The export checks that no prediction changes. On the shipped model, predictions are identical on all 13,300 validation and test images.

### 6. Evaluation protocol

- Every choice, from architecture and augmentation to epochs and ensemble membership, was made on validation.
- The test set was read twice, only to report the result. `evaluate.py` enforces this: a test read needs `--confirm-test-read` and is appended to `reports/test_reads.log`.
- With only 13–18 errors, a difference of a few errors is within noise, so error rates are reported with a 95% Wilson interval. For the test set, 18 / 7,000 gives a 0.26% error rate with a 95% CI of 0.16%–0.41%.

### 7. Results and analysis (validation)

| Metric | Value |
|---|---|
| Errors | 13 / 6,300 (99.79%), error rate 95% CI 0.12%–0.35% |
| NLL | 0.052 |
| Brier score | 0.0060 |
| ECE (15 bins) | 0.045 |
| Mean confidence | 0.953, or 0.630 on the misclassified images |

**Calibration.** The model is *under*confident.

<img src="docs/figures/reliability.png" width="380" align="right">

- 6,133 of the 6,300 images land in the top confidence bin, where accuracy is 100% but mean confidence is only 0.957.
- This is a direct effect of label smoothing 0.05, which trains each member to put 0.955 on the true class. Averaging 20 such members keeps the output near that ceiling.
- The ECE of 0.045 is therefore almost entirely this cap. It is not overconfidence, which is the more dangerous kind.
- For the app this is harmless: the predicted digit is the same, and a low score (below 60%, where the app asks the user to redraw) still marks a genuinely uncertain drawing.
- Temperature scaling fitted on validation would remove the cap if calibrated probabilities were needed.

<br clear="right">

**Errors.**

<img src="docs/figures/confusion.png" width="380" align="right">

- The 13 errors spread over 13 *different* (true, predicted) pairs, and no confusion happens twice. There is no systematic weakness, such as 4↔9 or 7↔1, left to fix with targeted augmentation.
- The model is unsure about what it gets wrong: mean confidence on errors is 0.63 against 0.95 overall, and 9 of the 13 errors have confidence below 0.70.
- Several misclassified images are ambiguous even to a person (below): a 4 written as a single curved stroke, a 1 drawn as a thick slab, and a 3 that closes into a loop.

<br clear="right">

![Misclassified validation images: true → predicted (confidence)](docs/figures/errors.png)

### 8. Limitations

- The normalisation mean and standard deviation were computed over all 70k images, test set included. These are two global scalars, so the effect is negligible, but strictly they should come from the training split alone.
- Elastic distortion and the third architecture were only added in round 3, so their separate contributions aren't isolated. There is no ablation comparing affine-only and elastic members of the same family.
- Validation (13 errors) and test (18 errors) agree within their confidence intervals. Still, 6,300 images cannot reliably separate methods that differ by a few errors.
- Drawn digits are not MNIST digits. The preprocessing narrows that gap, but the app's real-world accuracy on mouse-drawn input has not been measured.

---

## Reproduce

```bash
pip install -r requirements-dev.txt
bash scripts/train_all.sh          # 20 members -> runs/, then ensemble + validation report
```

or step by step:

```bash
python -m mnist_digit.train --arch vgg --seed 1 --out runs/
python -m mnist_digit.train --arch resnet --seed 11 --elastic 0.5 --out runs/
python -m mnist_digit.ensemble runs/ --rule all            # or: greedy, top-k --k 10
python -m mnist_digit.evaluate mnist_ensemble.keras --split val
python -m mnist_digit.evaluate mnist_ensemble.keras --split test --confirm-test-read   # once, at the end
```

On an RTX 5050 laptop GPU one epoch takes 9 s (vgg), 14 s (resnet) or 17 s (branch), so all 20 members take about 4 hours. Seeds, TF version and GPU kernels all affect training, so retrained members won't be bit-identical to the shipped ones.

Each training run writes `runs/<arch>_s<seed>/` containing `model.keras`, `val_probs.npy`, `history.csv` (including the learning rate) and `config.json`. `evaluate` writes `reports/<split>/` containing `metrics.json`, `confusion.png`, `reliability.png` and `errors.png`.

## Tests
```bash
pytest          # 32 tests: preprocessing, split, augmentation, metrics, architectures vs shipped weights, LR schedule
ruff check .
```
CI runs both on every push (`.github/workflows/ci.yml`).

## Files
- `app.py`: the Streamlit app.
- `mnist_digit/preprocess.py`: turns a canvas into MNIST-style input (§2).
- `mnist_digit/data.py`: the pooled split, normalisation, elastic and affine augmentation, and the `tf.data` pipeline (§1, §4).
- `mnist_digit/models.py`: the three architectures and the averaging ensemble (§3, §5).
- `mnist_digit/train.py`, `ensemble.py`, `evaluate.py`: the command-line steps (§4–§7).
- `mnist_ensemble.keras`: the ensemble. Input (28, 28, 1), output 10 probabilities.
- `preprocess.json`: the normalisation mean and standard deviation.
- `docs/figures/`: the validation figures used in this report.
