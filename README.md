# MNIST Digit Recognizer

Draw a digit (0–9) with your mouse and a CNN ensemble predicts it.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501.

## Model
- Ensemble of 20 CNNs (8 multi-branch, 8 VGG-style, 4 pre-activation ResNet), averaged softmax outputs.
- Weights stored in float16 to fit GitHub's file limit (predictions identical to float32 on all 13,300 val/test images).
- Trained on a seed-42 split of the pooled 70k MNIST images: 56,700 train / 6,300 validation / 7,000 test.
- Augmentation: rotation ±10°, zoom ±10%, shift ±10%; elastic distortion on half the images for the 10 round-3 members. Label smoothing 0.05, Adam with warm-up + cosine decay, 45–50 epochs.

| | Errors | Accuracy |
|---|---|---|
| Validation (6,300) | 13 | 99.79% |
| Test (7,000) | 18 | 99.74% |

The ensemble was chosen on validation error by a rule fixed in advance; the test set was read only to report results (2 reads in total).

### Architectures

| Member | Params | Design |
|---|---|---|
| `branch` | 2,571,754 | Inception-style blocks: parallel 3×3 / 5×5 / 1×1 convs, each ReLU + BN, concatenated; 3 stages (32→64→128), 4×4 conv to 1×1, Dense 256 head |
| `resnet` | 679,882 | Pre-activation ResNet (BN→ReLU→conv): 5 blocks (32, 64↓, 64, 128↓, 128), 1×1 strided projection shortcuts, global average pooling |
| `vgg` | 346,442 | Two 3×3 conv+BN pairs per stage (32, 64), 4×4 valid conv to 4×4×128, flatten |

None of them uses max-pooling. Every 2× downsampling is a learned stride-2 convolution: 5×5 plus BN and dropout 0.4 in `branch` and `vgg`, and 3×3 in the ResNet.
`mnist_digit/models.py` rebuilds these graphs exactly, and `tests/test_models.py` loads the shipped weights into them and checks the outputs are identical.

### Validation diagnostics

`python -m mnist_digit.evaluate mnist_ensemble.keras --split val` on the shipped model:

| | Value |
|---|---|
| Errors | 13 / 6,300 (error-rate 95% Wilson interval 0.12%–0.35%) |
| Mean / best single-member errors | 20.65 / 13 |
| NLL | 0.052 |
| ECE (15 bins) | 0.045 |
| Mean confidence | 0.953 |

The ECE is underconfidence, not overconfidence: 6,133 of the 6,300 images sit in the top confidence bin with 100% accuracy at a mean confidence of 0.957. Label smoothing of 0.05 trains each member to put 0.955 on the true class, so the averaged probabilities stay near that ceiling.
Averaging cuts the mean member's 20.65 errors to 13. One member (`vgg_s4`) also scores 13 on its own, but picking it would be choosing on the same 6,300 images used to score it. The ensemble's error count is the more trustworthy of the two.

## Reproduce the model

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

On an RTX 5050 laptop GPU one epoch takes 9 s (vgg), 14 s (resnet) or 17 s (branch), so all 20 members take about 4 hours.
`scripts/train_all.sh` follows the recipe above. Seeds, TF version and kernels all affect training, so retrained members won't be bit-identical to the shipped ones.

What each step does:
- **`train`**: Adam with a linear warm-up (3 epochs) and cosine decay to 0, categorical cross-entropy with label smoothing 0.05, and seeded, deterministic ops (`enable_op_determinism`). It keeps the final-epoch weights, with no early stopping on validation, so the validation set is only used to select the ensemble. Each run writes `model.keras`, `val_probs.npy`, `history.csv` (including the learning rate) and `config.json`.
- **Elastic distortion** (Simard et al., 2003): a uniform random displacement field, smoothed by a Gaussian (σ = 4) and scaled (α = 34), with bilinear resampling. It is vectorised over the batch with SciPy and applied to a random half of each batch before the affine augmentation.
- **`ensemble`**: chooses members using only validation predictions. The rules are `all`; `top-k`; and `greedy`, which is Caruana et al. (2004) forward selection on validation NLL. It reports member diversity (oracle errors and pairwise error overlap) and exports float16 weights, then checks that no validation prediction changed.
- **`evaluate`**: reports accuracy with a Wilson interval, NLL, Brier score, ECE, a reliability diagram, a confusion matrix, an error gallery and per-member errors. Reading the test split needs `--confirm-test-read`, and every read is appended to `reports/test_reads.log`.

## Tests
```bash
pytest          # 32 tests: preprocessing, split, augmentation, metrics, architectures vs shipped weights, LR schedule
ruff check .
```
CI runs both on every push (`.github/workflows/ci.yml`).

## Files
- `app.py` — Streamlit app.
- `mnist_digit/preprocess.py` — drawn digits are cropped, scaled to 20 px, centred by centre of mass in 28×28 (the MNIST recipe), then normalised.
- `mnist_digit/data.py` — pooled 70k split, normalisation, elastic + affine augmentation, `tf.data` pipeline.
- `mnist_digit/models.py` — the three architectures and the averaging ensemble.
- `mnist_digit/train.py`, `ensemble.py`, `evaluate.py` — the command-line steps above.
- `mnist_ensemble.keras` — the ensemble model, input (28, 28, 1), output 10 probabilities.
- `preprocess.json` — mean/std used for normalisation (computed over all 70k images, as in the original experiments).
