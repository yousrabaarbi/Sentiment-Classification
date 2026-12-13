# 1D Convolutional Neural Network

## Architecture

Embedding → three parallel 1D convolutions (kernels 3, 5, 7) → ReLU → masked global max pooling → concatenation → dropout → linear output.

Convolutions learn local phrases and negation patterns. Each branch has the selected hidden width as its number of filters. The output is a single logit. Binary cross-entropy with logits is used during training; a sigmoid and threshold of 0.5 are used for prediction.

## Experiment

- Embedding source: `glove-wiki-gigaword-100` (100 dimensions; trainable).
- Vocabulary: 30,000 tokens including padding and unknown tokens.
- Embedding coverage: 94.4% of ordinary vocabulary terms.
- Maximum length: 200 tokens.
- Training / validation / test: 39,660 / 4,958 / 4,958.
- Selected hidden width: 64; dropout: 0.1; learning rate: 0.002; weight decay: 0.0.
- Batch size: 64; device: cuda; random seed: 42.
- Trainable parameters: 3,096,385.

## Optimization and hyperparameter tuning

AdamW and binary cross-entropy are used for both trials. The regularized configuration uses stronger dropout, decoupled weight decay, gradient clipping and cosine scheduling. Checkpoints are selected by positive-class validation F1, not test performance. Early stopping is implemented with patience 3.

| Trial | Best validation F1 | Best epoch |
|---|---:|---:|
| baseline | 0.8983 | 2 |
| regularized | 0.8912 | 1 |

Selected trial: **baseline**, epoch 2.

## Measured held-out results

| Metric | Value |
|---|---:|
| Accuracy | 90.44% |
| Precision (positive) | 0.9041 |
| Recall (positive) | 0.9055 |
| F1 (positive) | 0.9048 |
| ROC-AUC | 0.9667 |
| Loss | 0.2362 |

Confusion matrix (rows: actual, columns: predicted):

| | Negative | Positive |
|---|---:|---:|
| Negative | 2231 | 239 |
| Positive | 235 | 2253 |

See `results.json` for all epoch-level metrics and hyperparameters. `checkpoint.pt` contains the selected trained model and vocabulary.

**Limitation:** Only two joint hyperparameter configurations and one random seed are evaluated. The experiment cannot isolate the effect of individual optimization techniques.
