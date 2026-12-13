# Bidirectional Gated Recurrent Unit

## Architecture

Embedding → packed bidirectional GRU → masked mean and max pooling → concatenation → dropout → linear output.

The reset and update gates control information flow. Forward and backward states capture context from both directions. Packing prevents padded tokens from affecting the recurrence. The output is a single logit. Binary cross-entropy with logits is used during training; a sigmoid and threshold of 0.5 are used for prediction.

## Experiment

- Embedding source: `glove-wiki-gigaword-100` (100 dimensions; trainable).
- Vocabulary: 30,000 tokens including padding and unknown tokens.
- Embedding coverage: 94.4% of ordinary vocabulary terms.
- Maximum length: 200 tokens.
- Training / validation / test: 39,660 / 4,958 / 4,958.
- Selected hidden width: 96; dropout: 0.3; learning rate: 0.003; weight decay: 0.001.
- Batch size: 64; device: cuda; random seed: 42.
- Trainable parameters: 3,114,433.

## Optimization and hyperparameter tuning

AdamW and binary cross-entropy are used for both trials. The regularized configuration uses stronger dropout, decoupled weight decay, gradient clipping and cosine scheduling. Checkpoints are selected by positive-class validation F1, not test performance. Early stopping is implemented with patience 3.

| Trial | Best validation F1 | Best epoch |
|---|---:|---:|
| baseline | 0.9009 | 1 |
| regularized | 0.9095 | 1 |

Selected trial: **regularized**, epoch 1.

## Measured held-out results

| Metric | Value |
|---|---:|
| Accuracy | 90.54% |
| Precision (positive) | 0.8757 |
| Recall (positive) | 0.9457 |
| F1 (positive) | 0.9094 |
| ROC-AUC | 0.9689 |
| Loss | 0.2357 |

Confusion matrix (rows: actual, columns: predicted):

| | Negative | Positive |
|---|---:|---:|
| Negative | 2136 | 334 |
| Positive | 135 | 2353 |

See `results.json` for all epoch-level metrics and hyperparameters. `checkpoint.pt` contains the selected trained model and vocabulary.

**Limitation:** Only two joint hyperparameter configurations and one random seed are evaluated. The experiment cannot isolate the effect of individual optimization techniques.
