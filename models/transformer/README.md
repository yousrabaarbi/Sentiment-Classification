# Transformer Encoder

## Architecture

Embedding → linear projection → learned positional embeddings → one Transformer encoder layer (four attention heads, feed-forward width twice the hidden width) → layer normalization → masked mean pooling → dropout → linear output.

Self-attention relates tokens across the review; positional embeddings preserve ordering. The encoder is trained from scratch; only its word embeddings are pretrained. The output is a single logit. Binary cross-entropy with logits is used during training; a sigmoid and threshold of 0.5 are used for prediction.

## Experiment

- Embedding source: `glove-wiki-gigaword-100` (100 dimensions; trainable).
- Vocabulary: 30,000 tokens including padding and unknown tokens.
- Embedding coverage: 94.4% of ordinary vocabulary terms.
- Maximum length: 200 tokens.
- Training / validation / test: 39,660 / 4,958 / 4,958.
- Selected hidden width: 64; dropout: 0.1; learning rate: 0.002; weight decay: 0.0.
- Batch size: 64; device: cuda; random seed: 42.
- Trainable parameters: 3,052,929.

## Optimization and hyperparameter tuning

AdamW and binary cross-entropy are used for both trials. The regularized configuration uses stronger dropout, decoupled weight decay, gradient clipping and cosine scheduling. Checkpoints are selected by positive-class validation F1, not test performance. Early stopping is implemented with patience 3.

| Trial | Best validation F1 | Best epoch |
|---|---:|---:|
| baseline | 0.8894 | 2 |
| regularized | 0.8880 | 1 |

Selected trial: **baseline**, epoch 2.

## Measured held-out results

| Metric | Value |
|---|---:|
| Accuracy | 89.43% |
| Precision (positive) | 0.8786 |
| Recall (positive) | 0.9160 |
| F1 (positive) | 0.8969 |
| ROC-AUC | 0.9593 |
| Loss | 0.2636 |

Confusion matrix (rows: actual, columns: predicted):

| | Negative | Positive |
|---|---:|---:|
| Negative | 2155 | 315 |
| Positive | 209 | 2279 |

See `results.json` for all epoch-level metrics and hyperparameters. `checkpoint.pt` contains the selected trained model and vocabulary.

**Limitation:** Only two joint hyperparameter configurations and one random seed are evaluated. The experiment cannot isolate the effect of individual optimization techniques.
