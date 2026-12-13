# IMDB Sentiment Classification

Binary sentiment classification of movie reviews using three neural architectures: a bidirectional GRU, a multi-kernel 1D CNN, and a Transformer encoder. The task is to predict negative (0) or positive (1) sentiment.

## Repository contents

- `train.py`: preprocessing, embeddings, architectures, training, hyperparameter search and evaluation.
- `predict.py`: inference with a saved checkpoint.
- `update_readmes.py`: regenerate model documentation using measured results.
- `run_on_colab.ipynb`: GPU workflow for external pretrained embeddings.
- `training_executed.ipynb`: original executed Google Colab notebook, including GPU confirmation and final test results; retained as experiment evidence. Use `run_on_colab.ipynb` for a fresh run.
- `models/cnn/`, `models/gru/`, `models/transformer/`: separate model READMEs, measured results (JSON) and trained checkpoints.
- `models/comparison.csv`: side-by-side test metrics from the same experiment.

## Dataset and preprocessing

The supplied IMDB Dataset CSV contains 50,000 reviews (25,000 positive and 25,000 negative). The pipeline decodes HTML entities, removes HTML markup, lowercases and tokenizes text, preserves negation words and contractions, removes duplicate normalized reviews, and excludes any normalized text with contradictory sentiment labels. It stratifies the unique reviews into 80% training, 10% validation and 10% test. The vocabulary and local embeddings are fitted only on training reviews. Long reviews retain their beginning and ending tokens; short ones are right-padded. Padding is masked during pooling and attention.

## Installation and running

Use Python 3.10–3.12 and a virtual environment. Put the original assignment ZIP or extracted CSV inside `data/` (not tracked by Git).

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py --data 'data/archive (2).zip' --embeddings glove-wiki-gigaword-100 --device auto
python update_readmes.py
```

## Completed experiment

The included checkpoints and results come from the full CUDA experiment, using externally pretrained 100-dimensional GloVe embeddings (`glove-wiki-gigaword-100`) downloaded through Gensim and fine-tuned during training. The vocabulary contains 30,000 tokens, with 94.44% embedding coverage among ordinary vocabulary terms. Reviews are limited to 200 tokens. After cleaning, 49,576 reviews remain: 39,660 training, 4,958 validation and 4,958 held-out test reviews. Each model uses two hyperparameter trials, up to 10 epochs each, with early stopping.

Internet access is required for the first embedding download. The command above reproduces the full workflow; it overwrites the results in `models/`. For GPU acceleration use a CUDA-enabled PyTorch environment. The optional `--quick --epochs 2` flags run a smaller smoke test, not the reported experiment.

## Optimization and tuning

All models use binary cross-entropy with logits, mini-batch AdamW and trainable embeddings. Two configurations are compared on validation F1; the test set is never used to select hyperparameters or epochs. The regularized configuration adds stronger dropout, nonzero decoupled weight decay, gradient norm clipping (1.0), cosine learning-rate decay and a larger hidden size. The code also implements early stopping after three non-improving validation epochs. These two trials are a small joint hyperparameter search, not a systematic ablation: improvements cannot be attributed to one technique alone.

| Hyperparameter | Baseline | Regularized |
|---|---:|---:|
| Hidden width | 64 | 96 |
| Dropout | 0.1 | 0.3 |
| Learning rate | 0.002 | 0.003 |
| Weight decay | 0 | 0.001 |
| Gradient clipping | No | 1.0 |
| LR schedule | Constant | Cosine |

Evaluation: accuracy, positive-class precision, recall, F1, ROC-AUC, binary cross-entropy and confusion matrix (`[[TN, FP], [FN, TP]]`). The highest validation-F1 checkpoint across the two trials is evaluated on the held-out test set. Seed 42 is used; hardware and software differences may affect reproducibility.

## Final held-out test results

| Model | Selected trial | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 1D CNN | Baseline | 90.44% | 90.41% | 90.55% | 90.48% | 0.9667 |
| Bidirectional GRU | Regularized | 90.54% | 87.57% | 94.57% | 90.94% | 0.9689 |
| Transformer | Baseline | 89.43% | 87.86% | 91.60% | 89.69% | 0.9593 |

The bidirectional GRU achieved the highest test accuracy, F1 and ROC-AUC. The regularized configuration improved validation F1 for the GRU, whereas the baseline was selected for the CNN and Transformer. These findings are limited to two joint configurations and one random seed. See each model's README and `results.json` for its architecture, trial histories and confusion matrix.

## Inference

```bash
python predict.py --checkpoint models/cnn/checkpoint.pt 'A fantastic movie with great acting.'
```

## References

- Mikolov et al. (2013), Efficient Estimation of Word Representations in Vector Space. https://arxiv.org/abs/1301.3781
- Cho et al. (2014), Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. https://arxiv.org/abs/1406.1078
- Kim (2014), Convolutional Neural Networks for Sentence Classification. https://arxiv.org/abs/1408.5882
- Vaswani et al. (2017), Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Loshchilov & Hutter (2019), Decoupled Weight Decay Regularization. https://arxiv.org/abs/1711.05101
- Pennington et al. (2014), GloVe: Global Vectors for Word Representation. https://nlp.stanford.edu/pubs/glove.pdf
