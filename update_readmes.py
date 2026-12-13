"""Refresh the per-model READMEs from the measured results JSON files."""
import argparse
import json
from pathlib import Path

ARCHITECTURES = {
    'cnn': ('1D Convolutional Neural Network', 'Embedding → three parallel 1D convolutions (kernels 3, 5, 7) → ReLU → masked global max pooling → concatenation → dropout → linear output.', 'Convolutions learn local phrases and negation patterns. Each branch has the selected hidden width as its number of filters.'),
    'gru': ('Bidirectional Gated Recurrent Unit', 'Embedding → packed bidirectional GRU → masked mean and max pooling → concatenation → dropout → linear output.', 'The reset and update gates control information flow. Forward and backward states capture context from both directions. Packing prevents padded tokens from affecting the recurrence.'),
    'transformer': ('Transformer Encoder', 'Embedding → linear projection → learned positional embeddings → one Transformer encoder layer (four attention heads, feed-forward width twice the hidden width) → layer normalization → masked mean pooling → dropout → linear output.', 'Self-attention relates tokens across the review; positional embeddings preserve ordering. The encoder is trained from scratch; only its word embeddings are pretrained.')
}

def update(root):
    for kind,(title,arch,why) in ARCHITECTURES.items():
        folder=root/kind; path=folder/'results.json'
        if not path.exists(): continue
        r=json.loads(path.read_text()); e=r['experiment']; c=r['selected_config']; t=r['test']; cm=t['confusion_matrix']
        txt=f'''# {title}\n\n## Architecture\n\n{arch}\n\n{why} The output is a single logit. Binary cross-entropy with logits is used during training; a sigmoid and threshold of 0.5 are used for prediction.\n\n## Experiment\n\n- Embedding source: `{e['embedding_source']}` ({e['embedding_dimension']} dimensions; trainable).\n- Vocabulary: {e['vocab_size']:,} tokens including padding and unknown tokens.\n- Embedding coverage: {e['embedding_coverage']:.1%} of ordinary vocabulary terms.\n- Maximum length: {e['max_length']} tokens.\n- Training / validation / test: {e['split_sizes']['train']:,} / {e['split_sizes']['validation']:,} / {e['split_sizes']['test']:,}.\n- Selected hidden width: {c['hidden']}; dropout: {c['dropout']}; learning rate: {c['lr']}; weight decay: {c['weight_decay']}.\n- Batch size: {e['batch_size']}; device: {e['device']}; random seed: {e['seed']}.\n- Trainable parameters: {r['trainable_parameters']:,}.\n\n## Optimization and hyperparameter tuning\n\nAdamW and binary cross-entropy are used for both trials. The regularized configuration uses stronger dropout, decoupled weight decay, gradient clipping and cosine scheduling. Checkpoints are selected by positive-class validation F1, not test performance. Early stopping is implemented with patience 3.\n\n| Trial | Best validation F1 | Best epoch |\n|---|---:|---:|\n'''
        for trial in r['trials']: txt+=f"| {trial['config']['name']} | {trial['best_validation_f1']:.4f} | {trial['best_epoch']} |\n"
        txt+=f'''\nSelected trial: **{c['name']}**, epoch {c['epoch']}.\n\n## Measured held-out results\n\n| Metric | Value |\n|---|---:|\n| Accuracy | {t['accuracy']:.2%} |\n| Precision (positive) | {t['precision']:.4f} |\n| Recall (positive) | {t['recall']:.4f} |\n| F1 (positive) | {t['f1']:.4f} |\n| ROC-AUC | {t['roc_auc']:.4f} |\n| Loss | {t['loss']:.4f} |\n\nConfusion matrix (rows: actual, columns: predicted):\n\n| | Negative | Positive |\n|---|---:|---:|\n| Negative | {cm[0][0]} | {cm[0][1]} |\n| Positive | {cm[1][0]} | {cm[1][1]} |\n\nSee `results.json` for all epoch-level metrics and hyperparameters. `checkpoint.pt` contains the selected trained model and vocabulary.\n\n'''
        if e['quick']: txt+='**Limitation:** This is a small CPU pilot, not a full-dataset benchmark. It uses Word2Vec pretrained locally on training reviews if the embedding source is `local-word2vec`. Longer sequences, more training data, external embeddings and additional tuning may improve performance, but no improvement is guaranteed.\n'
        else: txt+='**Limitation:** Only two joint hyperparameter configurations and one random seed are evaluated. The experiment cannot isolate the effect of individual optimization techniques.\n'
        (folder/'README.md').write_text(txt)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'models'); update(p.parse_args().output)
