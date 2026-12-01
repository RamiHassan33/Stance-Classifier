"""Repeated stratified learning curves on the development split.
Run: python3 src/learning_curve.py
Plots both training and validation Favg. Official test is not used.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from common import load_data, split_data, metric_row
from experiment_utils import build_model, output_dirs, transform_frames

FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
SEEDS = (11, 22, 33, 44, 55)


def main():
    train, val = split_data(load_data())
    yva = val.Stance.to_numpy()
    results_dir, figures_dir = output_dirs()
    rows = []
    # Keep a fixed model configuration. This curve is not hyperparameter selection.
    for fraction in FRACTIONS:
        for seed in SEEDS if fraction < 1.0 else (11,):
            if fraction < 1.0:
                small, _ = train_test_split(
                    train, train_size=fraction, random_state=seed,
                    stratify=train['Target'] + '|' + train['Stance'])
            else:
                small = train
            Xtr, Xva, _ = transform_frames(small, val, 'bow_unigrams')
            model = build_model('M1 Softmax', 0.01).fit(Xtr, small.Stance.to_numpy())
            train_score = metric_row('M1', small.Stance, model.predict(Xtr))
            val_score = metric_row('M1', yva, model.predict(Xva))
            rows.append({'fraction': fraction, 'seed': seed, 'n_train': len(small),
                         'train_favg': train_score['f_avg'], 'val_favg': val_score['f_avg'],
                         'val_accuracy': val_score['accuracy']})
            print(f'{fraction:.0%} | seed {seed} | n={len(small)} | val Favg={val_score["f_avg"]:.4f}')
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / 'learning_curve_trials.csv', index=False)
    summary = df.groupby('fraction', as_index=False).agg(
        n_train=('n_train', 'mean'),
        train_mean=('train_favg', 'mean'), train_std=('train_favg', 'std'),
        val_mean=('val_favg', 'mean'), val_std=('val_favg', 'std'),
        val_accuracy_mean=('val_accuracy', 'mean'))
    summary[['train_std', 'val_std']] = summary[['train_std', 'val_std']].fillna(0)
    summary.to_csv(results_dir / 'learning_curve_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = summary.n_train.to_numpy()
    for prefix, label in (('train', 'Training'), ('val', 'Validation')):
        mean = summary[f'{prefix}_mean'].to_numpy()
        std = summary[f'{prefix}_std'].to_numpy()
        ax.errorbar(x, mean, yerr=std, marker='o', capsize=3, label=label)
    ax.set_xlabel('Number of training examples')
    ax.set_ylabel('Favg')
    ax.set_title('Softmax learning curve (repeated stratified subsamples)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / 'learning_curve.png', dpi=180)
    plt.close(fig)
    print('\nSummary:\n', summary.to_string(index=False))
    print('\nSaved results/learning_curve_*.csv and figures/learning_curve.png')


if __name__ == '__main__':
    main()
