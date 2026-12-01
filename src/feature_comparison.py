"""Controlled unigram/bigram and count/TF-IDF ablation across algorithms.
Run: python3 src/feature_comparison.py
"""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_data, split_data, metric_row
from experiment_utils import MODELS, build_model, transform_frames, output_dirs

FEATURES = ('bow_unigrams', 'bow_bigrams', 'tfidf_unigrams', 'tfidf_bigrams')


def main():
    train, val = split_data(load_data())
    ytr, yva = train.Stance.to_numpy(), val.Stance.to_numpy()
    out, figures = output_dirs()
    rows = []
    for feature in FEATURES:
        Xtr, Xva, vec = transform_frames(train, val, feature)
        for model_name in MODELS:
            model = build_model(model_name).fit(Xtr, ytr)
            train_res = metric_row(model_name, ytr, model.predict(Xtr))
            val_res = metric_row(model_name, yva, model.predict(Xva))
            rows.append({'model': model_name, 'features': feature,
                         'vocab_size': len(vec.vocabulary_),
                         'train_favg': train_res['f_avg'], 'val_favg': val_res['f_avg'],
                         'train_accuracy': train_res['accuracy'],
                         'val_accuracy': val_res['accuracy']})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'feature_comparison.csv', index=False)
    pivot = df.pivot(index='features', columns='model', values='val_favg')
    ax = pivot.plot.bar(figsize=(11, 5), ylim=(0, 1))
    ax.set_ylabel('Validation Favg')
    ax.set_xlabel('Feature representation')
    ax.set_title('Feature ablation across models')
    ax.legend(fontsize=8)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(figures / 'feature_comparison.png', dpi=180)
    plt.close()
    print(df.to_string(index=False))
    print('\nSaved results/feature_comparison.csv and figures/feature_comparison.png')


if __name__ == '__main__':
    main()
