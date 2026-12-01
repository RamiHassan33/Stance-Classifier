"""Validation-only parameter tuning and model selection.
Run: python3 src/tune_models.py
Writes results/selected_model.json. Never consults the official test set.
"""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import load_data, split_data, metric_row
from experiment_utils import build_model, output_dirs, transform_frames

# A modest, predetermined search; M0 is not tuned.
GRIDS = {
    'M1 Softmax': [0.0, 0.0001, 0.001, 0.01, 0.1],  # L2 coefficient lambda
    'M2 Naive Bayes': [0.1, 0.5, 1.0, 5.0],         # alpha smoothing
    'M3 Linear SVM': [0.001, 0.01, 0.1, 1.0, 10.0], # C (inverse regularization)
}
FEATURES = ('bow_unigrams', 'bow_bigrams', 'tfidf_unigrams', 'tfidf_bigrams')


def main():
    train, val = split_data(load_data())
    ytr, yva = train.Stance.to_numpy(), val.Stance.to_numpy()
    out, figures = output_dirs()
    records = []
    for feature in FEATURES:
        Xtr, Xva, _ = transform_frames(train, val, feature)
        for model_name, parameters in GRIDS.items():
            for value in parameters:
                model = build_model(model_name, value).fit(Xtr, ytr)
                tr = metric_row(model_name, ytr, model.predict(Xtr))
                va = metric_row(model_name, yva, model.predict(Xva))
                records.append({'model': model_name, 'feature': feature, 'parameter': value,
                                'train_favg': tr['f_avg'], 'val_favg': va['f_avg'],
                                'val_accuracy': va['accuracy']})
    df = pd.DataFrame(records).sort_values('val_favg', ascending=False, kind='stable')
    df.to_csv(out / 'tuning_results.csv', index=False)
    best = df.iloc[0]
    selected = {'model': str(best['model']), 'feature': str(best['feature']),
                'parameter': float(best['parameter']),
                'selection_metric': 'validation Favg',
                'validation_favg': float(best['val_favg'])}
    with (out / 'selected_model.json').open('w', encoding='utf-8') as fh:
        json.dump(selected, fh, indent=2)
    print('\nTop validation configurations:\n', df.head(12).to_string(index=False))
    print('\nSELECTED CONFIGURATION:\n', json.dumps(selected, indent=2))
    print('\nWarning: this is selected on a single validation split; avoid overinterpreting tiny differences.')

    best_by_model = df.groupby('model', as_index=False)['val_favg'].max()
    ax = best_by_model.plot.bar(x='model', y='val_favg', legend=False, figsize=(8, 4), ylim=(0, 1))
    ax.set_ylabel('Best validation Favg')
    ax.set_xlabel('Algorithm')
    ax.set_title('Best validation configurations (not test scores)')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(figures / 'tuned_model_comparison.png', dpi=180)
    plt.close()
    print('\nSaved tuning_results.csv, selected_model.json, tuned_model_comparison.png')


if __name__ == '__main__':
    main()
