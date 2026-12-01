"""Per-target results, confusion matrices and actual validation examples.
Run: python3 src/error_analysis.py
Outputs are written to results/ and figures/.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score

from common import CLASSES, load_data, split_data, metric_row
from experiment_utils import MODELS, build_model, output_dirs, transform_frames


def main():
    train, val = split_data(load_data())
    Xtr, Xva, _ = transform_frames(train, val)
    ytr, yva = train.Stance.to_numpy(), val.Stance.to_numpy()
    results_dir, figures_dir = output_dirs()
    per_topic, examples, confusions = [], [], []

    for name in MODELS:
        model = build_model(name).fit(Xtr, ytr)
        pred = model.predict(Xva)
        confusions.append(confusion_matrix(yva, pred, labels=CLASSES))
        for topic in sorted(val.Target.unique()):
            mask = val.Target.to_numpy() == topic
            scores = metric_row(name, yva[mask], pred[mask])
            per_topic.append({'model': name, 'target': topic, 'n': int(mask.sum()),
                              'f_avg': scores['f_avg'], 'accuracy': scores['accuracy']})
        # Save every validation prediction, allowing real examples to be selected later.
        for i, (_, record) in enumerate(val.iterrows()):
            examples.append({'model': name, 'id': record.get('ID', ''),
                             'target': record.Target, 'tweet': record.Tweet,
                             'true_stance': yva[i], 'predicted_stance': pred[i],
                             'correct': bool(pred[i] == yva[i])})

    per_topic_df = pd.DataFrame(per_topic)
    examples_df = pd.DataFrame(examples)
    per_topic_df.to_csv(results_dir / 'per_target_comparison.csv', index=False)
    examples_df.to_csv(results_dir / 'validation_predictions.csv', index=False)
    mistakes = examples_df[~examples_df.correct].copy()
    # A reproducible sample per classifier; these are not hand-labelled error categories.
    sample = mistakes.groupby('model', group_keys=False).head(15)
    sample.to_csv(results_dir / 'error_examples.csv', index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, name, matrix in zip(axes.ravel(), MODELS, confusions):
        im = ax.imshow(matrix, cmap='Blues')
        ax.set_title(name)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha='right')
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel('Predicted stance')
        ax.set_ylabel('True stance')
        for (r, c), count in np.ndenumerate(matrix):
            ax.text(c, r, str(count), ha='center', va='center',
                    color='white' if count > matrix.max() / 2 else 'black')
    fig.tight_layout()
    fig.savefig(figures_dir / 'confusion_matrices_all_models.png', dpi=180)
    plt.close(fig)

    pivot = per_topic_df.pivot(index='target', columns='model', values='f_avg')
    ax = pivot.plot(kind='bar', figsize=(11, 5), ylim=(0, 1))
    ax.set_xlabel('Target')
    ax.set_ylabel('Favg')
    ax.set_title('Per-topic validation Favg by model')
    ax.legend(fontsize=8)
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    plt.savefig(figures_dir / 'per_target_comparison.png', dpi=180)
    plt.close()

    print('\nPer-target scores:\n', per_topic_df.to_string(index=False))
    print('\nSaved per-target, confusion matrices, and real validation examples.')
    print('Review error_examples.csv and manually describe WHY each example fails.')


if __name__ == '__main__':
    main()
