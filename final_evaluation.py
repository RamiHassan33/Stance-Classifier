"""One-time final evaluation on an official, labeled SemEval Task A test TSV.

Run ONLY after tuning and final model selection:
    python3 src/final_evaluation.py --test-file /path/to/official_test.tsv --confirm-final

Does not download unknown test mirrors or claim test scores without labels.
Do not tune or revise the model based on test scores.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from common import ROOT, CLASSES, load_data, metric_row
from experiment_utils import build_model, output_dirs, read_selection, transform_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-file', type=Path, required=True,
                        help='Local official SemEval Task A labeled test TSV')
    parser.add_argument('--confirm-final', action='store_true',
                        help='I confirm model selection is frozen and this is final evaluation')
    args = parser.parse_args()
    if not args.confirm_final:
        parser.error('Use --confirm-final only after all validation tuning is finished.')
    if not args.test_file.exists():
        parser.error(f'Test file not found: {args.test_file}')

    config = read_selection()
    train = load_data()  # retrain on full official development training file
    test = pd.read_csv(args.test_file, sep='\t', encoding='utf-8', keep_default_na=False)
    needed = {'Target', 'Tweet', 'Stance'}
    if not needed.issubset(test.columns):
        raise ValueError(f'Official test file must contain columns: {needed}')
    if len(test) == 0 or not test.Stance.isin(CLASSES).all():
        raise ValueError('Missing or unexpected test labels. Supply the labeled official Task A test file.')

    Xtr, Xtest, _ = transform_frames(train, test, config['feature'])
    model = build_model(config['model'], config['parameter']).fit(Xtr, train.Stance.to_numpy())
    pred = model.predict(Xtest)
    score = metric_row(config['model'], test.Stance, pred)
    results_dir, _ = output_dirs()
    summary = {'model': config['model'], 'features': config['feature'],
               'parameter': config['parameter'], 'n_train': len(train),
               'n_test': len(test), 'test_favg': score['f_avg'],
               'test_accuracy': score['accuracy']}
    with (results_dir / 'official_test_metrics.json').open('w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2)
    pd.DataFrame({'target': test.Target, 'true_stance': test.Stance,
                  'predicted_stance': pred}).to_csv(
                      results_dir / 'official_test_predictions.csv', index=False)
    print('\nFINAL TEST RESULTS:\n', json.dumps(summary, indent=2))
    print('\nPer-class report:\n', classification_report(test.Stance, pred, labels=CLASSES, zero_division=0))
    print('Confusion matrix, rows=true, columns=predicted, class order:', list(CLASSES))
    print(confusion_matrix(test.Stance, pred, labels=CLASSES))
    print('\nDo not adjust models based on these test results.')


if __name__ == '__main__':
    main()
