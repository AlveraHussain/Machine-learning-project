"""Recreate the saved model and append an honest experiment record."""
import argparse
import csv
from datetime import datetime, timezone
import json
import joblib
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_val_score
from .model import ROOT, split_data, make_model, evaluate

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Skip five-fold training-set cross-validation')
    args = parser.parse_args()
    X, y, (xt, xv, yt, yv) = split_data()
    model = make_model().fit(xt, yt)
    result = evaluate(yv.to_numpy(), model.predict_proba(xv)[:, 1])
    cv = None
    if not args.quick:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv = float(cross_val_score(make_model(), xt, yt, cv=folds, scoring='accuracy').mean())
    stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    directory = ROOT / 'models'
    directory.mkdir(exist_ok=True)
    joblib.dump(model, directory / 'loan_approval_model.joblib')
    record = {'timestamp_utc': stamp, 'mode': 'quick' if args.quick else 'full',
              'seed': 42, 'threshold': .5, 'train_rows': len(xt), 'test_rows': len(xv),
              'sklearn_version': sklearn.__version__,
              'baseline_accuracy': float((yv == yt.mode().iloc[0]).mean()),
              'accuracy': result['accuracy'], 'precision': result['precision'],
              'recall': result['recall'], 'f1': result['f1'], 'cv_accuracy_mean': cv}
    log = ROOT / 'experiment_log.csv'
    exists = log.exists() and log.stat().st_size > 0
    with log.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)
    (directory / 'evaluation.json').write_text(json.dumps(
        {**record, 'confusion': result['confusion']}, indent=2), encoding='utf-8')
    print(json.dumps({**record, 'confusion': result['confusion']}, indent=2))

if __name__ == '__main__':
    main()
