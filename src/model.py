"""Shared preprocessing, split and evaluation for the educational classifier."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
NUM = ['no_of_dependents', 'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
       'residential_assets_value', 'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value']
CAT = ['education', 'self_employed']
FEATURES = NUM + CAT

def load_data():
    data = pd.read_csv(ROOT / 'data' / 'loan_approval_dataset.csv')
    data.columns = data.columns.str.strip()
    for col in data.select_dtypes(include=['object', 'string']).columns:
        data[col] = data[col].str.strip()
    data = data.drop_duplicates()
    y = data['loan_status'].map({'Approved': 1, 'Rejected': 0})
    if y.isna().any():
        raise ValueError('Unexpected loan status in dataset')
    return data[FEATURES], y

def split_data():
    X, y = load_data()
    return X, y, train_test_split(X, y, test_size=.2, random_state=42, stratify=y)

def make_model():
    prep = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUM),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                  ('encode', OneHotEncoder(handle_unknown='ignore'))]), CAT)])
    return Pipeline([('prepare', prep), ('classify', LogisticRegression(max_iter=1000))])

def train():
    X, y, (xt, xv, yt, yv) = split_data()
    model = make_model().fit(xt, yt)
    probs = model.predict_proba(xv)[:, 1]
    defaults = {c: int(X[c].median()) for c in NUM}
    choices = {c: sorted(X[c].dropna().unique().tolist()) for c in CAT}
    for c in CAT:
        defaults[c] = X[c].mode().iloc[0]
    meta = {'rows': len(X), 'train': len(xt), 'test': len(xv),
            'approved': int(y.sum()), 'rejected': int((y == 0).sum()),
            'baseline': float((yv == yt.mode().iloc[0]).mean()),
            'defaults': defaults, 'choices': choices,
            'ranges': {c: [int(X[c].min()), int(X[c].max())] for c in NUM}}
    return model, probs, yv.to_numpy(), meta

def evaluate(y, probabilities, threshold=.5):
    pred = (probabilities >= threshold).astype(int)
    return {'accuracy': float(accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'confusion': confusion_matrix(y, pred, labels=[0, 1]).tolist()}
