import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
    r2_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .generate_data import FEATURES, TARGET, TASK


def add_features(df):
    x = df[list(FEATURES)].astype(float).copy()
    unit = pd.DataFrame({n: (x[n] - lo) / (hi - lo) for n, (lo, hi, _) in FEATURES.items()})
    a, b = unit.columns[:2]
    x["interaction"] = unit[a] * unit[b]
    x["gap"] = unit[a] - unit[b]
    x["average_level"] = unit.mean(axis=1)
    return x


def train(df):
    x, y = add_features(df), df[TARGET]
    clf = TASK == "c"
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=42,
                                          stratify=y if clf else None)
    if clf:
        models = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
                  "Random Forest": RandomForestClassifier(80, random_state=42),
                  "Extra Trees": ExtraTreesClassifier(80, random_state=42),
                  "Gradient Boosting": GradientBoostingClassifier(random_state=42)}
    else:
        models = {"Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
                  "Random Forest": RandomForestRegressor(80, random_state=42),
                  "Extra Trees": ExtraTreesRegressor(80, random_state=42),
                  "Gradient Boosting": GradientBoostingRegressor(random_state=42)}
    rows = []
    for name, m in models.items():
        cv = cross_val_score(m, xtr, ytr, cv=3, scoring="f1" if clf else "r2").mean()
        pred = m.fit(xtr, ytr).predict(xte)
        if clf:
            scores = {"cv_f1": cv, "accuracy": accuracy_score(yte, pred), "f1": f1_score(yte, pred),
                      "roc_auc": roc_auc_score(yte, m.predict_proba(xte)[:, 1])}
        else:
            scores = {"cv_r2": cv, "r2": r2_score(yte, pred), "mae": mean_absolute_error(yte, pred)}
        rows.append({"model": name, **scores})
    board = pd.DataFrame(rows).sort_values("cv_f1" if clf else "cv_r2", ascending=False)
    best = models[board.iloc[0]["model"]]
    results = xte.copy()
    results["actual"], results["predicted"] = yte, best.predict(xte)
    return best, board.round(4), results


def predict(model, values):
    row = add_features(pd.DataFrame([values]))
    if TASK == "c":
        return int(model.predict(row)[0]), float(model.predict_proba(row)[0, 1])
    return float(model.predict(row)[0]), None
