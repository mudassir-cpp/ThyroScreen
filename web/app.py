"""Web front end for the thyroid course-project model."""
import io
import json
import math
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, render_template, request, send_from_directory
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FINAL = json.loads((REP / "final.json").read_text())
FEATURES = FINAL["features"]
MODEL = joblib.load(ROOT / "models" / f"{FINAL['final_model']}.joblib")
MODEL.named_steps["m"].n_jobs = 1

NUMERIC = {"TSH": "TSH", "T3": "T3", "TT4": "TT4 (total T4)", "T4U": "T4U (T4 uptake)",
           "FTI": "FTI (free thyroxine index)"}
FLAGS = {"on_thyroxine": "On thyroxine", "query_on_thyroxine": "Query: on thyroxine",
         "on_antithyroid": "On antithyroid medication", "sick": "Currently sick", "pregnant": "Pregnant",
         "thyroid_surgery": "Had thyroid surgery", "I131_treatment": "Had I131 treatment",
         "query_hypothyroid": "Suspected hypothyroid", "query_hyperthyroid": "Suspected hyperthyroid",
         "lithium": "Takes lithium", "goitre": "Goitre", "tumor": "Tumour", "hypopituitary": "Hypopituitary",
         "psych": "Psychiatric history"}
REFERRALS = ["other", "SVI", "SVHC", "STMW", "SVHD", "WEST"]
FIGURES = {"11_confusion": "Confusion matrices",
           "10_roc": "ROC curves", "13_importance": "Feature importance", "08_epochs": "Epoch selection",
           "09_selection_curves": "Selection curves", "05_imputation_before_after": "Imputation, before and after",
           "06_outlier_before_after": "Outlier treatments", "07_scaling_before_after": "Scaling, before and after",
           "01_target": "Class distribution", "02_missing": "Missing values"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024


def engineer(values):
    """Same derived columns as training."""
    d = pd.DataFrame([values])
    d["T3_TT4_ratio"] = d.T3 / d.TT4.replace(0, np.nan)
    d["TSH_FTI_ratio"] = d.TSH / (d.FTI + 1)
    d["tests_done"] = d[[c for c in d.columns if c.endswith("_measured")]].eq("t").sum(axis=1)
    return d[FEATURES]


def parse(form):
    """Turn form text into one model row. Raises ValueError with a readable message."""
    def number(key, label, top):
        text = form.get(key, "").strip()
        if not text:
            return np.nan
        try:
            v = float(text)
        except ValueError:
            raise ValueError(f"{label} must be a number.")
        if not math.isfinite(v) or v < 0 or v > top:
            raise ValueError(f"{label} must be between 0 and {top}.")
        return v

    row = {"age": number("age", "Age", 110),
           "sex": form.get("sex") if form.get("sex") in ("F", "M") else np.nan,
           "referral_source": form.get("referral_source") if form.get("referral_source") in REFERRALS else "other"}
    for key in FLAGS:
        row[key] = "t" if form.get(key) else "f"
    for key, label in NUMERIC.items():
        row[key] = number(key, label, 1000)
        row[f"{key}_measured"] = "f" if math.isnan(row[key]) else "t"
    row["TBG_measured"] = "f"
    if all(math.isnan(row[k]) for k in NUMERIC):
        raise ValueError("Enter at least one blood test value.")
    return row


def load_examples():
    """One correctly classified test record of each class, to pre-fill the form."""
    names = ("age sex on_thyroxine query_on_thyroxine on_antithyroid sick pregnant thyroid_surgery I131_treatment "
             "query_hypothyroid query_hyperthyroid lithium goitre tumor hypopituitary psych TSH_measured TSH "
             "T3_measured T3 TT4_measured TT4 T4U_measured T4U FTI_measured FTI TBG_measured TBG referral_source "
             "diagnosis").split()
    z = zipfile.ZipFile(ROOT / "data" / "thyroid.zip")
    d = pd.read_csv(io.BytesIO(z.read("thyroid0387.data")), header=None, names=names, na_values="?")
    d["diagnosis"] = d.diagnosis.str.split("[").str[0]
    d.loc[d.age > 110, "age"] = np.nan
    d = d.drop_duplicates().reset_index(drop=True)
    y = (d.diagnosis != "-").astype(int)
    _, rest, _, yr = train_test_split(d, y, test_size=.30, stratify=y, random_state=42)
    _, test, _, yt = train_test_split(rest, yr, test_size=.50, stratify=yr, random_state=42)
    out = {}
    for label, cls in (("condition", 1), ("normal", 0)):
        for _, r in test[yt == cls].iterrows():
            if r[list(NUMERIC) + ["age"]].isna().any():
                continue
            form = {k: ("" if pd.isna(r[k]) else str(r[k])) for k in
                    ["age", "sex", "referral_source", *NUMERIC]}
            form.update({k: "on" for k in FLAGS if r[k] == "t"})
            p = MODEL.predict_proba(engineer(parse(form)))[0, 1]
            if (p >= .9 and cls) or (p <= .1 and not cls):
                out[label] = form
                break
    return out


EXAMPLES = load_examples()


def test_results():
    d = pd.read_csv(REP / "tables" / "24_TestResults.csv")
    d = d[~d.model.str.endswith("_base")].sort_values("f1", ascending=False)
    return d[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_dict("records")


@app.get("/")
def home():
    form = EXAMPLES.get(request.args.get("example"), {})
    return page(form)


@app.post("/")
def predict():
    form = request.form.to_dict()
    try:
        p = float(MODEL.predict_proba(engineer(parse(form)))[0, 1])
    except ValueError as e:
        return page(form, error=str(e)), 400
    return page(form, probability=p)


def page(form, probability=None, error=None):
    results = test_results()
    final = FINAL["final_model"]
    tables = REP / "tables"
    best = pd.read_csv(tables / "24_TestResults.csv").set_index("model").loc[final]
    importance = pd.read_csv(tables / "28_Importance.csv").head(6)
    top = importance.f1_drop.max()
    return render_template(
        "index.html", form=form, probability=probability, error=error, numeric=NUMERIC, flags=FLAGS,
        referrals=REFERRALS, figures=FIGURES, results=results, final=final, best=best.to_dict(),
        importance=[(r.feature, r.f1_drop, 100 * r.f1_drop / top) for r in importance.itertuples()])


@app.get("/figures/<name>.png")
def figure(name):
    if name not in FIGURES:
        abort(404)
    return send_from_directory(REP / "figures", f"{name}.png")


@app.get("/health")
def health():
    return {"ok": True, "model": FINAL["final_model"]}
