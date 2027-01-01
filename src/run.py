"""Thyroid disease project: full before/after statistics, epoch selection, models, ensembles."""
import json
import time
import warnings
import zipfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Font, PatternFill
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate, learning_curve,
                                     train_test_split, validation_curve)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
TAB, FIG, MOD = REP / "tables", REP / "figures", ROOT / "models"
for d in (TAB, FIG, MOD):
    d.mkdir(parents=True, exist_ok=True)
SEED = 42
NAMES = ("age sex on_thyroxine query_on_thyroxine on_antithyroid sick pregnant thyroid_surgery I131_treatment "
         "query_hypothyroid query_hyperthyroid lithium goitre tumor hypopituitary psych TSH_measured TSH "
         "T3_measured T3 TT4_measured TT4 T4U_measured T4U FTI_measured FTI TBG_measured TBG referral_source "
         "diagnosis").split()
NUM = ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def table(name, df):
    df.to_csv(TAB / f"{name}.csv", index=False)
    print("table", name, flush=True)


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=100)
    plt.close("all")


def excel():
    wb = Workbook()
    wb.remove(wb.active)
    for f in sorted(TAB.glob("*.csv")):
        ws = wb.create_sheet(f.stem.split("_", 1)[1][:31])
        df = pd.read_csv(f)
        ws.append(list(df.columns))
        for row in df.astype(object).where(df.notna(), None).values.tolist():
            ws.append(row)
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="1F3864")
        for col in ws.columns:
            width = max([len(str(c.value)) for c in col if c.value is not None] or [8])
            ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 55)
        ws.freeze_panes = "B2"
    ws = wb.create_sheet("Charts")
    row = 1
    for f in sorted(FIG.glob("*.png")):
        ws.cell(row, 1, f.stem).font = Font(bold=True)
        img = Image(str(f))
        scale = min(1, 900 / img.width)
        img.width, img.height = img.width * scale, img.height * scale
        ws.add_image(img, f"A{row + 1}")
        row += int(img.height / 20) + 4
    wb.save(REP / "Thyroid_Statistics.xlsx")


def stats(X, stage):
    d = pd.DataFrame({"stage": stage, "feature": X.columns, "count": X.count().values,
                      "missing": X.isna().sum().values, "mean": X.mean().values, "std": X.std().values,
                      "min": X.min().values, "q1": X.quantile(.25).values, "median": X.median().values,
                      "q3": X.quantile(.75).values, "max": X.max().values, "mode": X.mode().iloc[0].values,
                      "skew": X.skew().values})
    return d.round(4)


def hists(frames, name, cols, log=True):
    """One row of histograms per labelled frame, to compare before and after."""
    fig, axes = plt.subplots(len(frames), len(cols), figsize=(2.6 * len(cols), 2.4 * len(frames)), squeeze=False)
    for r, (label, X) in enumerate(frames):
        for c, col in enumerate(cols):
            axes[r, c].hist(X[col].dropna(), bins=40)
            axes[r, c].set_title(f"{col} ({label})", fontsize=8)
            if log:
                axes[r, c].set_yscale("log")
    savefig(name)


class Capper(BaseEstimator, TransformerMixin):
    """Clip to the IQR fences learned on training data."""

    def fit(self, X, y=None):
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        self.low_, self.high_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)


def add_features(X):
    X = X.copy()
    X["T3_TT4_ratio"] = X.T3 / X.TT4.replace(0, np.nan)
    X["TSH_FTI_ratio"] = X.TSH / (X.FTI + 1)
    X["tests_done"] = X[[c for c in X.columns if c.endswith("_measured")]].eq("t").sum(axis=1)
    return X


def make_prep(columns, impute="median", outlier="log", scale="standard"):
    num = [c for c in columns if c in NUM or c in ("T3_TT4_ratio", "TSH_FTI_ratio", "tests_done")]
    cat = [c for c in columns if c not in num]
    steps = [("impute", {"mean": SimpleImputer(strategy="mean"), "median": SimpleImputer(strategy="median"),
                         "knn": KNNImputer(n_neighbors=5)}[impute])]
    if outlier == "log":
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    elif outlier == "cap":
        steps.append(("cap", Capper()))
    if scale != "none":
        steps.append(("scale", StandardScaler() if scale == "standard" else MinMaxScaler()))
    cats = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False))])
    return ColumnTransformer([("num", Pipeline(steps), num), ("cat", cats, cat)])


def compare(X, y, variants, models, kind):
    """5-fold CV on training data for each preprocessing variant."""
    rows = []
    for label, (frame, kwargs) in variants.items():
        for mname, m in models.items():
            r = cross_validate(Pipeline([("prep", make_prep(list(frame.columns), **kwargs)), ("m", clone(m))]),
                               frame, y, cv=CV, scoring=["accuracy", "precision", "recall", "f1"], n_jobs=2)
            rows.append({kind: label, "model": mname,
                         **{k: r["test_" + k].mean() for k in ("accuracy", "precision", "recall", "f1")},
                         "f1_std": r["test_f1"].std()})
    d = pd.DataFrame(rows).round(4)
    best = d.groupby(kind).f1.mean().idxmax()
    d["chosen"] = np.where(d[kind] == best, "yes", "")
    return d, best


def measure(name, model, split, X, y):
    t = time.perf_counter()
    s = model.predict_proba(X)[:, 1]
    secs = time.perf_counter() - t
    p = (s >= 0.5).astype(int)
    rep = classification_report(y, p, output_dict=True, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    row = {"model": name, "split": split, "accuracy": accuracy_score(y, p), "precision": rep["1"]["precision"],
           "recall": rep["1"]["recall"], "f1": rep["1"]["f1-score"], "macro_f1": rep["macro avg"]["f1-score"],
           "weighted_f1": rep["weighted avg"]["f1-score"], "roc_auc": roc_auc_score(y, s),
           "log_loss": log_loss(y, s), "TN": tn, "FP": fp, "FN": fn, "TP": tp, "inference_seconds": secs}
    classes = [{"model": name, "split": split, "class": k,
                **{m: rep[k][m] for m in ("precision", "recall", "f1-score", "support")}}
               for k in ("0", "1", "macro avg", "weighted avg")]
    return row, classes, s, p


def main():
    z = zipfile.ZipFile(ROOT / "data" / "thyroid.zip")
    raw = pd.read_csv(z.open("thyroid0387.data"), header=None, names=NAMES, na_values="?")
    raw["diagnosis"] = raw.diagnosis.str.split("[").str[0]  # drop the record id
    table("01_Dataset", pd.DataFrame([
        ["Name", "Thyroid Disease (thyroid0387)"], ["Source", "UCI Machine Learning Repository, id 102"],
        ["Provider", "Garvan Institute, Sydney; donated by J. Ross Quinlan"],
        ["Link", "https://archive.ics.uci.edu/dataset/102/thyroid+disease"], ["DOI", "10.24432/C5D010"],
        ["License", "CC BY 4.0"], ["Records", len(raw)], ["Features", raw.shape[1] - 1], ["Period", "1984 to early 1987"],
        ["Target", "thyroid_condition: 1 = any diagnostic comment, 0 = '-' (none)"]], columns=["item", "value"]))
    letters = {"hyperthyroid (A-D)": "[A-D]", "hypothyroid (E-H)": "[E-H]", "binding protein (I-J)": "[IJ]",
               "general health (K)": "K", "replacement therapy (L-N)": "[L-N]",
               "antithyroid treatment (O-Q)": "[O-Q]", "miscellaneous (R-T)": "[R-T]", "none (-)": "^-$"}
    table("02_DiagnosisGroups", pd.DataFrame(
        [[k, int(raw.diagnosis.str.contains(v).sum())] for k, v in letters.items()],
        columns=["group (a record can be in more than one)", "records"]))

    bad_age = int((raw.age > 110).sum())
    raw.loc[raw.age > 110, "age"] = np.nan
    duplicates = int(raw.duplicated().sum())
    clean = raw.drop_duplicates().reset_index(drop=True)
    y = (clean.diagnosis != "-").astype(int)
    X = clean.drop(columns="diagnosis")
    feats = list(X.columns)
    table("03_Columns", pd.DataFrame({
        "column": raw.columns, "dtype": raw.dtypes.astype(str).values,
        "kind": ["target source" if c == "diagnosis" else "numerical" if c in NUM else "categorical"
                 for c in raw.columns],
        "missing": raw.isna().sum().values, "missing_%": (raw.isna().mean() * 100).round(2).values,
        "unique": raw.nunique().values}))
    table("04_Describe_Original", stats(raw[NUM], "original"))
    table("05_Categories", pd.concat([
        pd.DataFrame({"value": X[c].fillna("missing"), "y": y}).groupby("value").y.agg(["size", "mean"])
        .reset_index().rename(columns={"size": "rows", "mean": "condition_rate"}).assign(feature=c)
        for c in feats if c not in NUM]).round(4))

    Xtr, Xr, ytr, yr = train_test_split(X, y, test_size=.30, stratify=y, random_state=SEED)
    Xv, Xte, yv, yte = train_test_split(Xr, yr, test_size=.50, stratify=yr, random_state=SEED)
    table("06_Split", pd.DataFrame([[n, len(v), int(v.sum()), int(len(v) - v.sum()), round(v.mean() * 100, 2)]
                                    for n, v in (("all", y), ("train", ytr), ("validation", yv), ("test", yte))],
                                   columns=["split", "rows", "condition", "no_condition", "condition_%"]))

    y.value_counts().plot.bar(figsize=(5, 3), title="Target (1 = condition)")
    savefig("01_target")
    (raw.isna().mean() * 100).loc[lambda s: s > 0].sort_values().plot.barh(figsize=(7, 4), title="Missing %")
    savefig("02_missing")
    corr = Xtr[NUM].assign(target=ytr).corr()
    plt.figure(figsize=(7, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    for i in range(len(corr)):
        for j in range(len(corr)):
            plt.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=90)
    plt.yticks(range(len(corr)), corr.columns)
    savefig("03_correlation")
    plt.figure(figsize=(13, 4))
    for i, c in enumerate(NUM):
        plt.subplot(1, len(NUM), i + 1)
        plt.boxplot([Xtr[c][ytr == 0].dropna(), Xtr[c][ytr == 1].dropna()])
        plt.title(c)
        plt.xticks([1, 2], ["none", "cond."])
    savefig("04_boxplots_by_class")

    # Missing values: feature drop, then imputation method by cross-validation.
    miss = Xtr.isna().mean()
    dropped = list(miss[miss > 0.6].index)
    Xtr, Xv, Xte = (d.drop(columns=dropped) for d in (Xtr, Xv, Xte))
    num = [c for c in NUM if c not in dropped]
    probe = {"LogReg": LogisticRegression(max_iter=3000), "KNN": KNeighborsClassifier(7),
             "Forest": RandomForestClassifier(100, random_state=SEED)}
    imp_cmp, impute = compare(Xtr, ytr, {k: (Xtr, {"impute": k}) for k in ("mean", "median", "knn")},
                              probe, "imputation")
    table("07_ImputationCompare", imp_cmp)
    frames = {"before": Xtr[num]}
    for k, imp in (("mean", SimpleImputer()), ("median", SimpleImputer(strategy="median")), ("knn", KNNImputer())):
        frames[k] = pd.DataFrame(imp.fit_transform(Xtr[num]), columns=num)
    table("08_Imputation_BeforeAfter", pd.concat([stats(f, k) for k, f in frames.items()]))
    filled = frames[impute]
    hists([("before", Xtr[num]), (f"{impute} imputed", filled)], "05_imputation_before_after", num)

    # Outliers: count, then choose treatment by cross-validation.
    q1, q3 = filled.quantile(.25), filled.quantile(.75)
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    capped = filled.clip(low, high, axis=1)
    logged = np.log1p(filled)
    iqr = lambda d: ((d < d.quantile(.25) - 1.5 * (d.quantile(.75) - d.quantile(.25))) |
                     (d > d.quantile(.75) + 1.5 * (d.quantile(.75) - d.quantile(.25)))).sum().values
    zs = lambda d: (((d - d.mean()) / d.std()).abs() > 3).sum().values
    table("09_Outlier_Counts", pd.DataFrame({
        "feature": num, "IQR_original": iqr(filled), "IQR_capped": iqr(capped), "IQR_log1p": iqr(logged),
        "Z3_original": zs(filled), "Z3_log1p": zs(logged),
        "skew_original": filled.skew().round(2).values, "skew_log1p": logged.skew().round(2).values}))
    table("10_Outlier_BeforeAfter", pd.concat([stats(filled, "original"), stats(capped, "IQR capped"),
                                               stats(logged, "log1p")]))
    hists([("original", filled), ("capped", capped), ("log1p", logged)], "06_outlier_before_after", num)
    out_cmp, outlier = compare(Xtr, ytr, {k: (Xtr, {"impute": impute, "outlier": k}) for k in ("none", "cap", "log")},
                               probe, "outlier_treatment")
    table("11_OutlierCompare", out_cmp)

    scale_models = {"LogReg": probe["LogReg"], "KNN": probe["KNN"], "SVM": SVC(C=10)}
    sc_cmp, scale = compare(Xtr, ytr, {k: (Xtr, {"impute": impute, "outlier": outlier, "scale": k})
                                       for k in ("none", "standard", "minmax")}, scale_models, "scaling")
    table("12_ScalingCompare", sc_cmp)
    kw = {"impute": impute, "outlier": outlier, "scale": scale}

    # Feature engineering and selection, training data only.
    Ftr = add_features(Xtr)
    mi_in = pd.DataFrame({c: Ftr[c].fillna(Ftr[c].median()) if c in num or c.endswith("ratio") or c == "tests_done"
                          else pd.factorize(Ftr[c].fillna("missing"))[0] for c in Ftr.columns})
    mi = pd.Series(mutual_info_classif(mi_in, ytr, random_state=SEED), index=mi_in.columns)
    selected = [c for c in Ftr.columns if mi[c] > 0.001]
    fs_cmp, fs = compare(Xtr, ytr, {"original": (Xtr, kw), "engineered": (Ftr, kw), "selected": (Ftr[selected], kw)},
                         probe, "feature_set")
    table("13_FeatureSetCompare", fs_cmp)
    columns = {"original": list(Xtr.columns), "engineered": list(Ftr.columns), "selected": selected}[fs]
    table("14_Features", pd.DataFrame({
        "feature": list(Ftr.columns) + dropped,
        "origin": ["original" if c in feats else "engineered" for c in Ftr.columns] + ["original"] * len(dropped),
        "mutual_info": list(mi[Ftr.columns].round(4)) + [np.nan] * len(dropped),
        "decision": ["retained" if c in columns else "removed" for c in Ftr.columns] +
                    ["removed: more than 60% missing"] * len(dropped)}))
    Xtr, Xv, Xte = (add_features(d)[columns] for d in (Xtr, Xv, Xte))

    prep = make_prep(columns, **kw)
    Z = pd.DataFrame(prep.fit_transform(Xtr), columns=prep.get_feature_names_out())
    znum = Z[[c for c in Z.columns if c.startswith("num__")]].rename(columns=lambda c: c[5:])
    before = Xtr[list(znum.columns)]
    table("15_Scaling_BeforeAfter", pd.concat([stats(before, "before"), stats(znum, f"after {outlier}+{scale}")]))
    hists([("before", before), ("after", znum)], "07_scaling_before_after", list(znum.columns))
    table("16_Stages", pd.DataFrame([
        ["Original dataset", len(raw), raw.shape[1] - 1, int(raw.drop(columns="diagnosis").isna().sum().sum())],
        [f"Invalid ages (>110) set to missing: {bad_age}", len(raw), raw.shape[1] - 1,
         int(raw.drop(columns="diagnosis").isna().sum().sum())],
        [f"Duplicate removal: {duplicates} removed", len(clean), len(feats), int(clean[feats].isna().sum().sum())],
        [f"Dropped >60% missing: {', '.join(dropped)}", len(clean), len(feats) - len(dropped),
         int(clean.drop(columns=dropped + ['diagnosis']).isna().sum().sum())],
        [f"Imputation ({impute}; mode for categorical)", len(clean), len(feats) - len(dropped), 0],
        [f"Outlier treatment: {outlier}", len(clean), len(feats) - len(dropped), 0],
        [f"Feature set: {fs}", len(clean), len(columns), 0],
        ["Encoding (train)", len(Xtr), Z.shape[1], 0],
        [f"Scaling: {scale} (train)", len(Xtr), Z.shape[1], 0]],
        columns=["stage", "rows", "columns", "missing_cells"]))
    excel()

    def pipe(m):
        return Pipeline([("prep", make_prep(columns, **kw)), ("m", m)])

    # Epoch selection for the two iteratively trained models.
    P = make_prep(columns, **kw)
    A, B = P.fit_transform(Xtr), P.transform(Xv)
    history = []
    nets = {"NeuralNet": MLPClassifier((32, 16), alpha=1e-3, batch_size=64, learning_rate_init=1e-3,
                                       random_state=SEED),
            "SGD_LogReg": SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="constant", eta0=0.01,
                                        random_state=SEED)}
    for name, m in nets.items():
        for epoch in range(1, 201):
            m.partial_fit(A, ytr, classes=[0, 1])
            for split, data, target in (("train", A, ytr), ("validation", B, yv)):
                s = m.predict_proba(data)[:, 1]
                history.append([name, epoch, split, log_loss(target, s), accuracy_score(target, s >= .5),
                                precision_score(target, s >= .5, zero_division=0),
                                recall_score(target, s >= .5), f1_score(target, s >= .5)])
    H = pd.DataFrame(history, columns=["model", "epoch", "split", "log_loss", "accuracy", "precision", "recall", "f1"])
    table("17_EpochHistory", H.round(4))
    val = H[H.split == "validation"]
    best_epochs = val.loc[val.groupby("model").log_loss.idxmin()].set_index("model")
    table("18_EpochSelection", best_epochs.reset_index().round(4))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, name in enumerate(nets):
        for col, metric in enumerate(("log_loss", "f1")):
            for split in ("train", "validation"):
                h = H[(H.model == name) & (H.split == split)]
                axes[row, col].plot(h.epoch, h[metric], label=split)
            axes[row, col].axvline(best_epochs.loc[name, "epoch"], color="k", ls="--")
            axes[row, col].set_title(f"{name}: {metric} by epoch")
            axes[row, col].legend()
    savefig("08_epochs")
    epochs = int(best_epochs.loc["NeuralNet", "epoch"])

    models = {
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7, 11, 21, 41], "weights": ["uniform", "distance"],
                                         "p": [1, 2]}),
        "LogisticRegression": (LogisticRegression(max_iter=5000),
                               {"C": [0.1, 1, 10, 100], "class_weight": [None, "balanced"]}),
        "SVM": (SVC(probability=True, random_state=SEED),
                {"C": [1, 10, 100], "gamma": ["scale", 0.05], "class_weight": [None, "balanced"]}),
        "DecisionTree": (DecisionTreeClassifier(random_state=SEED),
                         {"max_depth": [6, 10, 14, None], "min_samples_leaf": [1, 3, 10],
                          "criterion": ["gini", "entropy"]}),
        "RandomForest": (RandomForestClassifier(random_state=SEED),
                         {"n_estimators": [200], "max_depth": [12, 18, None], "min_samples_leaf": [1, 3],
                          "max_features": ["sqrt", 0.4]}),
        "NaiveBayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-5, 1e-3, 1e-2, 0.1, 0.3]}),
        "NeuralNet": (MLPClassifier((32, 16), alpha=1e-3, batch_size=64, max_iter=epochs, random_state=SEED,
                                    n_iter_no_change=1000),
                      {"hidden_layer_sizes": [(32,), (32, 16), (64, 32)], "alpha": [1e-3, 1e-2]}),
    }
    rows, classes, fitted = [], [], {}

    def add(name, model, params):
        t = time.perf_counter()
        model.fit(Xtr, ytr)
        secs = time.perf_counter() - t
        for split, a, b in (("train", Xtr, ytr), ("validation", Xv, yv)):
            row, cls, *_ = measure(name, model, split, a, b)
            row.update(fit_seconds=secs, params=params)
            rows.append(row)
            classes.extend(cls)
        fitted[name] = model
        joblib.dump(model, MOD / f"{name}.joblib", compress=3)
        table("19_Experiments", pd.DataFrame(rows).round(4))
        table("20_ClassReport", pd.DataFrame(classes).round(4))
        excel()
        print("MODEL", name, "val acc %.3f P %.3f R %.3f F1 %.3f" % tuple(
            rows[-1][k] for k in ("accuracy", "precision", "recall", "f1")), flush=True)

    tuned, trials, cvrows = {}, [], []
    for name, (est, grid) in models.items():
        add(f"{name}_base", pipe(clone(est)), "default")
        search = GridSearchCV(pipe(est), {f"m__{k}": v for k, v in grid.items()}, scoring="f1", cv=CV,
                              refit=False, n_jobs=2)
        search.fit(Xtr, ytr)
        r = pd.DataFrame(search.cv_results_)
        trials.append(r[["params", "mean_test_score", "std_test_score", "mean_fit_time"]].assign(model=name))
        table("21_Tuning", pd.concat(trials).astype({"params": str}).round(4))
        best = pipe(clone(est)).set_params(**search.best_params_)
        tuned[name] = best.named_steps["m"]
        add(f"{name}_tuned", best, str({k[3:]: v for k, v in search.best_params_.items()}))
        scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        res = cross_validate(clone(best), Xtr, ytr, cv=CV, scoring=scoring, n_jobs=2)
        cvrows.append({"model": name, **{f"{s}_mean": res["test_" + s].mean() for s in scoring},
                       **{f"{s}_std": res["test_" + s].std() for s in scoring}})
        table("22_CrossValidation", pd.DataFrame(cvrows).round(4))

    members = [(n, tuned[n]) for n in ("RandomForest", "DecisionTree", "SVM", "NeuralNet")]
    add("SoftVoting", pipe(VotingClassifier(members, voting="soft")), "tuned RF, DT, SVM, NN")
    add("Stacking", pipe(StackingClassifier(members, final_estimator=LogisticRegression(max_iter=3000), cv=CV,
                                            stack_method="predict_proba")), "tuned RF, DT, SVM, NN + LR")

    # Curves for the other "how much is enough" choices.
    sets = [("RandomForest", tuned["RandomForest"], "n_estimators", [5, 10, 25, 50, 100, 200, 400]),
            ("DecisionTree", tuned["DecisionTree"], "max_depth", [2, 4, 6, 8, 10, 14, 20]),
            ("KNN", tuned["KNN"], "n_neighbors", [1, 3, 5, 7, 11, 21, 41, 81])]
    curve_rows = []
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (name, est, param, values) in zip(axes, sets):
        tr, te = validation_curve(pipe(clone(est)), Xtr, ytr, param_name=f"m__{param}", param_range=values,
                                  cv=CV, scoring="f1", n_jobs=2)
        ax.plot(values, tr.mean(1), "o-", label="train")
        ax.plot(values, te.mean(1), "o-", label="cv")
        ax.set_title(f"{name}: F1 by {param}")
        ax.legend()
        curve_rows += [[name, param, v, a, b] for v, a, b in zip(values, tr.mean(1), te.mean(1))]
    sizes, tr, te = learning_curve(pipe(clone(tuned["RandomForest"])), Xtr, ytr, cv=CV, scoring="f1", n_jobs=2,
                                   train_sizes=[.1, .25, .5, .75, 1.0])
    axes[3].plot(sizes, tr.mean(1), "o-", label="train")
    axes[3].plot(sizes, te.mean(1), "o-", label="cv")
    axes[3].set_title("RandomForest: F1 by training rows")
    axes[3].legend()
    savefig("09_selection_curves")
    curve_rows += [["RandomForest", "training_rows", int(v), a, b] for v, a, b in zip(sizes, tr.mean(1), te.mean(1))]
    table("23_SelectionCurves", pd.DataFrame(curve_rows, columns=["model", "setting", "value", "train_f1",
                                                                  "cv_f1"]).round(4))

    # Final model is fixed from validation results before the test set is used.
    v = pd.DataFrame(rows).query("split == 'validation'").set_index("model")
    final = v[v.f1 >= v.f1.max() - 0.005].inference_seconds.idxmin()
    test_rows, test_classes, plot = [], [], {}
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(yte), len(yte)) for _ in range(1000)]
    ci = []
    for name, m in fitted.items():
        row, cls, s, p = measure(name, m, "test", Xte, yte)
        test_rows.append(row)
        test_classes += cls
        plot[name] = (s, p)
        f = [f1_score(yte.values[i], p[i]) for i in boots]
        ci.append([name, row["f1"], np.percentile(f, 2.5), np.percentile(f, 97.5)])
    table("24_TestResults", pd.DataFrame(test_rows).round(4))
    table("25_TestClassReport", pd.DataFrame(test_classes).round(4))
    table("26_TestF1_95CI", pd.DataFrame(ci, columns=["model", "test_f1", "ci_low", "ci_high"]).round(4))
    shown = [n for n in plot if not n.endswith("_base")]
    mc = []
    ok_final = plot[final][1] == yte.values
    for name in shown:
        if name != final:
            ok = plot[name][1] == yte.values
            a, b = int((ok_final & ~ok).sum()), int((~ok_final & ok).sum())
            mc.append([final, name, a, b, binomtest(a, a + b).pvalue if a + b else 1.0])
    table("27_McNemar", pd.DataFrame(mc, columns=["final", "other", "only_final_right", "only_other_right",
                                                  "p_value"]).round(5))
    plt.figure(figsize=(8, 6))
    for name in shown:
        fpr, tpr, _ = roc_curve(yte, plot[name][0])
        plt.plot(fpr, tpr, label=f"{name} ({roc_auc_score(yte, plot[name][0]):.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.legend(fontsize=8)
    plt.title("Test ROC curves")
    savefig("10_roc")
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    for ax, name in zip(axes.flat, shown):
        ConfusionMatrixDisplay(confusion_matrix(yte, plot[name][1])).plot(ax=ax, colorbar=False)
        ax.set_title(name, fontsize=9)
    savefig("11_confusion")
    t = pd.DataFrame(test_rows).set_index("model").loc[shown, ["accuracy", "precision", "recall", "f1"]]
    t.plot.bar(figsize=(11, 4), ylim=(0, 1.05), title="Test scores")
    plt.axhline(.8, color="k", ls="--")
    plt.legend(loc="lower left")
    savefig("12_model_comparison")
    imp = permutation_importance(fitted[final], Xv, yv, scoring="f1", n_repeats=5, random_state=SEED)
    imp = pd.Series(imp.importances_mean, index=Xv.columns).sort_values(ascending=False)
    table("28_Importance", imp.rename_axis("feature").reset_index(name="f1_drop").round(4))
    imp.head(12)[::-1].plot.barh(figsize=(8, 5), title=f"Permutation importance: {final}")
    savefig("13_importance")
    summary = {"final_model": final, "params": v.loc[final, "params"], "imputation": impute, "outlier": outlier,
               "scaling": scale, "feature_set": fs, "features": columns, "dropped": dropped,
               "neural_net_epochs": epochs, "duplicates": duplicates, "bad_ages": bad_age}
    (REP / "final.json").write_text(json.dumps(summary, indent=1))
    table("29_FinalModel", pd.DataFrame([[k, str(x)] for k, x in summary.items()], columns=["item", "value"]))
    excel()
    print("FINAL", final, flush=True)


if __name__ == "__main__":
    main()
