# ThyroScreen

Machine Learning course project: binary classification of thyroid patient records. Given history and blood test values, does the record carry a thyroid-related diagnostic comment?

**Live demo:** https://ml.pucit.app

> Student demonstration only. This is not a medical tool and must not be used for diagnosis or treatment.

## Dataset

- [UCI Thyroid Disease](https://archive.ics.uci.edu/dataset/102/thyroid+disease) (`thyroid0387`), Garvan Institute, donated by J. Ross Quinlan. DOI 10.24432/C5D010, CC BY 4.0.
- 9,172 records, 29 features, collected 1984 to early 1987.
- Target: `1` = any diagnostic comment, `0` = none (about 26% positive).

## Pipeline

1. Invalid ages set to missing, duplicates removed.
2. Stratified 70 / 15 / 15 split.
3. Imputation, outlier treatment, scaling and feature set compared by 5-fold cross-validation on training data. Chosen: median imputation, outliers kept, standardisation, three engineered features.
4. KNN, Logistic Regression, SVM, Decision Tree, Random Forest, Naive Bayes and a small neural network (epoch selection), each baseline and tuned.
5. Soft Voting and Stacking ensembles.
6. Final model chosen on validation data, then evaluated on the test set.

## Test results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Stacking | 0.958 | 0.931 | 0.906 | 0.918 | 0.991 |
| Soft Voting | 0.954 | 0.923 | 0.897 | 0.910 | 0.986 |
| **Random Forest (final)** | 0.952 | 0.913 | 0.903 | 0.908 | 0.991 |
| Decision Tree | 0.951 | 0.917 | 0.892 | 0.904 | 0.951 |
| Neural Network | 0.894 | 0.837 | 0.739 | 0.785 | 0.964 |
| SVM | 0.883 | 0.788 | 0.756 | 0.772 | 0.950 |
| KNN | 0.862 | 0.822 | 0.603 | 0.696 | 0.887 |
| Logistic Regression | 0.804 | 0.599 | 0.756 | 0.668 | 0.860 |
| Naive Bayes | 0.801 | 0.774 | 0.342 | 0.474 | 0.833 |

## Limitations

- The diagnostic comments were probably assigned using these same test values, so high scores should not be read as independent diagnostic ability.
- The data is old and from a single institute.
- The positive class mixes several conditions and comments.

## Repository layout

| Path | Contents |
|---|---|
| `src/run.py` | EDA, preprocessing, training, evaluation, Excel statistics |
| `src/report.py` | Builds the Word report from the result tables |
| `web/` | Flask app |
| `data/thyroid.zip` | Dataset as downloaded from UCI |
| `reports/` | Report, Excel workbook, tables and figures |

## Run it

Python 3.10 was used.

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run.py               # trains the models into models/
cd web && flask --app app run   # http://127.0.0.1:5000
```

For a server, use `gunicorn --preload --bind 127.0.0.1:8520 app:app` from `web/` behind a reverse proxy.
