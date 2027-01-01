"""Project report and viva notes, built from the result tables."""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
doc = Document()
doc.styles["Normal"].font.size = Pt(10)
H, P = doc.add_heading, doc.add_paragraph


def read(name):
    return pd.read_csv(TAB / f"{name}.csv")


def table(df, size=8):
    t = doc.add_table(rows=1, cols=len(df.columns), style="Light Grid Accent 1")
    for cell, col in zip(t.rows[0].cells, df.columns):
        cell.text = str(col)
    for row in df.itertuples(index=False):
        for cell, v in zip(t.add_row().cells, row):
            cell.text = "" if pd.isna(v) else f"{v:.4g}" if isinstance(v, float) else str(v)
    for row in t.rows:
        for cell in row.cells:
            for r in cell.paragraphs[0].runs:
                r.font.size = Pt(size)
    P()


def figure(name, caption):
    doc.add_picture(str(FIG / f"{name}.png"), width=Inches(6.3))
    P(caption, style="Caption")


def bullets(items):
    for i in items:
        P(i, style="List Bullet")


H("Thyroid Condition Detection from Patient Records", 0)
P("Machine Learning Course Project. Supervised binary classification.")

H("1. Problem and background", 1)
P("The thyroid gland controls metabolism. Laboratories assess it with TSH (the pituitary signal) and the hormones "
  "T3 and T4. The usual pattern is that TSH and the hormones move in opposite directions: high TSH with low "
  "hormone suggests an under-active thyroid (hypothyroidism), and low TSH with high hormone suggests an "
  "over-active thyroid (hyperthyroidism). FTI (free thyroxine index) corrects total T4 for binding proteins.")
P("Question: from a patient's history and test results, does the record carry a thyroid-related diagnostic "
  "comment? Such a model could help a laboratory decide which records a specialist should review. It is a course "
  "exercise and not a medical device.")

H("2. Dataset", 1)
table(read("01_Dataset"), 9)
P("Target definition: the original diagnosis field holds letters for groups of comments, or '-' when no comment "
  "was needed. Class 1 is any letter, class 0 is '-'. Class 1 therefore also includes comments such as "
  "concurrent non-thyroidal illness or replacement therapy, not only thyroid disease.")
table(read("02_DiagnosisGroups"), 9)
P("Columns, types, missing values and unique counts:")
table(read("03_Columns"))
P("Limitations and bias: records are from one institute in Sydney, 1984 to early 1987; laboratory methods have "
  "changed since; units are not documented in the dataset file; the mix of referred patients is not the general "
  "population.")

H("3. Exploratory data analysis", 1)
table(read("04_Describe_Original").drop(columns="stage"), 7)
figure("01_target", "Target distribution")
figure("02_missing", "Missing values by column")
figure("03_correlation", "Correlation of numerical features (training data)")
figure("04_boxplots_by_class", "Numerical features by class (training data)")
P("Categorical features, row counts and condition rate:")
table(read("05_Categories")[["feature", "value", "rows", "condition_rate"]], 7)

H("4. Data splitting", 1)
P("Stratified 70 / 15 / 15 split, random seed 42. Imputation, encoding, scaling and feature selection are inside "
  "pipelines and learned from training data only. The test set is used once, after the final model is chosen.")
table(read("06_Split"), 9)

H("5. Preprocessing, before and after", 1)
P("Each choice was made by 5-fold cross-validation on the training data, taking the option with the best average "
  "F1 across simple probe models.")
table(read("16_Stages"), 9)
H("5.1 Invalid values and duplicates", 2)
P("Four ages above 110 are impossible and were set to missing. Ten exact duplicate records (same features and "
  "diagnosis) were removed before splitting.")
H("5.2 Missing values", 2)
P("TBG is missing in most records and was dropped; the flag TBG_measured is kept. Mean, median and KNN "
  "imputation gave very similar results; median was chosen. Categorical gaps (sex) use the most frequent value.")
table(read("07_ImputationCompare"), 8)
P("Statistics before and after imputation:")
table(read("08_Imputation_BeforeAfter")[["stage", "feature", "count", "missing", "mean", "std", "median", "skew"]], 7)
figure("05_imputation_before_after", "Before and after imputation")
H("5.3 Outliers", 2)
P("Outliers were identified with the IQR and Z-score rules and three treatments compared: none, capping at the "
  "IQR fences, and log1p.")
table(read("09_Outlier_Counts"), 8)
table(read("10_Outlier_BeforeAfter")[["stage", "feature", "mean", "std", "min", "median", "max", "skew"]], 7)
figure("06_outlier_before_after", "Original, capped and log-transformed distributions")
table(read("11_OutlierCompare"), 8)
P("Keeping the original values was best on average, and capping lowered Logistic Regression and Random Forest "
  "scores. Extreme hormone values are often the disease itself, so they were retained.")
H("5.4 Encoding", 2)
P("True/false fields and sex are binary (0/1). Referral source has several unordered values and is one-hot "
  "encoded.")
H("5.5 Scaling", 2)
table(read("12_ScalingCompare"), 8)
P("Standardisation was chosen. It matters for KNN, SVM and the neural network. Tree models do not need it.")
table(read("15_Scaling_BeforeAfter")[["stage", "feature", "mean", "std", "min", "median", "max"]], 7)
figure("07_scaling_before_after", "Before and after scaling")
H("5.6 Feature engineering and selection", 2)
P("New features: T3/TT4 ratio, TSH/FTI ratio and the number of tests done. Three sets were compared: original, "
  "with engineered features, and after removing features with near-zero mutual information.")
table(read("13_FeatureSetCompare"), 8)
table(read("14_Features"), 7)
P("The engineered set was chosen, but the differences between the three sets are very small.")

H("6. Model development", 1)
P("KNN, Logistic Regression, SVM, Decision Tree, Random Forest and Gaussian Naive Bayes, plus a small neural "
  "network used to study training epochs. Each was trained with default or baseline settings, then tuned by grid "
  "search with 5-fold cross-validation scored by F1. All use a 0.5 threshold.")
H("6.1 Epoch selection", 2)
P("Only iteratively trained models have epochs. The neural network and a stochastic-gradient Logistic "
  "Regression were trained for 200 epochs while loss and scores were recorded. The epoch with the lowest "
  "validation loss was selected.")
table(read("18_EpochSelection"), 8)
figure("08_epochs", "Loss and F1 by epoch; dashed line marks the selected epoch")
P("The neural network's lowest validation loss is at epoch 56; after that, training keeps improving while "
  "validation does not, which is overfitting. The SGD curve was still slowly improving near 200 epochs. "
  "The tuned neural network was no better than its baseline on the test set.")
H("6.2 Other settings", 2)
figure("09_selection_curves", "Trees, depth, neighbours and training size")
H("6.3 Experiment record", 2)
exp = read("19_Experiments")
table(exp[["model", "split", "accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"]], 7)
table(exp[exp.split == "train"][["model", "fit_seconds", "params"]], 7)
H("6.4 Cross-validation (mean and standard deviation)", 2)
cv = read("22_CrossValidation")
table(pd.DataFrame({"model": cv.model, **{m: [f"{a:.3f} ± {b:.3f}" for a, b in zip(cv[f"{m}_mean"], cv[f"{m}_std"])]
                                          for m in ("accuracy", "precision", "recall", "f1", "roc_auc")}}), 8)
H("6.5 Fit, strengths and weaknesses", 2)
table(pd.DataFrame([
    ["KNN", "Tuned version memorises training data (train F1 0.99, validation 0.65): overfit", "Simple",
     "Weak with many binary columns; slower prediction"],
    ["Logistic Regression", "Underfits (train and validation both low)", "Fast, interpretable",
     "Cannot express 'too high or too low is abnormal'"],
    ["SVM", "Tuned version overfits somewhat (0.93 train, 0.78 validation)", "Non-linear boundary",
     "Slow to train, hard to explain"],
    ["Decision Tree", "Default overfits slightly; tuning narrows the gap", "Readable threshold rules", "Unstable"],
    ["Random Forest", "High on train, still high on validation: good generalisation", "Accurate and stable",
     "Larger, less readable"],
    ["Naive Bayes", "Underfits", "Very fast", "Independence and Gaussian assumptions fail"],
    ["Neural network", "Overfits after about 56 epochs", "Flexible", "Needs scaling and epoch control"]],
    columns=["model", "fit", "strength", "weakness"]), 8)
H("6.6 Ensembles", 2)
P("Soft Voting and Stacking combine tuned Random Forest, Decision Tree, SVM and neural network. Stacking had the "
  "highest test F1 (0.918 against 0.908 for Random Forest), but McNemar's test gives p = 0.057 and the "
  "confidence intervals overlap widely, so the ensembles are not a clearly meaningful improvement.")

H("7. Evaluation", 1)
test = read("24_TestResults")
P("Accuracy and log loss on training, validation and test sets:")
both = pd.concat([exp, test])
for metric in ("accuracy", "log_loss"):
    P(metric.replace("_", " ").title())
    table(both.pivot(index="model", columns="split", values=metric)[["train", "validation", "test"]].reset_index())
P("Test results:")
table(test[["model", "accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1", "roc_auc"]], 7)
table(test[["model", "TN", "FP", "FN", "TP"]], 8)
P("Training and inference time in seconds:")
table(exp[exp.split == "train"][["model", "fit_seconds"]].merge(test[["model", "inference_seconds"]]))
P("Class-wise test results:")
cls = read("25_TestClassReport")
cls = cls[~cls.model.str.endswith("_base") & cls["class"].astype(str).isin(["0", "1"])]
table(cls[["model", "class", "precision", "recall", "f1-score", "support"]], 7)
P("Macro average gives both classes equal weight; weighted average weights by class size and so leans towards the "
  "larger 'no condition' class (74%). Predicting 'no condition' for every record would give 73.8% accuracy but "
  "zero recall, so precision, recall and F1 of class 1 are the main measures.")
P("95% bootstrap confidence intervals for test F1 (1,000 resamples):")
table(read("26_TestF1_95CI"), 8)
P("McNemar's test comparing the final model with the others:")
table(read("27_McNemar"), 8)
figure("10_roc", "ROC curves, test set")
figure("11_confusion", "Confusion matrices, test set")
figure("12_model_comparison", "Test scores; dashed line at 0.80")

H("8. Final model: tuned Random Forest", 1)
table(read("29_FinalModel"), 8)
P("It was selected on validation data by a rule written before testing: among models within 0.005 F1 of the best "
  "validation F1, take the fastest. Test results: accuracy 0.952, precision 0.913, recall 0.903, F1 0.908, "
  "ROC-AUC 0.991. It is not the highest test F1 (Stacking is), but the difference is not clearly significant "
  "and a single forest is simpler.")
figure("13_importance", "Permutation importance on validation data")
P("TSH, T3, TT4 and FTI matter most, which agrees with the clinical background in section 1.")
H("Limitations", 2)
bullets(["The diagnostic comments were probably assigned using these same test values, so tree models may be "
         "re-learning the laboratory's rules. Scores should not be read as independent diagnostic ability.",
         "Data are from the 1980s and from one institute.",
         "Class 1 mixes several different conditions and comments.",
         "Not validated clinically."])
H("Future improvements", 2)
bullets(["Predict the diagnosis group (multi-class).", "Validate on newer data from another laboratory.",
         "Calibrate probabilities and set the threshold from the cost of a missed case.",
         "Try gradient boosting."])
H("References", 1)
bullets(["Quinlan, J. R. Thyroid Disease [dataset]. UCI Machine Learning Repository. DOI 10.24432/C5D010. "
         "https://archive.ics.uci.edu/dataset/102/thyroid+disease",
         "Quinlan, J. R. (1986). Induction of decision trees. Machine Learning, 1, 81-106.",
         "Quinlan, J. R., Compton, P. J., Horn, K. A., and Lazarus, L. (1986). Inductive knowledge acquisition: "
         "a case study. Proc. Second Australian Conference on Applications of Expert Systems, Sydney.",
         "Patient.info. Thyroid function tests. https://patient.info/doctor/Thyroid-Function-Tests-(TFTs).htm",
         "UCLA Health. Normal thyroid hormone levels. "
         "https://www.uclahealth.org/endocrine-center/normal-thyroid-hormone-levels"])
doc.save(ROOT / "reports" / "Thyroid_Project_Report.docx")

doc = Document()
H, P = doc.add_heading, doc.add_paragraph
H("Viva notes", 0)
for q, a in [
    ("Project kya hai?", "Patient ki history aur blood test se pata karna ke record mein thyroid se related diagnosis/comment hai ya nahi."),
    ("Dataset?", "UCI Thyroid Disease (thyroid0387), Garvan Institute Sydney, 1984-87. 9,172 records, 29 features."),
    ("Target kaise banaya?", "Diagnosis '-' = 0 (koi masla nahi), koi bhi letter = 1. 26% class 1."),
    ("TSH, T3, T4 kya hain?", "TSH pituitary ka signal hai, T3 aur T4 thyroid ke hormones. TSH zyada aur hormone kam = hypo. TSH kam aur hormone zyada = hyper."),
    ("Missing values?", "TBG taqreeban sari missing thi, drop ki. Baqi mein median. Mean, median, KNN compare kiye, farq bohat kam tha."),
    ("Outliers kyun nahi hataye?", "Bohat bari TSH value hi bimari ka signal hai. Capping karne se scores gir gaye."),
    ("Kaunsa scaling?", "Standardisation. KNN aur SVM ko zaroorat hai, trees ko nahi."),
    ("Epochs kaise select kiye?", "Neural net ko 200 epochs chalaya, jahan validation loss sab se kam tha (56) woh liya. KNN, SVM, trees mein epochs nahi hote."),
    ("Final model aur score?", "Random Forest: accuracy 95.2%, precision 91.3%, recall 90.3%, F1 90.8%."),
    ("Confusion matrix?", "Reports ke 24_TestResults / confusion figure mein TN, FP, FN, TP dekhein. FN woh patients hain jo chhoot gaye."),
    ("Random Forest hi kyun?", "Validation F1 sab se behtar (barabar walon mein tez). Stacking test par thora aagay tha lekin farq significant nahi (p=0.057)."),
    ("Logistic Regression kamzor kyun?", "Woh seedhi line banata hai. Yahan hormone ka bohat kam aur bohat zyada dono abnormal hain."),
    ("Naive Bayes kamzor kyun?", "Features ko independent aur Gaussian maanta hai. TSH, T3, T4 aapas mein jure hain aur skewed hain."),
    ("Random Forest kya hai?", "Bohat se decision trees, har ek alag data sample aur features par; sab ka average."),
    ("Data leakage?", "Split pehle; imputer, encoder, scaler, selection sirf train par. Test aakhir mein."),
    ("Accuracy kyun kaafi nahi?", "Sab ko 'no condition' bolo to 73.8% accuracy, lekin ek bhi mareez nahi pakra jayega."),
    ("Sab se bari limitation?", "Diagnosis shayad inhi test values se lagaye gaye the, to model lab ke rules dobara seekh raha ho sakta hai. Data purana bhi hai."),
]:
    H(q, 2)
    P(a)
doc.save(ROOT / "reports" / "Viva_Notes.docx")
print("ok")
