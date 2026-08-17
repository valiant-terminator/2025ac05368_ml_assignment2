# Breast Cancer Classification - Model Comparison & Streamlit Application

## a. Problem Statement

Breast cancer diagnosis relies on interpreting characteristics of cell nuclei from
a fine needle aspirate (FNA) of a breast mass. The goal of this project is to build
and compare multiple binary classification models that predict whether a tumor is
**malignant** or **benign** based on 30 numeric features computed from digitized
FNA images, and to expose the best-performing models through an interactive
Streamlit web application for evaluation on new/held-out test data.

## b. Dataset Description

- **Name:** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Source:** UCI Machine Learning Repository 
- **Instances:** 569 
- **Features:** 30 numeric features values of 10 real-valued measurements
  per cell nucleus: radius, texture, perimeter, area, smoothness, compactness,
  concavity, concave points, symmetry, and fractal dimension.
- **Target:** Binary - '0 = malignant', '1 = benign'
- **Class balance:** 212 malignant / 357 benign 
- **Train/test split:** 80/20, stratified by class, `random_state=42`
  (114 rows in `test_data.csv`)
  
## c. GitHub Repository Link

https://github.com/valiant-terminator/2025ac05368_ml_assignment2

## d. Streamlit App URL:

https://2025ac05368-ml-assignment2.streamlit.app/

## e. Models Used

All 5 models were trained on the same 80% training split and evaluated on the
same 20% test split (`test_data.csv`).

| ML Model Name               | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|-----------------------------|----------|--------|-----------|--------|--------|--------|
| Logistic Regression         | 0.9825   | 0.9954 | 0.9861    | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree               | 0.9123   | 0.9157 | 0.9559    | 0.9028 | 0.9286 | 0.8174 |
| kNN                         | 0.9561   | 0.9788 | 0.9589    | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes                 | 0.9386   | 0.9878 | 0.9452    | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble)    | 0.9561   | 0.9931 | 0.9589    | 0.9722 | 0.9655 | 0.9054 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Best overall performer on this dataset. The 30 features are largely linearly separable once scaled, so a simple linear decision boundary fits very well - highest accuracy, AUC, and MCC of all 5 models, with no signs of overfitting. |
| Decision Tree | Weakest performer. A single unconstrained tree overfits the training data and doesn't generalize as smoothly as ensemble or margin-based methods - lowest AUC and MCC, visibly less confident probability estimates. |
| kNN | Strong, consistent performance after feature scaling. Distance-based classification works well here since malignant/benign cases form fairly well-separated clusters in feature space, though it lags slightly behind Logistic Regression. |
| Naive Bayes | Solid AUC despite its strong (and technically violated) feature-independence assumption - the 30 features are correlated (e.g. radius/perimeter/area). Accuracy/F1 are a bit lower than the top models because the independence assumption hurts precision more than ranking ability. |
| Random Forest (Ensemble) | Matches kNN on accuracy/F1 and posts the second-highest AUC of all models - bagging many trees fixes the single Decision Tree's overfitting problem. Slightly behind Logistic Regression here, but the most robust choice if the dataset were noisier or had more complex non-linear relationships. |
| **Overall Winner for this dataset** | **Logistic Regression** - top score on 5 of 6 metrics (tied for Recall/F1 with kNN and Random Forest). This reflects that the underlying classes are close to linearly separable in this feature space; on a messier or more non-linear dataset, Random Forest would likely be the safer pick. |

