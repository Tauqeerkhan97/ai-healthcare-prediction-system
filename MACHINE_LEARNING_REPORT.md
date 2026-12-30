# Machine Learning Report — UCI Early Stage Diabetes Risk Prediction

> **Educational prototype only** — not intended for real-world medical diagnosis.

## 1. Problem & Dataset
- **Dataset**: UCI Machine Learning Repository — *Early Stage Diabetes Risk Prediction Dataset* (CC BY 4.0).
- **Samples**: 520 instances, 16 input features (`Age`, `Gender`, and 14 binary clinical symptoms), 0 missing values.
- **Class Balance**: 320 `Positive` (61.5%) vs. 200 `Negative` (38.5%).
- **Duplicate Note**: 269 duplicate symptom profiles exist in the raw UCI dataset (common in binary symptom questionnaires).

## 2. Leakage-Free Preprocessing & Splitting
- **Split**: Stratified 70% Train (364) / 15% Validation (78) / 15% Test (78), `random_state=42`.
- **Pipeline**: `ColumnTransformer` applying `StandardScaler` to `Age` and `OneHotEncoder(drop="if_binary")` to `Gender` and the 14 binary symptom columns.
- **Leakage Prevention**: Fitted **strictly on the 364 training samples** and applied to validation and held-out test samples. Hyperparameter tuning used 5-fold `StratifiedKFold` CV (`scoring="f1"`) on the training set only.

## 3. Algorithms & Tuned Hyperparameters
| Model | Purpose | Best Tuned Parameters |
|---|---|---|
| **Logistic Regression** | Linear baseline | `C=10.0`, `class_weight="balanced"` |
| **Decision Tree** | Interpretable baseline | `max_depth=8`, `min_samples_leaf=1` |
| **Random Forest** | Bagged ensemble | `n_estimators=50`, `max_depth=8` |
| **SVM (RBF)** | Margin-based classifier | `C=10.0`, `kernel="rbf"`, `gamma="auto"` |
| **KNN** | Distance-based classifier | `n_neighbors=3`, `metric="manhattan"` |

## 4. Held-Out Test Set Results (n = 78)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.8718 | 0.9318 | 0.8542 | 0.8913 | 0.9646 | `[[27, 3], [7, 41]]` |
| **Decision Tree** | **0.9744** | 0.9600 | **1.0000** | **0.9796** | 0.9667 | `[[28, 2], [0, 48]]` |
| **Random Forest** | **0.9744** | 0.9792 | 0.9792 | 0.9792 | **0.9979** | `[[29, 1], [1, 47]]` |
| **SVM (RBF)** | 0.9359 | 0.9574 | 0.9375 | 0.9474 | 0.9944 | `[[28, 2], [3, 45]]` |
| **KNN** | 0.9487 | **1.0000** | 0.9167 | 0.9565 | 0.9660 | `[[30, 0], [4, 44]]` |

*(For comparison, the Deep Learning ANN on the exact same test split achieved Accuracy = 0.9487, F1 = 0.9583, ROC-AUC = 0.9958.)*

## 5. Key Findings & Limitations
- **Random Forest** achieved the strongest overall balance (`F1 = 0.9792`, `ROC-AUC = 0.9979`, only 2 total errors out of 78 test cases).
- **Tree-based models** (`Decision Tree`, `Random Forest`) outperformed linear `Logistic Regression` (`F1 = 0.8913`), indicating non-linear symptom interactions (e.g., `Polyuria` + `Polydipsia` + `Age`).
- **Limitations**: Small dataset (520 rows) with 269 duplicate symptom profiles; models are trained on questionnaire symptoms rather than lab biomarkers (HbA1c/fasting glucose).
