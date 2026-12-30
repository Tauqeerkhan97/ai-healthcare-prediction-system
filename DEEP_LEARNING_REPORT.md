# Deep Learning Report — ANN, CNN, and SimpleRNN

> **Educational prototype only** — not intended for real-world medical diagnosis.

## 1. Architecture Overview & Dataset Rationale
Three distinct Deep Learning architectures were trained on three modality-appropriate public healthcare datasets:
1. **ANN / MLP** → Structured tabular symptoms (*UCI Early Stage Diabetes*, 520 instances).
2. **CNN** → Spatial medical imaging (*Chest X-Ray Pneumonia*, Kermany et al.).
3. **SimpleRNN** → Sequential time-series (*MIT-BIH Arrhythmia ECG*, PhysioNet).

---

## 2. Module 1: ANN / MLP (UCI Early Stage Diabetes)
- **Architecture**: `Input(16) → Dense(32, ReLU) → Dropout(0.2) → Dense(16, ReLU) → Dropout(0.1) → Dense(1, Sigmoid)`.
- **Training**: Adam (`lr=1e-3`), `binary_crossentropy`, 80 epochs (`EarlyStopping(patience=10)`), exact same 364/78/78 stratified split as Classical ML.
- **Held-Out Test Results (n = 78)**:
  - **Accuracy**: `0.9487` | **Precision**: `0.9583` | **Recall**: `0.9583` | **F1-Score**: `0.9583` | **ROC-AUC**: `0.9958`
  - **Confusion Matrix**: `[[28, 2], [2, 46]]`
- **Comparison vs. Classical ML**: The ANN matched KNN in accuracy (`0.9487`), outperformed Logistic Regression (`0.8718`) and SVM (`0.9359`), and achieved near-perfect ranking (`ROC-AUC = 0.9958`), just behind Random Forest (`F1 = 0.9792`, `ROC-AUC = 0.9979`).

---

## 3. Module 2: CNN (Chest X-Ray Pneumonia)
- **Mode**: **CPU-Friendly Subset (`subset_mode = true`, 900 images)** — Train: 540, Val: 180, Test: 180 (`128×128×3` RGB), group-split with zero overlap. Augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`) applied strictly during training.
- **Architecture**: 3 × `[Conv2D(32/64/128) → BatchNorm → MaxPool2D]` → `GlobalAveragePooling2D → Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)`.
- **Held-Out Test Results (n = 180, subset)**:
  - **Accuracy**: `0.7389` | **Precision**: `0.7389` | **Recall**: `1.0000` | **F1-Score**: `0.8498` | **ROC-AUC**: `0.7471`
  - **Confusion Matrix**: `[[0, 47], [0, 133]]`
  - **Per-Class Metrics**: `NORMAL` (P=0.0, R=0.0, F1=0.0, support=47); `PNEUMONIA` (P=0.7389, R=1.0, F1=0.8498, support=133).
- **Honest Diagnosis**: On this 540-image CPU subset over 10 epochs, training accuracy rose to `0.8741` (`loss=0.2694`), but the model collapsed to predicting the majority `PNEUMONIA` class on validation/test (`val_acc=0.7389`), even though ranking (`ROC-AUC = 0.7471`) improved above random. Training on the full 5,856-image dataset or using transfer learning (e.g., `MobileNetV2`) on GPU is recommended for production-grade class separation:
  ```powershell
  python training\cnn\train_cnn.py --epochs 15
  ```

---

## 4. Module 3: SimpleRNN (MIT-BIH Arrhythmia ECG)
- **Mode**: **CPU-Friendly Subset (`subset_mode = true`, max 400 beats/record across 19 records)** — Train: 4,000 beats (10 patients), Val: 1,600 beats (4 patients), Test: 2,000 beats (5 patients).
- **Leakage Prevention**: Strict **inter-patient** split by record ID; each `180`-sample beat window is z-score normalized independently.
- **Architecture**: `Input(180, 1) → SimpleRNN(48, return_sequences=True) → Dropout(0.2) → SimpleRNN(24) → Dropout(0.2) → Dense(24, ReLU) → Dense(3, Softmax)`.
- **Held-Out Test Results (n = 2,000, inter-patient subset)**:
  - **Accuracy**: `0.6875` | **Macro Precision**: `0.4309` | **Macro Recall**: `0.4565` | **Macro F1**: `0.4084` | **Weighted F1**: `0.7007` | **OvR ROC-AUC**: `0.7615`
  - **Per-Class Metrics**:
    - `Normal (N)` (n=1500): P=0.9273, R=0.8413, F1=0.8822
    - `Supraventricular (S)` (n=296): P=0.1910, R=0.0574, F1=0.0883
    - `Ventricular (V)` (n=204): P=0.1745, R=0.4706, F1=0.2546
  - **Confusion Matrix**: `[[1262, 51, 187], [12, 17, 267], [87, 21, 96]]`
- **Key Insight**: Validation accuracy peaked at `0.9681` (Epoch 8), whereas inter-patient test accuracy was `0.6875`—highlighting how ECG morphology varies across unseen patients and why minority ectopic beats (`S`, `V`) require all 48 MIT-BIH records (or focal loss / 1D-CNN+RNN hybrid) for stronger inter-patient generalization:
  ```powershell
  python training\download_datasets.py --dataset mitdb
  python training\rnn\train_rnn.py --epochs 20
  ```
