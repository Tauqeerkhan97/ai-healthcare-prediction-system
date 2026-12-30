# Dataset Setup Guide (Sources, Licenses & Leakage Prevention)

All datasets used in this educational prototype are publicly available under open academic/attribution licenses. Raw datasets are excluded from Git (see `.gitignore`) and stored locally under `datasets/`.

---

## 1. Tabular Dataset (ML + ANN): UCI Early Stage Diabetes Risk Prediction
- **Source**: UCI Machine Learning Repository — [Early Stage Diabetes Risk Prediction Dataset](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset)
- **Original Authors**: M. M. Faniqul Islam, Rahatara Ferdousi, Sadikur Rahman, Humayra Yasmin Bushra (2020)
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Samples & Features**: 520 instances, 16 features (`Age`, `Gender`, `Polyuria`, `Polydipsia`, `sudden weight loss`, `weakness`, `Polyphagia`, `Genital thrush`, `visual blurring`, `Itching`, `Irritability`, `delayed healing`, `partial paresis`, `muscle stiffness`, `Alopecia`, `Obesity`) and binary target `class` (`Positive`, `Negative`).
- **Leakage Prevention**: Stratified train/validation/test split (70% / 15% / 15%). All encoders and scalers (`StandardScaler` for `Age`, binary encoding for categorical symptoms) are fitted **only on the training split** and applied to validation/test splits.
- **Automated Download**: `python training/download_datasets.py --dataset diabetes`

---

## 2. Image Dataset (CNN): Chest X-Ray Images (Pneumonia)
- **Source**:
  - Kaggle mirror: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
  - Primary academic archive (direct download, no Kaggle token needed): Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), *"Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification"*, Mendeley Data, V2 — `https://data.mendeley.com/datasets/rscbjbr9sj/2`
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Classes**: `NORMAL` vs `PNEUMONIA` (pediatric chest X-ray radiographs).
- **Leakage Prevention**: Filenames in this dataset follow `person<ID>_bacteria_<num>.jpeg` or `person<ID>_virus_<num>.jpeg` for pneumonia cases (and `IM-<ID>-<num>.jpeg` / `NORMAL2-IM-<ID>-<num>.jpeg` for normal cases). Our preparation script extracts patient/image-series IDs and performs **group-aware stratified splitting (`StratifiedGroupKFold` / group split)** so images from the same patient ID never appear in both train and validation/test sets. Data augmentation is applied **only** to the training set.
- **CPU-Friendly Subset**: For fast demonstration on CPU-only machines, `training/cnn/train_cnn.py` supports `--subset-size` (e.g., 400–600 images) and `--epochs`, clearly tagging the resulting metrics with `subset_mode: true`. Run without `--subset-size` for full dataset training.

---

## 3. Sequence Dataset (SimpleRNN): MIT-BIH Arrhythmia Database
- **Source**: PhysioNet — [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/)
- **Original Authors**: Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database*. IEEE Eng in Med and Biol 20(3):45-50 (May-June 2001).
- **License**: Open Data Commons Attribution License v1.0 (ODC-By 1.0)
- **Signal Details**: Two-channel ambulatory ECG recordings digitized at 360 Hz, with beat-by-beat annotations. We extract fixed-length 180-sample (~0.5 s) centered heartbeat windows from Lead MLII and map AAMI beat classes (`N`: Normal, `S`: Supraventricular ectopic, `V`: Ventricular ectopic, `F`: Fusion, `Q`: Unknown/Paced — or binary/5-class AAMI mapping).
- **Leakage Prevention**: Records correspond to distinct patients (with records `201` and `202` from the same subject). We split strictly by **patient/record ID** (never mixing beats from the same patient across train, validation, and test sets), following the standard inter-patient evaluation paradigm.
- **Automated Download**: `wfdb` fetches records directly from PhysioNet (`pn_dir='mitdb'`) into `datasets/mitdb/`. Subset mode selects a representative set of records across train/val/test patients and clearly labels metrics as subset results.
