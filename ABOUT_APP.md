# 🩺 Diabetes Risk Predictor — Team 56

Final exam app for **Introduction to Machine Learning**. The app predicts whether a patient is
likely to have **diabetes (1)** or **no diabetes (0)** from 8 medical measurements
(Pima Indians Diabetes Database, 768 patients).

- **Model:** Logistic Regression (`random_state=511`) in a scikit-learn Pipeline:
  zeros → NaN → `pregnancies_per_Age` feature → train-median imputation → StandardScaler → LR
- **Test accuracy:** 75.97% · **Weighted F1:** 75.70% · **5-fold CV:** 77.04% ± 2.57%
- **Confusion matrix (154 test patients):** TN 83 · FP 16 · FN 21 · TP 34
- The app **loads `model.joblib`** and never retrains.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `model.joblib` | Saved trained pipeline |
| `features.py` | Preprocessing step used by the pipeline (needed to load the model) |
| `train_model.py` | Trains once and saves `model.joblib` + `metrics.json` (80/20 split, random_state=42) |
| `metrics.json` | Test metrics shown in the app |
| `diabetes.csv` | Dataset (for training and the Data insights tab) |
| `static/` | JUZ40 fonts |
| `.streamlit/config.toml` | Theme and fonts |
| `requirements.txt` | Libraries (scikit-learn 1.9.1, same as the notebook) |

## Run locally (backup for the demo)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Demo examples
| | Pregn. | Glucose | BP | Skin | Insulin | BMI | DPF | Age | Result |
|---|---|---|---|---|---|---|---|---|---|
| Patient A | 6 | 148 | 72 | 35 | 0 | 33.6 | 0.627 | 50 | Diabetes, 74.8% |
| Patient B | 1 | 85 | 66 | 29 | 0 | 26.6 | 0.351 | 31 | No diabetes, 4.4% |
| Patient C | 0 | 137 | 40 | 35 | 168 | 43.1 | 2.288 | 33 | Diabetes, 87.9% |

Team: Salim Tokhtobayev (24B070520) · Ернар Әбдіжәлелұлы (24B032169) · Әміре Әбдіқадыр (23B031527)

*For educational use only — not medical advice.*
