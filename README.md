# Heart Disease Prediction — End-to-End ML Project

## Project Structure
```
project/
├── data/                        # Raw data + EDA plots (auto-generated)
├── models/                      # Saved model, scaler, feature names
├── notebooks/
│   └── eda_and_training.py      # EDA + training pipeline
├── templates/
│   └── index.html               # HTML frontend
├── app.py                       # Flask backend
├── requirements.txt
└── README.md
```

## Dataset
UCI Heart Disease dataset — loaded automatically via `sklearn.datasets.fetch_openml`.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run EDA + training (generates models/*.pkl)
cd notebooks
python eda_and_training.py

# 3. Start Flask app
cd ..
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Models Trained
| Model | Type |
|---|---|
| Logistic Regression | Native classifier |
| Ridge Classifier | Native classifier |
| Lasso | Regression → thresholded at 0.5 |
| ElasticNet | Regression → thresholded at 0.5 |

## Evaluation Metrics
- Accuracy, Precision, Recall, F1 Score
- Best model selected by highest Accuracy and saved as `models/model.pkl`

## Output Files
- `data/eda_overview.png` — EDA plots
- `data/model_comparison.png` — Model performance bar chart
- `models/model.pkl` — Best trained model
- `models/scaler.pkl` — Fitted StandardScaler
- `models/feature_names.pkl` — Feature column names (for form rendering)
