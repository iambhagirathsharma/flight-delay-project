"""
STEP 3: Upgraded Model Training Script (train.py)
-------------------------------------------------
Trains 3 classification models (Logistic Regression, Random Forest, Gradient Boosting)
and exports metrics, evaluation plots, best model pipeline, and test evaluation data
for live interactive threshold tuning in the Model Lab.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)

# Constants & Paths
DATA_PATH = "data/clean_flights.csv"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

METRICS_PATH = os.path.join(OUTPUTS_DIR, "metrics.csv")
MODEL_PATH = os.path.join(OUTPUTS_DIR, "model.pkl")
EVAL_DATA_PATH = os.path.join(OUTPUTS_DIR, "test_eval_data.joblib")
CM_PLOT_PATH = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
ROC_PLOT_PATH = os.path.join(OUTPUTS_DIR, "roc_curve.png")
FI_PLOT_PATH = os.path.join(OUTPUTS_DIR, "feature_importance.png")

def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Cleaned dataset missing at {DATA_PATH}. Run data_prep.py first.")

    df = pd.read_csv(DATA_PATH)
    feature_cols = ['hour', 'day_of_week', 'month', 'distance', 'airline', 'origin_airport']
    X = df[feature_cols].copy()
    y = df['delayed'].values

    print(f"Loaded clean dataset with {len(df):,} rows.")
    print(f"Class imbalance ratio (Delayed / Total): {y.mean()*100:.2f}%")
    return X, y, feature_cols

def build_preprocessor(categorical_cols, numeric_cols):
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
    )
    return preprocessor

def evaluate_model(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n--- {model_name} Evaluation ---")
    print(f"  Accuracy:  {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    return {
        'Model': model_name,
        'Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1_Score': round(f1, 4),
        'ROC_AUC': round(auc, 4),
        'y_pred': y_pred,
        'y_prob': y_prob
    }

def plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    
    for i, res in enumerate(results):
        cm = confusion_matrix(y_test, res['y_pred'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['On-Time', 'Delayed'])
        disp.plot(ax=axes[i], cmap='Blues', values_format='d')
        axes[i].set_title(f"Confusion Matrix:\n{res['Model']}", fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to {CM_PLOT_PATH}")

def plot_roc_curves(results, y_test):
    plt.figure(figsize=(8, 6))
    
    for res in results:
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        plt.plot(fpr, tpr, label=f"{res['Model']} (AUC = {res['ROC_AUC']:.4f})", linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance Baseline (AUC = 0.50)', linewidth=1.5)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(ROC_PLOT_PATH, dpi=300)
    plt.close()
    print(f"Saved ROC curve plot to {ROC_PLOT_PATH}")

def plot_feature_importance(rf_pipeline, categorical_cols, numeric_cols):
    rf_model = rf_pipeline.named_steps['classifier']
    preprocessor = rf_pipeline.named_steps['preprocessor']
    
    cat_encoder = preprocessor.named_transformers_['cat']
    encoded_cat_cols = cat_encoder.get_feature_names_out(categorical_cols)
    all_feature_names = list(numeric_cols) + list(encoded_cat_cols)

    importances = rf_model.feature_importances_
    df_fi = pd.DataFrame({
        'Feature': all_feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_fi, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
    plt.title('Top 15 Feature Importances (Random Forest)', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(FI_PLOT_PATH, dpi=300)
    plt.close()
    print(f"Saved feature importance plot to {FI_PLOT_PATH}")

def main():
    print("=" * 60)
    print("STEP 3: Model Training (Logistic Reg, Random Forest, Gradient Boosting)")
    print("=" * 60)

    X, y, feature_cols = load_data()
    categorical_cols = ['airline', 'origin_airport']
    numeric_cols = ['hour', 'day_of_week', 'month', 'distance']

    print("Performing 80/20 stratified Train/Test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(categorical_cols, numeric_cols)

    # Define 3 Classifiers
    log_reg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    rand_forest = RandomForestClassifier(
        class_weight='balanced', n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
    )
    grad_boost = HistGradientBoostingClassifier(
        class_weight='balanced', max_iter=100, max_depth=6, random_state=42
    )

    pipelines = {
        'Logistic Regression': Pipeline([('preprocessor', preprocessor), ('classifier', log_reg)]),
        'Random Forest': Pipeline([('preprocessor', preprocessor), ('classifier', rand_forest)]),
        'Gradient Boosting': Pipeline([('preprocessor', preprocessor), ('classifier', grad_boost)])
    }

    results = []
    trained_pipelines = {}
    probs_dict = {}

    for name, pipe in pipelines.items():
        print(f"\nTraining {name}...")
        pipe.fit(X_train, y_train)
        res = evaluate_model(pipe, X_test, y_test, model_name=name)
        results.append(res)
        trained_pipelines[name] = pipe
        probs_dict[name] = res['y_prob']

    # Export comparison metrics CSV
    df_metrics = pd.DataFrame([
        {
            'Model': r['Model'],
            'Accuracy': r['Accuracy'],
            'Precision': r['Precision'],
            'Recall': r['Recall'],
            'F1_Score': r['F1_Score'],
            'ROC_AUC': r['ROC_AUC']
        }
        for r in results
    ])
    df_metrics.to_csv(METRICS_PATH, index=False)
    print(f"\nMetrics saved to {METRICS_PATH}:")
    print(df_metrics.to_string(index=False))

    # Save diagnostic plots
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_feature_importance(trained_pipelines['Random Forest'], categorical_cols, numeric_cols)

    # Export test evaluation data for live threshold slider in Model Lab
    test_eval_data = {
        'y_test': y_test,
        'probs_dict': probs_dict
    }
    joblib.dump(test_eval_data, EVAL_DATA_PATH)
    print(f"Saved test evaluation data to {EVAL_DATA_PATH}")

    # Export best model by F1 Score
    best_res = max(results, key=lambda x: x['F1_Score'])
    best_model_name = best_res['Model']
    best_pipeline = trained_pipelines[best_model_name]

    print(f"\nSelecting Best Model: [{best_model_name}] (F1 Score = {best_res['F1_Score']:.4f})")
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Best model pipeline saved to {MODEL_PATH}")
    print("=" * 60)

if __name__ == "__main__":
    main()
