
# ============================================================
# BANK CUSTOMER CHURN PREDICTION
# Complete End-to-End Machine Learning Project
# Dataset: European_Bank_cleaned.csv
# ============================================================

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from sklearn.inspection import (
    permutation_importance,
    PartialDependenceDisplay
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

from pathlib import Path

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_PATH = BASE_DIR / "European_Bank_cleaned.csv"

ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
THRESHOLD = 0.50

print("Project directory:", BASE_DIR)
print("Dataset path:", DATA_PATH)
print("Dataset exists:", DATA_PATH.exists())
print("Artifacts directory:", ARTIFACT_DIR)


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place European_Bank_cleaned.csv "
            "in the project folder."
        )

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully!")

    print("Dataset shape:", df.shape)

    # Required target column
    if "Exited" not in df.columns:
        raise ValueError(
            "Target column 'Exited' is missing."
        )

    if df["Exited"].isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    # Target must contain binary values
    if not set(df["Exited"].unique()).issubset({0, 1}):
        raise ValueError(
            "Exited must contain only 0 and 1."
        )

    # Check for duplicate rows without modifying the dataset
    print("Duplicate rows:", df.duplicated().sum())

    # Remove identifiers and constant Year column
    columns_to_remove = [
        "RowNumber",
        "CustomerId",
        "Surname",
        "Year"
    ]

    df = df.drop(
        columns=columns_to_remove,
        errors="ignore"
    )

    print("Columns used after excluding identifiers:", len(df.columns) - 1)

    return df


# ============================================================
# 3. PREPARE FEATURES AND TARGET
# ============================================================

def prepare_data(df):

    X = df.drop(columns=["Exited"])

    y = df["Exited"].astype(int)

    # Identify categorical columns
    categorical_columns = [
        col for col in ["Geography", "Gender"]
        if col in X.columns
    ]

    # Identify numerical columns
    numerical_columns = [
        col for col in X.columns
        if col not in categorical_columns
    ]

    # Check unexpected non-numeric columns
    unexpected_columns = [
        col for col in numerical_columns
        if not pd.api.types.is_numeric_dtype(X[col])
    ]

    if unexpected_columns:
        raise ValueError(
            "Unexpected non-numeric columns: "
            f"{unexpected_columns}"
        )

    print("\nNumerical Features:")
    print(numerical_columns)

    print("\nCategorical Features:")
    print(categorical_columns)

    return X, y, numerical_columns, categorical_columns


# ============================================================
# 4. BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(
    numerical_columns,
    categorical_columns
):

    # Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )

    ])

    # Categorical preprocessing
    try:

        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

    except TypeError:

        # Compatibility with older scikit-learn versions
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )

    categorical_pipeline = Pipeline(steps=[

        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        (
            "encoder",
            encoder
        )

    ])

    transformers = [

        (
            "num",
            numerical_pipeline,
            numerical_columns
        )

    ]

    if categorical_columns:

        transformers.append(

            (
                "cat",
                categorical_pipeline,
                categorical_columns
            )

        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor


# ============================================================
# 5. DEFINE MACHINE LEARNING MODELS
# ============================================================

def build_models():

    models = {

        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "DecisionTree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            random_state=RANDOM_STATE
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "GradientBoosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )

    }

    # Optional XGBoost
    try:

        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1
        )

        print("\nXGBoost model added successfully.")

    except ImportError:

        print(
            "\nXGBoost is not installed. "
            "Skipping optional XGBoost model."
        )

    return models


# ============================================================
# 6. CREATE COMPLETE ML PIPELINE
# ============================================================

def create_pipeline(model, preprocessor):

    pipeline = Pipeline(steps=[

        ("preprocessor", preprocessor),

        ("classifier", model)

    ])

    return pipeline


# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

def evaluate_model(
    name,
    estimator,
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test,
    cv
):

    print(f"\nTraining {name}...")

    pipeline = create_pipeline(
        estimator,
        preprocessor
    )

    # Cross-validation
    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    # Train model
    pipeline.fit(
        X_train,
        y_train
    )

    # Predict probabilities
    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    # Predict classes
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # Evaluation metrics
    metrics = {

        "Model": name,

        "CV_ROC_AUC": round(
            cv_scores.mean(), 4
        ),

        "CV_ROC_AUC_STD": round(
            cv_scores.std(), 4
        ),

        "Accuracy": round(
            accuracy_score(
                y_test, predictions
            ), 4
        ),

        "Precision": round(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ), 4
        ),

        "Recall": round(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ), 4
        ),

        "F1_Score": round(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ), 4
        ),

        "ROC_AUC": round(
            roc_auc_score(
                y_test,
                probabilities
            ), 4
        )

    }

    print(
        f"{name} completed. "
        f"Cross-validation ROC-AUC: {cv_scores.mean():.4f}"
    )

    return pipeline, metrics


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

def compare_models(results):

    metrics_df = pd.DataFrame(results)

    # Select based on cross-validation ROC-AUC
    metrics_df = metrics_df.sort_values(
        by="CV_ROC_AUC",
        ascending=False
    ).reset_index(drop=True)

    metrics_df.to_csv(
        ARTIFACT_DIR / "model_metrics.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        metrics_df.to_string(index=False)
    )

    return metrics_df


# ============================================================
# 9. ROC CURVE VISUALIZATION
# ============================================================

def generate_roc_curves(
    fitted_models,
    X_test,
    y_test
):

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for name, pipeline in fitted_models.items():

        RocCurveDisplay.from_estimator(
            pipeline,
            X_test,
            y_test,
            name=name,
            ax=ax
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title(
        "ROC Curve Comparison - Bank Customer Churn"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.legend(loc="lower right")

    ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "roc_curves.png",
        dpi=150
    )

    plt.close(fig)

    print("\nROC curves saved successfully.")


# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

def generate_confusion_matrix(
    best_model,
    X_test,
    y_test
):

    predictions = (
        best_model.predict_proba(X_test)[:, 1]
        >= THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Retained",
            "Churned"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(
        "Confusion Matrix - Best Churn Model"
    )

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)

    print("\nConfusion matrix saved successfully.")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Retained",
                "Churned"
            ],
            zero_division=0
        )
    )


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

def generate_feature_importance(
    best_model,
    X_test,
    y_test
):

    print("\nCalculating feature importance...")

    # Permutation importance on original input columns
    importance = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    importance_df = pd.DataFrame({

        "Feature": X_test.columns,

        "Importance": importance.importances_mean,

        "Importance_STD": importance.importances_std

    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df.to_csv(
        ARTIFACT_DIR / "feature_importance.csv",
        index=False
    )

    # Top 15 features
    top_features = (
        importance_df.head(15)
        .sort_values("Importance")
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    ax.set_title(
        "Top 15 Feature Importance"
    )

    ax.set_xlabel(
        "Mean Decrease in ROC-AUC After Permutation"
    )

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "feature_importance.png",
        dpi=150
    )

    plt.close(fig)

    print("\nFeature importance saved successfully.")

    print(
        importance_df.head(10).to_string(index=False)
    )

    return importance_df


# ============================================================
# 12. PARTIAL DEPENDENCE PLOTS
# ============================================================

def generate_pdp(
    best_model,
    X_test
):

    print("\nGenerating Partial Dependence Plots...")

    pdp_features = [

        col for col in [
            "Age",
            "Balance",
            "NumOfProducts",
            "IsActiveMember"
        ]

        if col in X_test.columns

    ]

    if not pdp_features:

        print("No suitable PDP features found.")

        return

    sample_size = min(
        1000,
        len(X_test)
    )

    X_sample = X_test.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    try:

        PartialDependenceDisplay.from_estimator(
            best_model,
            X_sample,
            pdp_features
        )

        plt.suptitle(
            "Partial Dependence - Bank Customer Churn"
        )

        plt.tight_layout()

        plt.savefig(
            ARTIFACT_DIR / "pdp_plots.png",
            dpi=150
        )

        plt.close()

        print("PDP plots saved successfully.")

    except Exception as error:

        print(
            f"PDP generation skipped: {error}"
        )


# ============================================================
# 13. SHAP EXPLAINABILITY
# ============================================================

def generate_shap(
    best_model,
    X_test
):

    print("\nGenerating SHAP analysis...")

    try:

        import shap

        # Transform input using fitted preprocessor
        preprocessor = best_model.named_steps[
            "preprocessor"
        ]

        classifier = best_model.named_steps[
            "classifier"
        ]

        X_transformed = preprocessor.transform(
            X_test
        )

        if hasattr(X_transformed, "toarray"):

            X_transformed = X_transformed.toarray()

        X_transformed = np.asarray(
            X_transformed
        )

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        # Use smaller samples for faster SHAP computation
        background_size = min(
            100,
            len(X_transformed)
        )

        explanation_size = min(
            300,
            len(X_transformed)
        )

        background = X_transformed[
            :background_size
        ]

        explain_data = X_transformed[
            :explanation_size
        ]

        # Create explainer
        explainer = shap.Explainer(
            classifier,
            background,
            feature_names=feature_names
        )

        shap_values = explainer(
            explain_data
        )

        values = shap_values.values

        # Handle older SHAP output formats
        if isinstance(values, list):

            values = values[-1]

        if values.ndim == 3:

            values = values[:, :, -1]

        # SHAP summary plot
        shap.summary_plot(
            values,
            explain_data,
            feature_names=feature_names,
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            ARTIFACT_DIR / "shap_summary.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

        print("SHAP analysis completed successfully.")

    except ImportError:

        print(
            "SHAP is not installed. "
            "Skipping optional SHAP analysis."
        )

    except Exception as error:

        print(
            f"SHAP analysis skipped: {error}"
        )


# ============================================================
# 14. SAVE BEST MODEL AND PREDICTIONS
# ============================================================

def save_model_and_predictions(
    best_model,
    best_name,
    X_test,
    y_test
):

    # Save model
    model_path = (
        ARTIFACT_DIR / "best_churn_model.joblib"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print(
        f"\nBest model saved: {model_path}"
    )

    # Predict probabilities
    probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # Save predictions
    prediction_df = pd.DataFrame({

        "Actual_Exited": y_test.values,

        "Predicted_Exited": predictions,

        "Churn_Probability": probabilities

    })

    prediction_df.to_csv(
        ARTIFACT_DIR / "test_predictions.csv",
        index=False
    )

    print("Test predictions saved successfully.")

    # Save best model name
    with open(
        ARTIFACT_DIR / "best_model_name.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(best_name)


# ============================================================
# 15. MAIN PROJECT EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 60)

    print("BANK CUSTOMER CHURN PREDICTION PROJECT")

    print("=" * 60)

    # Step 1: Load Dataset
    df = load_dataset()

    # Step 2: Prepare Data
    X, y, numerical_columns, categorical_columns = (
        prepare_data(df)
    )

    print("\nChurn Distribution:")

    print(
        y.value_counts().rename({
            0: "Retained Customers",
            1: "Churned Customers"
        })
    )

    print(
        f"\nChurn Rate: {y.mean() * 100:.2f}%"
    )

    # Step 3: Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE

    )

    print("\nTraining Records:", len(X_train))

    print("Testing Records:", len(X_test))

    # Step 4: Preprocessing
    preprocessor = build_preprocessor(
        numerical_columns,
        categorical_columns
    )

    # Step 5: Cross Validation
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Step 6: Build Models
    models = build_models()

    results = []

    fitted_models = {}

    # Step 7: Train and Evaluate
    for name, estimator in models.items():

        pipeline, metrics = evaluate_model(

            name,
            estimator,
            preprocessor,
            X_train,
            X_test,
            y_train,
            y_test,
            cv

        )

        results.append(metrics)

        fitted_models[name] = pipeline

    # Step 8: Compare Models
    metrics_df = compare_models(results)

    # Step 9: Select Best Model
    best_name = metrics_df.loc[
        0, "Model"
    ]

    best_model = fitted_models[
        best_name
    ]

    print("\n" + "=" * 60)

    print("BEST MODEL:", best_name)

    print("=" * 60)

    # Step 10: Save Model and Predictions
    save_model_and_predictions(
        best_model,
        best_name,
        X_test,
        y_test
    )

    # Step 11: ROC Curves
    generate_roc_curves(
        fitted_models,
        X_test,
        y_test
    )

    # Step 12: Confusion Matrix
    generate_confusion_matrix(
        best_model,
        X_test,
        y_test
    )

    # Step 13: Feature Importance
    generate_feature_importance(
        best_model,
        X_test,
        y_test
    )

    # Step 14: Partial Dependence
    generate_pdp(
        best_model,
        X_test
    )

    # Step 15: SHAP
    generate_shap(
        best_model,
        X_test
    )

    # Final Output
    print("\n" + "=" * 60)

    print("PROJECT COMPLETED SUCCESSFULLY!")

    print("Best Model:", best_name)

    print(
        "Best CV ROC-AUC:",
        metrics_df.loc[0, "CV_ROC_AUC"]
    )

    print(
        "Artifacts Location:",
        ARTIFACT_DIR.resolve()
    )

    print("=" * 60)


# ============================================================
# 16. RUN PROJECT
# ============================================================

if __name__ == "__main__":

    main()
