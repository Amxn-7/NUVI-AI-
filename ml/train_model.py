"""
=============================================================================
NUVI - Machine Learning Intent Classifier Training Pipeline
=============================================================================
Academic Context (AI & Machine Learning Syllabus):
1. Supervised Learning:
   We provide labeled pairs (X = text command, y = intent). The algorithm learns
   a mapping function f(X) -> y to predict the intent of unseen user commands.

2. Why Numerical Feature Extraction (TF-IDF)?
   Traditional machine learning algorithms (like Logistic Regression) operate on
   mathematical vectors and matrices in Euclidean space, not raw text strings.
   TF-IDF converts textual data into numerical feature vectors while fitting
   strictly on training data to prevent data leakage.

3. Leakage-Free Evaluation Workflow:
   - Duplicate & near-duplicate inspection and removal before splitting
   - 80:20 stratified train/test split (train and test accuracy reported separately)
   - 5-Fold Stratified Cross-Validation via sklearn Pipeline (mean +/- std)
   - Evaluation on genuinely unseen real-world user commands (data/unseen_commands.csv)

4. Logistic Regression:
   Preserved Multinomial Logistic Regression classifier (C=5.0, solver='lbfgs',
   max_iter=1000, random_state=42).
=============================================================================
"""

from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .evaluate_model import (
    compute_classification_metrics,
    print_evaluation_block,
    run_stratified_cv,
    save_confusion_matrix_plot,
    verify_zero_overlap,
)
from .preprocess import clean_text, inspect_dataset_duplicates, preprocess_dataset


def train_intent_model(
    dataset_path: str = None,
    models_dir: str = None,
    unseen_dataset_path: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Executes the end-to-end Machine Learning training & evaluation workflow:
    Dataset Inspection -> Leakage-Free Deduplication -> 80/20 Stratified Split ->
    5-Fold Stratified CV -> TF-IDF + Logistic Regression Training ->
    Train/Test & Unseen Evaluation -> Confusion Matrices -> Model Persistence.
    """
    base_dir = Path(__file__).parent.parent
    dataset_path = Path(dataset_path) if dataset_path else (base_dir / "data" / "commands.csv")
    models_dir = Path(models_dir) if models_dir else (base_dir / "models")
    unseen_path = Path(unseen_dataset_path) if unseen_dataset_path else (base_dir / "data" / "unseen_commands.csv")
    models_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("NUVI Machine Learning Training & Realistic Evaluation")
    print("============================================================")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {dataset_path}")

    # 1. Load & Inspect Dataset for Duplicates / Similar Examples
    print(f"[Step 1] Loading dataset from: {dataset_path.name}")
    raw_df = pd.read_csv(dataset_path)
    audit = inspect_dataset_duplicates(raw_df, text_column="command", label_column="intent", similarity_threshold=0.70)
    print(f"         Raw samples               : {audit['raw_rows']}")
    print(f"         Missing-value rows        : {audit['missing_rows']}")
    print(f"         Exact duplicates          : {audit['clean_exact_duplicates']}")
    print(f"         Filler-equivalent dups    : {audit['filler_equivalent_duplicates']}")
    print(f"         High-similarity pairs     : {len(audit['near_duplicate_pairs'])} (cosine >= 0.70)")
    for score, lbl1, cmd1, lbl2, cmd2 in audit["near_duplicate_pairs"]:
        print(f"           - cos={score:.2f} | [{lbl1}] '{cmd1}' <-> [{lbl2}] '{cmd2}'")

    # 2. Clean & Deduplicate (Eliminating Near-Duplicate Leakage)
    print("\n[Step 2] Preprocessing & eliminating duplicate/near-duplicate leakage...")
    df = preprocess_dataset(
        raw_df,
        text_column="command",
        label_column="intent",
        remove_near_duplicates=True,
        similarity_threshold=0.70,
    )
    print(f"         Cleaned unique samples    : {len(df)}")
    print(f"         Intent classes ({df['intent'].nunique()})       : {sorted(df['intent'].unique())}")

    X = df["command"]
    y = df["intent"]

    # 3. 80:20 Stratified Train / Test Split
    print(f"\n[Step 3] Stratified {int((1-test_size)*100)}:{int(test_size*100)} train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(f"         Training Samples          : {len(X_train)}")
    print(f"         Testing Samples           : {len(X_test)}")
    verify_zero_overlap(X_train, X_test, label="20% test split")

    test_export_path = base_dir / "data" / "test_commands.csv"
    pd.DataFrame({"command": X_test, "intent": y_test}).to_csv(test_export_path, index=False)

    # 4. 5-Fold Stratified Cross-Validation (Pipeline prevents TF-IDF leakage across folds)
    print("\n[Step 4] Running 5-Fold Stratified Cross-Validation (leakage-free Pipeline)...")
    cv_results = run_stratified_cv(X, y, n_splits=5, random_state=random_state)
    fold_summary = ", ".join(f"{s * 100:.2f}%" for s in cv_results["fold_scores"])
    group_fold_summary = ", ".join(f"{s * 100:.2f}%" for s in cv_results["group_fold_scores"])
    print(f"         Row-Level Fold Accuracies : [{fold_summary}]")
    print(
        f"         Row-Level CV Accuracy     : {cv_results['mean_accuracy'] * 100:.2f}% "
        f"(+/- {cv_results['std_accuracy'] * 100:.2f}%)"
    )
    print(
        f"         Template-Grouped Folds    : [{group_fold_summary}] "
        f"({cv_results['group_count']} groups, zero template leakage)"
    )
    print(
        f"         Template-Grouped CV Acc   : {cv_results['group_mean_accuracy'] * 100:.2f}% "
        f"(+/- {cv_results['group_std_accuracy'] * 100:.2f}%)"
    )

    # 5. Feature Extraction (Fit Strictly on X_train) & Logistic Regression Training
    print("\n[Step 5] Fitting TF-IDF on training split only & training Logistic Regression...")
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"         Training Vocabulary Size  : {len(vectorizer.get_feature_names_out())}")

    # Preserved existing Logistic Regression model
    classifier = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        C=5.0,
        solver="lbfgs",
    )
    classifier.fit(X_train_tfidf, y_train)
    classes = list(classifier.classes_)

    # 6. Training vs Testing Accuracy & Evaluation Metrics
    y_train_pred = classifier.predict(X_train_tfidf)
    train_accuracy = float(accuracy_score(y_train, y_train_pred))

    y_test_pred = classifier.predict(X_test_tfidf)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, classes)

    print("\n[Step 6] Accuracy Comparison (Training vs Held-Out Test Split):")
    print(f"         Training Accuracy         : {train_accuracy * 100:.2f}% ({len(X_train)} samples)")
    print(f"         Testing Accuracy          : {test_metrics['accuracy'] * 100:.2f}% ({len(X_test)} samples)")

    print_evaluation_block(
        "Held-Out 20% Stratified Test Evaluation",
        test_metrics,
        classes,
        len(X_test),
    )

    test_cm_path = base_dir / "data" / "confusion_matrix.png"
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        classes,
        test_cm_path,
        title="Confusion Matrix - 20% Stratified Test Split",
    )
    print(f"\nSaved test confusion matrix to: {test_cm_path}")

    # 7. Evaluation on Genuinely Unseen User Commands
    unseen_metrics: Optional[dict] = None
    if unseen_path.exists():
        print(f"\n[Step 7] Evaluating on genuinely unseen user commands ({unseen_path.name})...")
        unseen_df = pd.read_csv(unseen_path)
        verify_zero_overlap(X, unseen_df["command"], label=unseen_path.name)
        y_unseen = unseen_df["intent"]
        y_unseen_pred = classifier.predict(vectorizer.transform(unseen_df["command"]))
        unseen_metrics = compute_classification_metrics(y_unseen, y_unseen_pred, classes)

        print_evaluation_block(
            f"Genuinely Unseen User Commands ({unseen_path.name})",
            unseen_metrics,
            classes,
            len(unseen_df),
        )

        misses = [
            (cmd, true_lbl, pred_lbl)
            for cmd, true_lbl, pred_lbl in zip(unseen_df["command"], y_unseen, y_unseen_pred)
            if true_lbl != pred_lbl
        ]
        if misses:
            print(f"\nMisclassified Unseen Commands ({len(misses)}/{len(unseen_df)}):")
            for cmd, true_lbl, pred_lbl in misses:
                print(f"  - '{cmd}' | Actual: {true_lbl} -> Predicted: {pred_lbl}")

        unseen_cm_path = base_dir / "output" / "unseen_confusion_matrix.png"
        save_confusion_matrix_plot(
            unseen_metrics["confusion_matrix"],
            classes,
            unseen_cm_path,
            title="Confusion Matrix - Genuinely Unseen User Commands",
        )
        print(f"Saved unseen confusion matrix to: {unseen_cm_path}")

    # 8. Model Serialization
    model_path = models_dir / "intent_classifier.pkl"
    vectorizer_path = models_dir / "tfidf_vectorizer.pkl"

    print("\n[Step 8] Saving artifacts for runtime inference...")
    joblib.dump(classifier, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"         Saved Classifier : {model_path}")
    print(f"         Saved Vectorizer : {vectorizer_path}")
    print("============================================================")

    return {
        "train_accuracy": train_accuracy,
        "accuracy": test_metrics["accuracy"],
        "test_metrics": test_metrics,
        "cv_mean_accuracy": cv_results["mean_accuracy"],
        "cv_std_accuracy": cv_results["std_accuracy"],
        "cv_fold_scores": cv_results["fold_scores"],
        "group_cv_mean_accuracy": cv_results["group_mean_accuracy"],
        "group_cv_std_accuracy": cv_results["group_std_accuracy"],
        "group_cv_fold_scores": cv_results["group_fold_scores"],
        "unseen_metrics": unseen_metrics,
        "classification_report": test_metrics["classification_report"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "classes": classes,
        "num_train": len(X_train),
        "num_test": len(X_test),
    }


if __name__ == "__main__":
    train_intent_model()
