"""
=============================================================================
NUVI - Machine Learning Intent Classifier Evaluation Script
=============================================================================
Academic Context (AI & Machine Learning Syllabus):
Evaluating an ML model requires statistical metrics calculated against an 
unseen test dataset to verify generalization:

1. Accuracy: Ratio of correct predictions to total test samples.
   Accuracy = (TP + TN) / (TP + TN + FP + FN)

2. Precision: Out of all instances predicted as Intent X, how many were actually X?
   Precision = TP / (TP + FP) (Measures exactness)

3. Recall (Sensitivity): Out of all actual instances of Intent X, how many did the model find?
   Recall = TP / (TP + FN) (Measures completeness)

4. F1-Score: Harmonic mean of Precision and Recall.
   F1 = 2 * (Precision * Recall) / (Precision + Recall)

5. Confusion Matrix: A tabular matrix where row indices represent ground truth 
   classes and column indices represent predicted classes, showing exact error distributions.

6. 5-Fold Stratified Cross-Validation: Evaluates stability across folds using
   a Pipeline so TF-IDF is fit strictly inside each training fold (zero leakage).
=============================================================================
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .preprocess import clean_text, extract_template_group, preprocess_dataset, strip_fillers


def compute_classification_metrics(
    y_true,
    y_pred,
    labels: List[str],
) -> Dict[str, object]:
    """Computes Accuracy, Precision, Recall, F1-Score, report, and Confusion Matrix."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }


def format_confusion_matrix(matrix: np.ndarray, classes: List[str]) -> str:
    """Formats a confusion matrix into a readable aligned table."""
    header = f"{'Actual \\ Pred':<20}" + "".join(f"{c[:8]:>10}" for c in classes)
    lines = [header, "-" * len(header)]
    for idx, row in enumerate(matrix):
        lines.append(f"{classes[idx]:<20}" + "".join(f"{int(val):>10}" for val in row))
    return "\n".join(lines)


def save_confusion_matrix_plot(
    matrix: np.ndarray,
    classes: List[str],
    output_path: Path,
    title: str = "Confusion Matrix - NUVI Intent Classification",
) -> None:
    """Saves a labeled confusion matrix heatmap PNG to output_path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, shrink=0.8)
    ax.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True Intent",
        xlabel="Predicted Intent",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = matrix.max() / 2.0 if matrix.size > 0 else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            ax.text(
                j, i, str(val),
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontweight="bold", fontsize=10,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_stratified_cv(
    X: pd.Series,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Runs 5-Fold Stratified Cross-Validation (both standard and template-grouped)
    with TF-IDF inside a Pipeline so vocabulary and IDF weights are fit strictly
    per training fold (zero feature leakage).
    """
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=random_state, C=5.0, solver="lbfgs")),
    ])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(pipeline, X, y, cv=skf, scoring="accuracy")

    groups = X.apply(extract_template_group)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    group_scores = cross_val_score(pipeline, X, y, groups=groups, cv=sgkf, scoring="accuracy")

    return {
        "fold_scores": [float(s) for s in scores],
        "mean_accuracy": float(scores.mean()),
        "std_accuracy": float(scores.std()),
        "group_count": int(groups.nunique()),
        "group_fold_scores": [float(s) for s in group_scores],
        "group_mean_accuracy": float(group_scores.mean()),
        "group_std_accuracy": float(group_scores.std()),
    }


def verify_zero_overlap(
    train_commands: pd.Series,
    eval_commands: pd.Series,
    label: str = "evaluation set",
) -> Tuple[int, int]:
    """Checks exact-cleaned and filler-stripped overlap to confirm zero data leakage."""
    train_clean = {clean_text(c) for c in train_commands}
    eval_clean = {clean_text(c) for c in eval_commands}
    exact_overlap = len(train_clean & eval_clean)

    train_core = {strip_fillers(c) for c in train_commands}
    eval_core = {strip_fillers(c) for c in eval_commands}
    filler_overlap = len(train_core & eval_core)

    print(
        f"[Leakage Check] Overlap with {label} -> "
        f"exact cleaned: {exact_overlap}, filler-equivalent: {filler_overlap}"
    )
    return exact_overlap, filler_overlap


def print_evaluation_block(
    heading: str,
    metrics: Dict[str, object],
    classes: List[str],
    num_samples: int,
) -> None:
    """Prints Accuracy, Precision, Recall, F1-Score, report, and Confusion Matrix."""
    print("\n" + "-" * 60)
    print(heading)
    print("-" * 60)
    print(f"Samples Evaluated  : {num_samples}")
    print(f"Accuracy           : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (Macro)  : {metrics['precision_macro'] * 100:.2f}%  | Weighted: {metrics['precision_weighted'] * 100:.2f}%")
    print(f"Recall    (Macro)  : {metrics['recall_macro'] * 100:.2f}%  | Weighted: {metrics['recall_weighted'] * 100:.2f}%")
    print(f"F1-Score  (Macro)  : {metrics['f1_macro'] * 100:.2f}%  | Weighted: {metrics['f1_weighted'] * 100:.2f}%\n")
    print("Classification Report:")
    print(metrics["classification_report"])
    print("Confusion Matrix:")
    print(format_confusion_matrix(metrics["confusion_matrix"], classes))


def evaluate_model(
    model_path: str = None,
    vectorizer_path: str = None,
    test_data_path: str = None,
    unseen_data_path: str = None,
    show_plot: bool = False,
):
    """
    Evaluates the saved Logistic Regression model on:
    1. Training vs Testing accuracy (80:20 stratified split, zero leakage)
    2. 5-Fold Stratified Cross-Validation (mean accuracy +/- std)
    3. Genuinely unseen user commands (data/unseen_commands.csv)
    """
    base_dir = Path(__file__).parent.parent
    model_path = Path(model_path) if model_path else (base_dir / "models" / "intent_classifier.pkl")
    vectorizer_path = Path(vectorizer_path) if vectorizer_path else (base_dir / "models" / "tfidf_vectorizer.pkl")
    test_data_path = Path(test_data_path) if test_data_path else (base_dir / "data" / "test_commands.csv")
    unseen_data_path = Path(unseen_data_path) if unseen_data_path else (base_dir / "data" / "unseen_commands.csv")
    commands_path = base_dir / "data" / "commands.csv"

    if not model_path.exists() or not vectorizer_path.exists() or not test_data_path.exists():
        print("[Notice] Model artifacts or test split not found. Running training pipeline...")
        from .train_model import train_intent_model
        train_intent_model()

    classifier = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    classes = list(classifier.classes_)

    test_df = pd.read_csv(test_data_path)
    X_test_tfidf = vectorizer.transform(test_df["command"])
    y_test = test_df["intent"]
    y_test_pred = classifier.predict(X_test_tfidf)
    test_metrics = compute_classification_metrics(y_test, y_test_pred, classes)

    print("\n" + "=" * 60)
    print("NUVI Intent Classifier Evaluation Report")
    print("=" * 60)

    if commands_path.exists():
        raw_df = pd.read_csv(commands_path)
        clean_df = preprocess_dataset(raw_df, text_column="command", label_column="intent", verbose=False)
        X_train, _, y_train, _ = train_test_split(
            clean_df["command"], clean_df["intent"], test_size=0.2, random_state=42, stratify=clean_df["intent"]
        )
        verify_zero_overlap(X_train, test_df["command"], label="20% test split")
        train_acc = float(accuracy_score(y_train, classifier.predict(vectorizer.transform(X_train))))
        print(f"Training Accuracy (80% Split) : {train_acc * 100:.2f}% ({len(X_train)} samples)")
        print(f"Testing Accuracy  (20% Split) : {test_metrics['accuracy'] * 100:.2f}% ({len(test_df)} samples)")

        cv_res = run_stratified_cv(clean_df["command"], clean_df["intent"], n_splits=5, random_state=42)
        fold_str = ", ".join(f"{s * 100:.2f}%" for s in cv_res["fold_scores"])
        group_fold_str = ", ".join(f"{s * 100:.2f}%" for s in cv_res["group_fold_scores"])
        print(f"5-Fold Stratified CV Folds    : [{fold_str}]")
        print(
            f"5-Fold Stratified CV Accuracy : {cv_res['mean_accuracy'] * 100:.2f}% "
            f"(+/- {cv_res['std_accuracy'] * 100:.2f}%)"
        )
        print(f"Template-Grouped CV Folds     : [{group_fold_str}] ({cv_res['group_count']} template groups)")
        print(
            f"Template-Grouped CV Accuracy  : {cv_res['group_mean_accuracy'] * 100:.2f}% "
            f"(+/- {cv_res['group_std_accuracy'] * 100:.2f}%)"
        )
    else:
        print(f"Testing Accuracy (20% Split) : {test_metrics['accuracy'] * 100:.2f}% ({len(test_df)} samples)")

    print_evaluation_block(
        "Held-Out Test Split Evaluation (80:20 Stratified)",
        test_metrics,
        classes,
        len(test_df),
    )

    if show_plot:
        try:
            plot_path = base_dir / "data" / "confusion_matrix.png"
            save_confusion_matrix_plot(
                test_metrics["confusion_matrix"],
                classes,
                plot_path,
                title="Confusion Matrix - 20% Stratified Test Split",
            )
            print(f"\nConfusion matrix plot saved to: {plot_path}")
        except Exception as e:
            print(f"Note: Could not generate visual confusion matrix plot: {e}")

    if unseen_data_path.exists():
        unseen_df = pd.read_csv(unseen_data_path)
        if commands_path.exists():
            verify_zero_overlap(clean_df["command"], unseen_df["command"], label="unseen_commands.csv")
        y_unseen = unseen_df["intent"]
        y_unseen_pred = classifier.predict(vectorizer.transform(unseen_df["command"]))
        unseen_metrics = compute_classification_metrics(y_unseen, y_unseen_pred, classes)
        print_evaluation_block(
            f"Genuinely Unseen User Commands Evaluation ({unseen_data_path.name})",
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

        if show_plot:
            try:
                unseen_plot_path = base_dir / "output" / "unseen_confusion_matrix.png"
                save_confusion_matrix_plot(
                    unseen_metrics["confusion_matrix"],
                    classes,
                    unseen_plot_path,
                    title="Confusion Matrix - Genuinely Unseen User Commands",
                )
                print(f"Unseen commands confusion matrix plot saved to: {unseen_plot_path}")
            except Exception as e:
                print(f"Note: Could not generate unseen confusion matrix plot: {e}")

    print("=" * 60 + "\n")
    return test_metrics["accuracy"], test_metrics["classification_report"], test_metrics["confusion_matrix"]


if __name__ == "__main__":
    evaluate_model(show_plot=True)
