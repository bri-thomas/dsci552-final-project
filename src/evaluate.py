"""
evaluate.py - Precision, Recall, F1 and AUC on the training, validation and test sets (instructions part c-v).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, precision_score,
                             recall_score, roc_auc_score)


def predict(model, ds):
    y_true, y_prob = [], []
    for x, y in ds:
        y_prob.append(model.predict_on_batch(x))
        y_true.append(np.argmax(y.numpy(), axis=1))
    y_prob = np.concatenate(y_prob)
    y_true = np.concatenate(y_true)
    return y_true, np.argmax(y_prob, axis=1), y_prob


def compute_metrics(y_true, y_pred, y_prob, num_classes):
    m = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        m[f"precision_{avg}"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
        m[f"recall_{avg}"] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        m[f"f1_{avg}"] = f1_score(y_true, y_pred, average=avg, zero_division=0)
    try:
        m["auc_macro_ovr"] = roc_auc_score(y_true, y_prob, multi_class="ovr",
                                           average="macro", labels=list(range(num_classes)))
    except ValueError:
        m["auc_macro_ovr"] = float("nan")
    return m


def evaluate_model(model, datasets, class_names, out_dir, model_name):
    rows = []
    for split, ds in datasets.items():
        y_true, y_pred, y_prob = predict(model, ds)
        rows.append({"model": model_name, "split": split,
                     **compute_metrics(y_true, y_pred, y_prob, len(class_names))})

        report = classification_report(y_true, y_pred, labels=range(len(class_names)),
                                       target_names=class_names, digits=4, zero_division=0)
        (out_dir / f"classification_report_{split}.txt").write_text(report)

        if split == "test":
            cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
            fig, ax = plt.subplots(figsize=(7, 6))
            ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
                ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
            ax.set_title(f"{model_name}: test confusion matrix")
            fig.tight_layout()
            fig.savefig(out_dir / "confusion_matrix_test.png", dpi=150)
            plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    return df


def plot_comparison(summary, out_path):
    test = summary[summary["split"] == "test"].set_index("model")
    cols = ["precision_macro", "recall_macro", "f1_macro", "auc_macro_ovr"]
    ax = test[cols].plot.bar(figsize=(11, 5), rot=0)
    ax.set_ylim(max(0.0, test[cols].min().min() - 0.05), 1.0)
    ax.set_ylabel("Score (macro average)")
    ax.set_title("Test-set comparison of transfer-learning models")
    ax.legend(["Precision", "Recall", "F1", "AUC"], loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
