"""
train.py - training with early stopping, and the training/validation error plots
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
from tensorflow import keras

import config


def train_model(model, train_ds, val_ds, out_dir, epochs=config.EPOCHS):
    out_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor=config.MONITOR, mode="min",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(
            str(out_dir / "best.weights.h5"), monitor=config.MONITOR, mode="min",
            save_best_only=True, save_weights_only=True),
        keras.callbacks.CSVLogger(str(out_dir / "history.csv")),
    ]
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=epochs, callbacks=callbacks, verbose=2,
                        shuffle=False)

    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", range(1, len(hist) + 1))
    # classification error = 1 - accuracy
    hist["error"] = 1 - hist["accuracy"]
    hist["val_error"] = 1 - hist["val_accuracy"]
    hist.to_csv(out_dir / "history.csv", index=False)
    return hist


def plot_history(hist, model_name, out_path):
    best = hist.loc[hist["val_loss"].idxmin(), "epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = [("loss", "val_loss", "Cross-entropy loss"),
              ("error", "val_error", "Classification error (1 - accuracy)")]
    for ax, (tr, va, title) in zip(axes, panels):
        ax.plot(hist["epoch"], hist[tr], "o-", ms=3, label="Training")
        ax.plot(hist["epoch"], hist[va], "s-", ms=3, label="Validation")
        ax.axvline(best, color="grey", ls="--", lw=1, label=f"Best epoch ({best})")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # whole-number epochs
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{model_name}: training vs. validation")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
