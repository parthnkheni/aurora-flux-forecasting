# nn_model.py
# Train NN + Ridge on merged 2-second POES + 1-minute OMNI history
# Input CSV: whole_set_parth_2s_q90.csv
# Outputs: metrics_nn.csv, metrics_ridge.csv, loss.png, pred_vs_true_*.png,
#          scaler.joblib, nn_model.keras, settings.json

import time, json, random, pathlib, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# ---------------------------------------------------
# Reproducibility + output dir
# ---------------------------------------------------
def seed_all(s=1337):
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)

seed_all(1337)

RUN_DIR = pathlib.Path("results") / time.strftime("%Y%m%d_%H%M")
RUN_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------
# Load merged dataset (2 s POES + 1 min OMNI history)
# ---------------------------------------------------
SRC = Path("/projectnb/burbsp/home/pkheni/yiting_copied_python/whole_set_parth_2s_q90.csv")
if not SRC.exists():
    raise FileNotFoundError(f"Couldn't find {SRC}. Check the path/filename.")

df = pd.read_csv(SRC)

# ---------------------------------------------------
# MLT cleanup: ensure float hours in [0, 24)
# ---------------------------------------------------
if "MLT" in df.columns and np.issubdtype(df["MLT"].dtype, np.timedelta64):
    df["MLT"] = (pd.to_timedelta(df["MLT"]).dt.total_seconds() / 3600.0).astype("float32")

if "MLT" in df.columns:
    df["MLT"] = (df["MLT"] % 24.0).astype("float32")

# Simple NaN drop for now (all rows with any NaN removed)
df = df.dropna().reset_index(drop=True)

# ---------------------------------------------------
# Add cyclic MLT encoding: sin/cos over 24 hours
# ---------------------------------------------------
if "MLT" in df.columns and "MLT_sin" not in df.columns:
    angle = 2.0 * np.pi * (df["MLT"] / 24.0)
    df["MLT_sin"] = np.sin(angle).astype("float32")
    df["MLT_cos"] = np.cos(angle).astype("float32")

# ---------------------------------------------------
# Targets: log10(E4_0), log10(E4_90)
# ---------------------------------------------------
def ensure_log_cols(frame, base_name):
    log_col = f"log10_{base_name}"
    if log_col not in frame.columns and base_name in frame.columns:
        frame[log_col] = np.log10(frame[base_name].clip(lower=1e-6))
    return log_col

y0 = ensure_log_cols(df, "E4_0")
y9 = ensure_log_cols(df, "E4_90")
y = df[[y0, y9]].values  # shape (N, 2)

# ---------------------------------------------------
# Inputs: OMNI history columns + L + MLT encodings
# History columns look like "flow_speed T-240", "Vx T-235", etc.
# ---------------------------------------------------
feature_pattern = r"\sT-\d+$|^L$|^MLT_sin$|^MLT_cos$"
X = df.filter(regex=feature_pattern).values

# Infer history length (in minutes) from " T-<lag>"
lags = []
for c in df.columns:
    m = re.search(r"\sT-(\d+)$", c)
    if m:
        lags.append(int(m.group(1)))
history_minutes = (max(lags) + 1) if lags else None

# ---------------------------------------------------
# Train / Val / Test split (time-ordered)
# ---------------------------------------------------
n = len(df)
i_tr = int(0.70 * n)
i_va = int(0.85 * n)

X_tr, y_tr = X[:i_tr],   y[:i_tr]
X_va, y_va = X[i_tr:i_va], y[i_tr:i_va]
X_te, y_te = X[i_va:],   y[i_va:]

scaler = StandardScaler().fit(X_tr)
X_tr = scaler.transform(X_tr)
X_va = scaler.transform(X_va)
X_te = scaler.transform(X_te)

# ---------------------------------------------------
# Build + train Neural Net
# ---------------------------------------------------
def build_model(in_dim, out_dim=2):
    m = models.Sequential([
        layers.Input(shape=(in_dim,)),
        layers.Dense(256, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(out_dim)  # linear outputs (log10 units)
    ])
    m.compile(
        optimizer=optimizers.Adam(1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return m

model = build_model(X_tr.shape[1], out_dim=2)
cb = [
    callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-5),
]

hist = model.fit(
    X_tr, y_tr,
    validation_data=(X_va, y_va),
    epochs=100,
    batch_size=512,
    verbose=0,
    callbacks=cb,
)

# ---------------------------------------------------
# Evaluate NN on hold-out test
# ---------------------------------------------------
pred_nn = model.predict(X_te, verbose=0)
mae_nn = np.mean(np.abs(pred_nn - y_te), axis=0)
rmse_nn = np.sqrt(np.mean((pred_nn - y_te) ** 2, axis=0))

pd.DataFrame({
    "MAE_log10_E4_0": [mae_nn[0]],
    "MAE_log10_E4_90": [mae_nn[1]],
    "RMSE_log10_E4_0": [rmse_nn[0]],
    "RMSE_log10_E4_90": [rmse_nn[1]],
}).to_csv(RUN_DIR / "metrics_nn.csv", index=False)

# ---------------------------------------------------
# Ridge baseline (same features)
# ---------------------------------------------------
ridge = Ridge(alpha=1.0).fit(X_tr, y_tr)
pred_r = ridge.predict(X_te)
mae_r = np.mean(np.abs(pred_r - y_te), axis=0)
rmse_r = np.sqrt(np.mean((pred_r - y_te) ** 2), axis=0)

pd.DataFrame({
    "MAE_log10_E4_0": [mae_r[0]],
    "MAE_log10_E4_90": [mae_r[1]],
    "RMSE_log10_E4_0": [rmse_r[0]],
    "RMSE_log10_E4_90": [rmse_r[1]],
}).to_csv(RUN_DIR / "metrics_ridge.csv", index=False)

# ---------------------------------------------------
# Save scaler + model
# ---------------------------------------------------
import joblib
joblib.dump(scaler, RUN_DIR / "scaler.joblib")
model.save(RUN_DIR / "nn_model.keras")

# ---------------------------------------------------
# Plots: loss + pred-vs-true (test set)
# ---------------------------------------------------
plt.figure()
plt.plot(hist.history["loss"], label="train")
plt.plot(hist.history["val_loss"], label="val")
plt.title("Training vs Validation Loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(RUN_DIR / "loss.png", dpi=150)
plt.close()

def scatter_save(y_true, y_pred, title, fname):
    plt.figure()
    plt.scatter(y_true, y_pred, s=6, alpha=0.5)
    lims = [
        min(np.min(y_true), np.min(y_pred)),
        max(np.max(y_true), np.max(y_pred)),
    ]
    plt.plot(lims, lims, linestyle="--")
    plt.xlabel("True (log10)")
    plt.ylabel("Pred (log10)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(RUN_DIR / fname, dpi=150)
    plt.close()

scatter_save(y_te[:, 0], pred_nn[:, 0],
             "Pred vs True (E4_0, NN, test)", "pred_vs_true_E4_0.png")
scatter_save(y_te[:, 1], pred_nn[:, 1],
             "Pred vs True (E4_90, NN, test)", "pred_vs_true_E4_90.png")

# ---------------------------------------------------
# Save run settings for reproducibility
# ---------------------------------------------------
settings = {
    "source_file": str(SRC),
    "history_minutes_inferred": history_minutes,
    "normalization": "z-score",
    "split": {"train": 0.70, "val": 0.15, "test": 0.15},
    "poes_sampling": "2-second native (no aggregation to 1 minute)",
    "solar_wind_cadence": "1-minute, 4h history every 5 min",
    "targets": {"y0": y0, "y90": y9, "units": "log10(E4)"},
    "features": {
        "history_regex": feature_pattern,
        "include": ["L", "MLT_sin", "MLT_cos"],
    },
    "model": {
        "type": "Keras MLP",
        "layers": [256, 128, 64],
        "loss": "MSE",
        "optimizer": "Adam(1e-3)",
        "callbacks": {"EarlyStopping": 10, "ReduceLROnPlateau": 5},
    },
    "seed": 1337,
    "run_dir": str(RUN_DIR),
}
with open(RUN_DIR / "settings.json", "w") as f:
    json.dump(settings, f, indent=2)

# ---------------------------------------------------
# Print summary to console
# ---------------------------------------------------
print(f"\nSaved results to: {RUN_DIR}\n")
print("Neural Net (log10 units):")
print("  MAE  E4_0, E4_90:", mae_nn.round(3))
print("  RMSE E4_0, E4_90:", rmse_nn.round(3))
print("Ridge (log10 units):")
print("  MAE  E4_0, E4_90:", mae_r.round(3))
print("  RMSE E4_0, E4_90:", rmse_r.round(3))
