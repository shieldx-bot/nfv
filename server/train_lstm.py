import os
import json
import zipfile
import shutil
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" 
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    LayerNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam

tf.config.set_visible_devices([], "GPU") 
# ============================================================
# CẤU HÌNH
# ============================================================


# Các file train -> được gộp thành 1 chuỗi duy nhất
TRAIN_PATHS = [
    "/home/shieldx/Documents/project_backup/project/CloudSimSDN/server/data_train_lstm/container_cpu_usage_rate_normalized(IOT) (1).csv",
    "/home/shieldx/Documents/project_backup/project/CloudSimSDN/server/data_train_lstm/container_cpu_usage_rate_normalized(SEC_TrainTestFIX) (1).csv",
    "/home/shieldx/Documents/project_backup/project/CloudSimSDN/server/data_train_lstm/container_cpu_usage_rate_normalized(SEC-TrainTest) (1).csv",
    "/home/shieldx/Documents/project_backup/project/CloudSimSDN/server/data_train_lstm/container_cpu_usage_rate_normalized(SEC) (1).csv",
    "/home/shieldx/Documents/project_backup/project/CloudSimSDN/server/data_train_lstm/container_cpu_usage_rate_normalized(TrainTest) (1).csv",
    "/home/shieldx/Documents/project_backup/project/CloudSimSDN/server/data_train_lstm/container_cpu_usage_rate_normalized(TrainTestFIX) (1).csv"
]

 
MERGED_CSV = "merged_train.csv"          # file gộp (lưu lại để dùng lại)

TEST_DATA_PATH = "/home/shieldx/Documents/project_backup/project/CloudSimSDN/server/data_train_lstm/vm_metrix_prediction.csv"

# --- 10_vnf_thoi.json (10 middlebox) ---
TEST_VM_NAMES = [
    "lb-01"
]
LOOK_BACK = 20
AHEAD = 5
TEST_RATIO = 0.2

EPOCHS = 200
BATCH_SIZE = 64

OUT_TXT = "output_resultlstm_multi.txt"
SAVE_DIR = "export_for_java"
PLOT_DIR = "plots_lstm"

PATIENCE_EARLY_STOP = 20
PATIENCE_LR_REDUCE = 10
LR_REDUCE_FACTOR = 0.5
MIN_LR = 0.00001
MIN_DELTA = 0.0001

tf.random.set_seed(42)
np.random.seed(42)

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# HÀM TIỆN ÍCH
# ============================================================

def load_and_merge_train(paths, col="value_3", merged_csv=None):
    """Đọc nhiều file, gộp thành 1 chuỗi duy nhất (chỉ giữ cột value_3)."""
    dfs = []
    for i, p in enumerate(paths, start=1):
        d = pd.read_csv(p)
        if col not in d.columns:
            raise ValueError(f"File {i} ({p}) không có cột '{col}'. Columns: {list(d.columns)}")
        print(f"File {i}: {d.shape}")
        dfs.append(d[[col]])

    merged = pd.concat(dfs, axis=0, ignore_index=True)

    if merged_csv:
        merged.to_csv(merged_csv, index=False)
        print(f"Đã lưu file gộp: {merged_csv}")

    return merged


def make_xy_rnn(arr, look_back=50, ahead=20):
    """Tạo sequences cho RNN từ mảng 2D (n, 1)"""
    X, Y = [], []

    for i in range(look_back, len(arr) - ahead + 1):
        X.append(arr[i - look_back:i, 0])
        Y.append(arr[i:i + ahead, 0])

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)

    return X[..., None], Y


def build_model():
    """Xây dựng mô hình LSTM"""
    model = Sequential([
        LSTM(256, activation="tanh", return_sequences=True,
             input_shape=(LOOK_BACK, 1), implementation=2, name="lstm_1"),
        LayerNormalization(name="norm_1"),
        Dropout(0.1, name="dropout_1"),

        LSTM(128, activation="tanh", return_sequences=False,
             implementation=2, name="lstm_2"),
        LayerNormalization(name="norm_2"),
        Dropout(0.1, name="dropout_2"),

        Dense(96, activation="relu", name="dense_1"),
        Dropout(0.1, name="dropout_3"),

        Dense(64, activation="relu", name="dense_2"),
        Dense(AHEAD, activation="linear", name="dense_output")
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=tf.keras.losses.Huber(delta=0.1)
    )

    return model


# ============================================================
# HÀM TÍNH CHỈ SỐ ĐÁNH GIÁ  (MAE, RMSE, MAPE, sMAPE, R²)
# ============================================================

def calculate_mape(y_true, y_pred):
    """Tính MAPE"""
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_smape(y_true, y_pred):
    """Tính sMAPE"""
    denominator = np.abs(y_true) + np.abs(y_pred)
    mask = denominator > 1e-8
    if not np.any(mask):
        return np.nan
    return np.mean(2 * np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100


def calculate_r2(y_true, y_pred):
    """R² = 1 - SS_res / SS_tot (tính trên toàn bộ mảng đã flatten)"""
    y_true_flat = y_true.ravel()
    y_pred_flat = y_pred.ravel()

    ss_res = np.sum(np.square(y_true_flat - y_pred_flat))
    ss_tot = np.sum(np.square(y_true_flat - np.mean(y_true_flat)))

    if ss_tot <= 1e-12:
        return np.nan

    return 1.0 - (ss_res / ss_tot)


def calculate_all_metrics(y_true, y_pred):
    """Trả về dict gồm MAE, RMSE, R2, MAPE, sMAPE"""
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean(np.square(y_true - y_pred)))
    r2 = calculate_r2(y_true, y_pred)
    mape = calculate_mape(y_true, y_pred)
    smape = calculate_smape(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
        "sMAPE": smape
    }


def calculate_horizon_metrics(y_true, y_pred):
    """Tính metrics cho từng horizon (bao gồm cả R²)"""
    results = []

    for h in range(y_true.shape[1]):
        actual = y_true[:, h]
        pred = y_pred[:, h]

        results.append({
            "Horizon": h + 1,
            "MAPE": calculate_mape(actual, pred),
            "MAE": np.mean(np.abs(actual - pred)),
            "RMSE": np.sqrt(np.mean(np.square(actual - pred))),
            "sMAPE": calculate_smape(actual, pred),
            "R2": calculate_r2(actual, pred)
        })

    return pd.DataFrame(results)


def evaluate_on_vm(model, df_test_full, vm_name, train_raw, scaler, look_back, ahead):
    """
    Lọc dữ liệu test theo 1 VM, tạo sequence (có context từ cuối train),
    predict và trả về dict metrics tổng hợp cho VM đó.
    """
    df_vm = df_test_full[df_test_full["vm_name"] == vm_name].copy()

    if len(df_vm) == 0:
        print(f"[CẢNH BÁO] Không tìm thấy vm_name = '{vm_name}' trong file test.")
        return None

    if "mips_utilization" not in df_vm.columns:
        print(f"[CẢNH BÁO] File test không có cột 'mips_utilization' cho VM '{vm_name}'.")
        return None

    test_data = df_vm[["mips_utilization"]].values

    if len(test_data) < (ahead + 1):
        print(f"[CẢNH BÁO] VM '{vm_name}' có quá ít dữ liệu ({len(test_data)} dòng), bỏ qua.")
        return None

    test_with_context = np.vstack([train_raw[-look_back:], test_data])
    test_scaled = scaler.transform(test_with_context)

    X_vm, y_vm = make_xy_rnn(test_scaled, look_back, ahead)

    if len(X_vm) == 0:
        print(f"[CẢNH BÁO] Không tạo được sequence cho VM '{vm_name}', bỏ qua.")
        return None

    y_pred_sc = model.predict(X_vm, verbose=0)
    y_true = scaler.inverse_transform(y_vm)
    y_pred = scaler.inverse_transform(y_pred_sc)

    m = calculate_all_metrics(y_true, y_pred)

    return {
        "vm_name": vm_name,
        "n_samples": len(X_vm),
        "MAPE": m["MAPE"],
        "MAE": m["MAE"],
        "RMSE": m["RMSE"],
        "sMAPE": m["sMAPE"],
        "R2": m["R2"]
    }


# ============================================================
# HÀM VẼ BIỂU ĐỒ
# ============================================================

def plot_full_test_prediction(y_true, y_pred, look_back, ahead, save_path):
    """Vẽ dự đoán trên toàn bộ test dataset"""
    actual_series = y_true[:, 0]
    predicted_series = y_pred[:, 0]
    x = np.arange(len(actual_series))

    plt.figure(figsize=(20, 7))
    plt.plot(x, actual_series, label="Actual", linewidth=1.2)
    plt.plot(x, predicted_series, label="Predicted", linewidth=1.2)
    plt.xlabel("Test Time Step")
    plt.ylabel("mips_utilization")
    plt.title(f"LSTM Prediction on Full Test Dataset (Look-back={look_back}, Horizon={ahead})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Full test plot: {save_path}")


def plot_test_zoom(y_true, y_pred, save_path, start=0, length=500):
    """Vẽ zoom vào một đoạn của test dataset"""
    actual_series = y_true[:, 0]
    predicted_series = y_pred[:, 0]
    end = min(start + length, len(actual_series))
    x = np.arange(start, end)

    plt.figure(figsize=(20, 7))
    plt.plot(x, actual_series[start:end], label="Actual", linewidth=1.5)
    plt.plot(x, predicted_series[start:end], label="Predicted", linewidth=1.5)
    plt.xlabel("Test Time Step")
    plt.ylabel("mips_utilization")
    plt.title(f"LSTM Prediction - Test Segment {start}:{end}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Zoom plot: {save_path}")


def plot_metric_by_horizon(df_horizon, metric, title, ylabel, save_path):
    """Vẽ biểu đồ metrics theo horizon"""
    plt.figure(figsize=(12, 6))
    plt.plot(df_horizon["Horizon"], df_horizon[metric], marker="o", linewidth=2)
    plt.xlabel("Forecast Horizon")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(df_horizon["Horizon"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"{metric} horizon plot: {save_path}")


def plot_all_horizons(y_true, y_pred, save_path, max_points=500):
    """Vẽ tất cả các horizons"""
    n = min(len(y_true), max_points)

    plt.figure(figsize=(20, 10))
    plt.plot(np.arange(n), y_true[:n, 0], label="Actual", linewidth=2)

    for h in range(y_pred.shape[1]):
        plt.plot(np.arange(n), y_pred[:n, h], linewidth=0.8, alpha=0.35)

    plt.xlabel("Test Time Step")
    plt.ylabel("mips_utilization")
    plt.title(f"Multi-Step LSTM Forecasts (First {n} Test Samples)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"All horizons plot: {save_path}")


def plot_multi_vm_metric(df_summary, metric, title, ylabel, save_path):
    """Vẽ biểu đồ so sánh 1 metric giữa các VM (bar chart)"""
    plt.figure(figsize=(12, 6))
    plt.bar(df_summary["vm_name"], df_summary[metric])
    plt.xlabel("VM")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"{metric} multi-VM plot: {save_path}")


def plot_detailed_evaluation(y_true, y_pred, df_horizon, metrics, save_path,
                              n_points=200, error_points=500, ape_clip_pct=99):
    """Lưới 2x3 'LSTM - Detailed Evaluation' (dùng horizon t+1 làm đại diện)."""
    actual = y_true[:, 0]
    predicted = y_pred[:, 0]
    error = actual - predicted

    mae = metrics["MAE"]
    r2 = metrics["R2"]

    mask = np.abs(actual) > 1e-8
    ape = np.abs(error[mask] / actual[mask]) * 100
    ape_upper = np.percentile(ape, ape_clip_pct) if len(ape) > 0 else 0
    ape_clipped = ape[ape <= ape_upper]
    median_ape = np.median(ape) if len(ape) > 0 else np.nan

    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    fig.suptitle("LSTM - Detailed Evaluation", fontsize=16)

    n = min(n_points, len(actual))
    ax = axes[0, 0]
    ax.plot(np.arange(n), actual[:n], label="Actual", linewidth=1.2)
    ax.plot(np.arange(n), predicted[:n], label="Predicted", linewidth=1.2)
    ax.set_title(f"LSTM - Test Predictions (first {n} points)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.scatter(actual, predicted, s=10, alpha=0.5)
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(lims, lims, "r--", linewidth=1)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Scatter Plot (R²={r2:.3f})")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.hist(error, bins=40, color="tab:blue", alpha=0.85, edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_title(f"Error Distribution (MAE={mae:.2f})")
    ax.grid(True, alpha=0.3)

    ne = min(error_points, len(error))
    ax = axes[1, 0]
    ax.plot(np.arange(ne), error[:ne], linewidth=0.9)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_title(f"Error over time (first {ne} points)")
    ax.set_ylabel("Error")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    horizon_labels = [f"t+{h}" for h in df_horizon["Horizon"]]
    ax.bar(horizon_labels, df_horizon["MAE"])
    ax.set_title("MAE per forecast horizon")
    ax.set_ylabel("MAE")
    ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1, 2]
    ax.hist(ape_clipped, bins=40, color="tab:orange", alpha=0.85, edgecolor="white")
    ax.axvline(median_ape, color="red", linestyle="--", linewidth=1.2,
               label=f"Median: {median_ape:.1f}%")
    ax.set_title(f"APE Distribution ({ape_clip_pct}th percentile)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Detailed evaluation plot: {save_path}")


# ============================================================
# HÀM ĐỊNH DẠNG / LƯU BẢNG KẾT QUẢ KIỂU VIỆT NAM
# ============================================================

def format_vn_number(value, decimals=2):
    """Định dạng số kiểu VN: dấu . ngăn nghìn, dấu , ngăn thập phân (129586,84)"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    formatted = f"{value:,.{decimals}f}"
    formatted = formatted.replace(",", "TEMP").replace(".", ",").replace("TEMP", ".")
    return formatted


def save_results_table_vn(metrics, save_dir, filename="bang_ket_qua_danh_gia.txt",
                           title="Bảng: Kết quả từ mô hình dự đoán LSTM"):
    """Xuất bảng 'Tên chỉ số đánh giá | Giá trị' (MAE, RMSE, R², MAPE) kiểu VN."""
    rows = [
        ("MAE", format_vn_number(metrics["MAE"], 2)),
        ("RMSE", format_vn_number(metrics["RMSE"], 2)),
        ("R²", format_vn_number(metrics["R2"], 4)),
        ("MAPE", format_vn_number(metrics["MAPE"], 2) + "%"),
    ]

    col1_w = max(len("Tên chỉ số đánh giá"), max(len(r[0]) for r in rows))
    col2_w = max(len("Giá trị"), max(len(r[1]) for r in rows))

    lines = []
    lines.append(f"{'Tên chỉ số đánh giá':<{col1_w}} | {'Giá trị':<{col2_w}}")
    lines.append("-" * (col1_w + col2_w + 3))
    for name, val in rows:
        lines.append(f"{name:<{col1_w}} | {val:<{col2_w}}")
    lines.append("")
    lines.append(title)

    table_text = "\n".join(lines)

    path = os.path.join(save_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(table_text)

    print(table_text)
    print(f"\nBảng kết quả (VN format): {path}")

    csv_path = os.path.join(save_dir, filename.replace(".txt", ".csv"))
    df_csv = pd.DataFrame({
        "Ten_chi_so_danh_gia": ["MAE", "RMSE", "R2", "MAPE"],
        "Gia_tri": [metrics["MAE"], metrics["RMSE"], metrics["R2"], metrics["MAPE"]]
    })
    df_csv.to_csv(csv_path, index=False)
    print(f"Bảng kết quả (CSV, số dùng dấu chấm): {csv_path}")

    return path, csv_path


# ============================================================
# HÀM LƯU KẾT QUẢ CHO JAVA
# ============================================================

def save_scaler_params(scaler, look_back, ahead, save_dir):
    """Lưu tham số scaler"""
    scaler_params = {
        "feature_range_min": float(scaler.feature_range[0]),
        "feature_range_max": float(scaler.feature_range[1]),
        "data_min_": scaler.data_min_.tolist(),
        "data_max_": scaler.data_max_.tolist(),
        "data_range_": scaler.data_range_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "min_": scaler.min_.tolist(),
        "input_length": look_back,
        "output_length": ahead
    }

    scaler_path = os.path.join(save_dir, "scaler_params.json")
    with open(scaler_path, "w") as f:
        json.dump(scaler_params, f, indent=2)

    print(f"Scaler: {scaler_path}")
    return scaler_path


def save_model_config(model, look_back, ahead, actual_epochs, final_lr, metrics, save_dir):
    """Lưu cấu hình model cho Java (bao gồm cả R²)"""
    model_config = {
        "signature_key": "serving_default",
        "input_key": model.layers[0].name,
        "output_key": model.layers[-1].name,
        "input_tensor_name": model.inputs[0].name,
        "output_tensor_name": model.outputs[0].name,
        "look_back": look_back,
        "ahead": ahead,
        "actual_epochs": actual_epochs,
        "final_learning_rate": final_lr,
        "loss": "Huber(delta=0.1)",
        "metrics": {
            "MAE": float(metrics["MAE"]),
            "RMSE": float(metrics["RMSE"]),
            "R2": float(metrics["R2"]) if not np.isnan(metrics["R2"]) else None,
            "MAPE": float(metrics["MAPE"]) if not np.isnan(metrics["MAPE"]) else None,
            "sMAPE": float(metrics["sMAPE"]) if not np.isnan(metrics["sMAPE"]) else None
        }
    }

    config_path = os.path.join(save_dir, "model_config.json")
    with open(config_path, "w") as f:
        json.dump(model_config, f, indent=2)

    print(f"Config: {config_path}")
    return config_path


def create_export_zip(save_dir, out_txt, zip_path="/kaggle/working/export_for_java.zip"):
    """Tạo file zip export"""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(save_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, start=os.path.dirname(save_dir))
                zipf.write(file_path, arcname)

        if os.path.exists(out_txt):
            zipf.write(out_txt, os.path.basename(out_txt))

    print(f"ZIP: {zip_path}")
    return zip_path


# ============================================================
# MAIN
# ============================================================

def main():
    tf.random.set_seed(42)
    np.random.seed(42)

    # ------------------------------------------------------------
    # 1. ĐỌC DATA (gộp 2 file thành 1 chuỗi duy nhất)
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("1. ĐỌC DATA")
    print("=" * 40)

    merged_df = load_and_merge_train(TRAIN_PATHS, col="value_3", merged_csv=MERGED_CSV)
    data = merged_df[["value_3"]].values
    n = len(data)

    print(f"Tổng số samples sau khi gộp: {n}")

    if n <= (LOOK_BACK + AHEAD + 10):
        raise ValueError("Dữ liệu quá ngắn")

    # ------------------------------------------------------------
    # 2. TRAIN / TEST
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("2. CHUẨN BỊ TRAIN / TEST")
    print("=" * 40)

    use_external_test = TEST_DATA_PATH is not None and os.path.exists(TEST_DATA_PATH)
    df_test_full = None

    if use_external_test:
        print(f"Test file: {TEST_DATA_PATH}")
        df_test_full = pd.read_csv(TEST_DATA_PATH)

        if "vm_name" not in df_test_full.columns:
            raise ValueError("File TEST không có cột 'vm_name', không thể test theo nhiều VM.")

        if "mips_utilization" not in df_test_full.columns:
            raise ValueError("File TEST không có cột 'mips_utilization'.")

        available_vms = sorted(df_test_full["vm_name"].unique().tolist())
        print(f"Các VM có sẵn trong file test: {available_vms}")
        print(f"Các VM sẽ được test (theo TEST_VM_NAMES): {TEST_VM_NAMES}")

        train_raw = data                      # toàn bộ dữ liệu đã gộp
        scaler = MinMaxScaler()
        train = scaler.fit_transform(train_raw)

        first_valid_vm = next((vm for vm in TEST_VM_NAMES if vm in available_vms), None)
        if first_valid_vm is None:
            raise ValueError("Không có VM nào trong TEST_VM_NAMES tồn tại trong file test.")

        df_vm_repr = df_test_full[df_test_full["vm_name"] == first_valid_vm].copy()
        test_data_repr = df_vm_repr[["mips_utilization"]].values
        test_with_context_repr = np.vstack([train_raw[-LOOK_BACK:], test_data_repr])
        test = scaler.transform(test_with_context_repr)

        print(f"Train data: {train.shape}")
        print(f"VM đại diện cho plot tổng thể: {first_valid_vm}")

    else:
        print("Không có TEST_DATA_PATH. Sử dụng train/test split.")

        split_idx = int((1 - TEST_RATIO) * n)

        if split_idx <= LOOK_BACK:
            raise ValueError("TEST_RATIO quá lớn")

        train_raw = data[:split_idx]
        test_raw = data[split_idx - LOOK_BACK:]

        scaler = MinMaxScaler()
        train = scaler.fit_transform(train_raw)
        test = scaler.transform(test_raw)

        print(f"Train data: {train.shape}")
        print(f"Test data: {test.shape}")

    # ------------------------------------------------------------
    # 3. CREATE SEQUENCES (1 chuỗi liên tục, dùng chung cho cả 2 nhánh)
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("3. CREATE SEQUENCES")
    print("=" * 40)

    X_train, y_train = make_xy_rnn(train, LOOK_BACK, AHEAD)
    X_test, y_test = make_xy_rnn(test, LOOK_BACK, AHEAD)

    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_test : {X_test.shape}")
    print(f"y_test : {y_test.shape}")

    if len(X_test) == 0:
        raise ValueError("Không tạo được test sequence.")

    # ------------------------------------------------------------
    # 4. MODEL
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("4. BUILD LSTM MODEL")
    print("=" * 40)

    model = build_model()
    model.summary()

    # ------------------------------------------------------------
    # 5. CALLBACKS
    # ------------------------------------------------------------
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE_EARLY_STOP,
        min_delta=MIN_DELTA,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=LR_REDUCE_FACTOR,
        patience=PATIENCE_LR_REDUCE,
        min_lr=MIN_LR,
        min_delta=MIN_DELTA,
        verbose=1
    )

    # ------------------------------------------------------------
    # 6. TRAIN
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("5. TRAINING")
    print("=" * 40)

    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,      # 10% cuối của chuỗi làm validation
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )

    # ------------------------------------------------------------
    # 7. TRAINING INFORMATION
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("6. TRAINING INFORMATION")
    print("=" * 40)

    actual_epochs = len(history.history["loss"])
    final_loss = history.history["loss"][-1]
    final_val_loss = history.history["val_loss"][-1]
    best_val_loss = min(history.history["val_loss"])
    final_lr = float(tf.keras.backend.get_value(model.optimizer.learning_rate))

    print(f"Số epochs thực tế: {actual_epochs}")
    print(f"Loss cuối cùng: {final_loss:.6f}")
    print(f"Val loss cuối cùng: {final_val_loss:.6f}")
    print(f"Best Val Loss: {best_val_loss:.6f}")
    print(f"Learning rate cuối: {final_lr:.8f}")

    # ------------------------------------------------------------
    # 8. PREDICTION (VM đại diện)
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("7. PREDICTION")
    print("=" * 40)

    y_pred_sc = model.predict(X_test, verbose=0)
    y_true = scaler.inverse_transform(y_test)
    y_pred = scaler.inverse_transform(y_pred_sc)

    # ------------------------------------------------------------
    # 9. GLOBAL METRICS
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("8. GLOBAL METRICS (VM đại diện)")
    print("=" * 40)

    metrics = calculate_all_metrics(y_true, y_pred)
    mape, mae, rmse, smape, r2 = (metrics["MAPE"], metrics["MAE"],
                                   metrics["RMSE"], metrics["sMAPE"], metrics["R2"])

    print(f"MAPE ({AHEAD} bước): {mape:.4f}%")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"sMAPE: {smape:.4f}%")
    print(f"R²: {r2:.4f}")

    # ------------------------------------------------------------
    # 10. HORIZON METRICS
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("9. HORIZON METRICS (VM đại diện)")
    print("=" * 40)

    df_horizon = calculate_horizon_metrics(y_true, y_pred)
    print(df_horizon.to_string(index=False))

    horizon_csv = os.path.join(PLOT_DIR, "horizon_metrics.csv")
    df_horizon.to_csv(horizon_csv, index=False)
    print(f"Horizon metrics: {horizon_csv}")

    # ------------------------------------------------------------
    # 10b. MULTI-VM SUMMARY METRICS
    # ------------------------------------------------------------
    df_multi_vm_summary = None

    if use_external_test:
        print("\n" + "=" * 40)
        print("9b. MULTI-VM SUMMARY METRICS")
        print("=" * 40)

        vm_results = []
        for vm_name in TEST_VM_NAMES:
            result = evaluate_on_vm(model, df_test_full, vm_name, train_raw,
                                    scaler, LOOK_BACK, AHEAD)
            if result is not None:
                vm_results.append(result)

        if len(vm_results) == 0:
            print("[CẢNH BÁO] Không có VM nào trong TEST_VM_NAMES cho kết quả hợp lệ.")
        else:
            df_multi_vm_summary = pd.DataFrame(vm_results)
            print(df_multi_vm_summary.to_string(index=False))

            multi_vm_csv = os.path.join(PLOT_DIR, "multi_vm_summary_metrics.csv")
            df_multi_vm_summary.to_csv(multi_vm_csv, index=False)
            print(f"Multi-VM summary: {multi_vm_csv}")

    # ------------------------------------------------------------
    # 11. PLOTS
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("10. VẼ BIỂU ĐỒ")
    print("=" * 40)

    plot_full_test_prediction(y_true, y_pred, LOOK_BACK, AHEAD,
                              os.path.join(PLOT_DIR, "full_test_prediction.png"))

    plot_test_zoom(y_true, y_pred,
                   os.path.join(PLOT_DIR, "test_prediction_zoom.png"),
                   start=0, length=500)

    plot_metric_by_horizon(df_horizon, "MAPE", "MAPE by Forecast Horizon", "MAPE (%)",
                           os.path.join(PLOT_DIR, "mape_by_horizon.png"))
    plot_metric_by_horizon(df_horizon, "MAE", "MAE by Forecast Horizon", "MAE",
                           os.path.join(PLOT_DIR, "mae_by_horizon.png"))
    plot_metric_by_horizon(df_horizon, "RMSE", "RMSE by Forecast Horizon", "RMSE",
                           os.path.join(PLOT_DIR, "rmse_by_horizon.png"))
    plot_metric_by_horizon(df_horizon, "R2", "R² by Forecast Horizon", "R²",
                           os.path.join(PLOT_DIR, "r2_by_horizon.png"))

    plot_all_horizons(y_true, y_pred,
                      os.path.join(PLOT_DIR, "all_horizons.png"),
                      max_points=500)

    plot_detailed_evaluation(y_true, y_pred, df_horizon, metrics,
                             os.path.join(PLOT_DIR, "detailed_evaluation.png"),
                             n_points=200, error_points=500, ape_clip_pct=99)

    if df_multi_vm_summary is not None:
        plot_multi_vm_metric(df_multi_vm_summary, "MAPE", "MAPE by VM", "MAPE (%)",
                             os.path.join(PLOT_DIR, "mape_by_vm.png"))
        plot_multi_vm_metric(df_multi_vm_summary, "MAE", "MAE by VM", "MAE",
                             os.path.join(PLOT_DIR, "mae_by_vm.png"))
        plot_multi_vm_metric(df_multi_vm_summary, "RMSE", "RMSE by VM", "RMSE",
                             os.path.join(PLOT_DIR, "rmse_by_vm.png"))
        plot_multi_vm_metric(df_multi_vm_summary, "sMAPE", "sMAPE by VM", "sMAPE (%)",
                             os.path.join(PLOT_DIR, "smape_by_vm.png"))
        plot_multi_vm_metric(df_multi_vm_summary, "R2", "R² by VM", "R²",
                             os.path.join(PLOT_DIR, "r2_by_vm.png"))

    # ------------------------------------------------------------
    # 11b. BẢNG KẾT QUẢ (VN format)
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("10b. BẢNG KẾT QUẢ ĐÁNH GIÁ (VN FORMAT)")
    print("=" * 40)

    save_results_table_vn(metrics, PLOT_DIR,
                          filename="bang_ket_qua_danh_gia.txt",
                          title="Bảng: Kết quả từ mô hình dự đoán lưu lượng mạng LSTM")

    # ------------------------------------------------------------
    # 12. SAVE RESULT TXT
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("11. SAVE RESULTS")
    print("=" * 40)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("===== LSTM MULTI-STEP RESULT =====\n")
        f.write(f"LOOK_BACK: {LOOK_BACK}\n")
        f.write(f"AHEAD: {AHEAD}\n")
        f.write("LOSS: Huber(delta=0.1)\n")
        f.write(f"MAPE: {mape:.6f}%\n")
        f.write(f"MAE: {mae:.6f}\n")
        f.write(f"RMSE: {rmse:.6f}\n")
        f.write(f"sMAPE: {smape:.6f}%\n")
        f.write(f"R2: {r2:.6f}\n")
        f.write(f"Epochs: {actual_epochs}\n")
        f.write(f"Final Loss: {final_loss:.8f}\n")
        f.write(f"Final Val Loss: {final_val_loss:.8f}\n")
        f.write(f"Best Val Loss: {best_val_loss:.8f}\n")
        f.write(f"Final Learning Rate: {final_lr:.8f}\n")
        f.write("\n===== HORIZON METRICS (VM đại diện) =====\n")
        f.write(df_horizon.to_string(index=False))

        if df_multi_vm_summary is not None:
            f.write("\n\n===== MULTI-VM SUMMARY METRICS =====\n")
            f.write(df_multi_vm_summary.to_string(index=False))

        f.write("\n\n===== BẢNG KẾT QUẢ ĐÁNH GIÁ (VN format) =====\n")
        f.write(f"{'Tên chỉ số đánh giá':<20} | Giá trị\n")
        f.write(f"{'MAE':<20} | {format_vn_number(mae, 2)}\n")
        f.write(f"{'RMSE':<20} | {format_vn_number(rmse, 2)}\n")
        f.write(f"{'R²':<20} | {format_vn_number(r2, 4)}\n")
        f.write(f"{'MAPE':<20} | {format_vn_number(mape, 2)}%\n")

        f.write("\n\n===== PREDICTIONS (VM đại diện) =====\n")

        header = ("Current " + " ".join([f"Actual_{i+1}" for i in range(AHEAD)]) +
                  " | " + " ".join([f"Pred_{i+1}" for i in range(AHEAD)]))
        f.write(header + "\n")
        f.write("-" * 200 + "\n")

        for i, (yt, yp) in enumerate(zip(y_true, y_pred)):
            real_now_scaled = X_test[i][-1][0]
            real_now = scaler.inverse_transform([[real_now_scaled]])[0][0]

            f.write(f"{real_now:12.4f} " +
                    " ".join([f"{v:12.4f}" for v in yt]) +
                    " | " +
                    " ".join([f"{v:12.4f}" for v in yp]) +
                    "\n")

    print(f"Đã lưu kết quả: {OUT_TXT}")

    # ------------------------------------------------------------
    # 13. EXPORT MODEL
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("12. EXPORT MODEL")
    print("=" * 40)

    saved_model_path = os.path.join(SAVE_DIR, "lstm_multistep_saved_model")

    try:
        model.export(saved_model_path)
    except AttributeError:
        model.save(saved_model_path, save_format="tf")

    print(f"SavedModel: {saved_model_path}")

    h5_path = os.path.join(SAVE_DIR, "lstm_multistep.h5")
    model.save(h5_path)
    print(f"H5: {h5_path}")

    # ------------------------------------------------------------
    # 14. SCALER JSON
    # ------------------------------------------------------------
    save_scaler_params(scaler, LOOK_BACK, AHEAD, SAVE_DIR)

    # ------------------------------------------------------------
    # 15. MODEL CONFIG FOR JAVA
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("13. JAVA CONFIG")
    print("=" * 40)

    save_model_config(model, LOOK_BACK, AHEAD, actual_epochs, final_lr,
                      metrics, SAVE_DIR)

    # ------------------------------------------------------------
    # 16. JAVA INFORMATION
    # ------------------------------------------------------------
    print("\n===== THÔNG TIN CHO JAVA =====")
    print("Signature key : serving_default")
    print(f"Input key     : {model.layers[0].name}")
    print(f"Output key    : {model.layers[-1].name}")
    print(f"Input tensor  : {model.inputs[0].name}")
    print(f"Output tensor : {model.outputs[0].name}")
    print(f"Look back     : {LOOK_BACK}")
    print(f"Ahead         : {AHEAD}")
    print(f"Số epochs     : {actual_epochs}")
    print(f"Final LR      : {final_lr:.8f}")
    print("Model inputs :", [tensor.name for tensor in model.inputs])
    print("Model outputs:", [tensor.name for tensor in model.outputs])

    if df_multi_vm_summary is not None:
        print("\n===== MULTI-VM SUMMARY METRICS =====")
        print(df_multi_vm_summary.to_string(index=False))

    # ------------------------------------------------------------
    # 17. COPY PLOTS INTO EXPORT DIRECTORY
    # ------------------------------------------------------------
    export_plot_dir = os.path.join(SAVE_DIR, "plots")
    os.makedirs(export_plot_dir, exist_ok=True)

    for file in os.listdir(PLOT_DIR):
        source = os.path.join(PLOT_DIR, file)
        destination = os.path.join(export_plot_dir, file)
        if os.path.isfile(source):
            shutil.copy2(source, destination)

    print(f"Plots exported to: {export_plot_dir}")

    # ------------------------------------------------------------
    # 18. CREATE ZIP
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("14. CREATE ZIP")
    print("=" * 40)

    zip_path = "/kaggle/working/export_for_java(bw).zip"
    create_export_zip(SAVE_DIR, OUT_TXT, zip_path)

    # ------------------------------------------------------------
    # 19. FINAL
    # ------------------------------------------------------------
    print("\n" + "=" * 40)
    print("HOÀN TẤT")
    print("=" * 40)

    print(f"MAE  (VM đại diện) : {format_vn_number(mae, 2)}")
    print(f"RMSE (VM đại diện) : {format_vn_number(rmse, 2)}")
    print(f"R²   (VM đại diện) : {format_vn_number(r2, 4)}")
    print(f"MAPE (VM đại diện) : {format_vn_number(mape, 2)}%")
    print(f"Model: {saved_model_path}")
    print(f"Plots: {PLOT_DIR}")
    print(f"ZIP  : {zip_path}")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()