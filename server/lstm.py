"""
GNN-LSTM dự báo đa biến, đa bước (multistep) cho chuỗi thời gian CloudSim.

Input (4 biến, đều là %, chuỗi thời gian):
    cpu              : mức tiêu thụ CPU (%)
    bw               : mức tiêu thụ băng thông (%)
    error_rate       : tỉ lệ lỗi (%)
    acceptance_rate  : tỉ lệ chấp nhận dịch vụ (%)

Luồng dữ liệu:
  (B, T=20, N=4, F=1)
    -> GCN x2 (học quan hệ giữa 4 biến tại mỗi bước thời gian)
    -> LSTM 256 -> LayerNorm -> Dropout 0.1
    -> LSTM 128 -> LayerNorm -> Dropout 0.1
    -> Dense 96 -> Dense 64 -> Dense(HORIZON * 4) + sigmoid
    -> (B, HORIZON, 4)   # dự báo cả 4 biến, giá trị trong [0, 1] ~ [0%, 100%]
Optimizer: Adam | Loss: Huber
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks

# ----------------------------- Cấu hình -----------------------------
FEATURES = ["cpu", "bw", "error_rate", "acceptance_rate"]
N_NODES = len(FEATURES)
CSV_PATH = None          # ví dụ: "cloudsim_timeseries.csv" (cột trùng tên FEATURES, đơn vị %)
LOOKBACK = 20            # Input layer: 20 bước thời gian
HORIZON = 5              # số bước dự báo
GCN_UNITS = 16
TOP_K = 2                # mỗi biến nối với 2 biến tương quan nhất (có 4 biến)
BATCH = 64
EPOCHS = 100
SEED = 42
# MAPE chỉ có ý nghĩa với biến liên tục, không hay bằng 0
MAPE_VARS = ["cpu", "bw", "acceptance_rate"]

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ------------------------- Xây dựng đồ thị --------------------------
def build_adjacency(train_data: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """Đồ thị biến-biến theo |tương quan Pearson| (chỉ dùng tập train).
    Trả về D^-1/2 (A + I) D^-1/2."""
    n = train_data.shape[1]
    corr = np.nan_to_num(np.abs(np.corrcoef(train_data.T)))
    np.fill_diagonal(corr, 0.0)
    adj = np.zeros((n, n), dtype=np.float32)
    k = min(k, n - 1)
    for i in range(n):
        idx = np.argsort(corr[i])[-k:]
        adj[i, idx] = corr[i, idx]
    adj = np.maximum(adj, adj.T)
    adj += np.eye(n, dtype=np.float32)
    d = np.power(adj.sum(1), -0.5)
    return (adj * d[:, None] * d[None, :]).astype(np.float32)


class GraphConv(layers.Layer):
    """GCN: H' = act(A_hat · H · W + b), áp dụng cho từng bước thời gian."""

    def __init__(self, units, adj, activation="relu", **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.adj_np = np.asarray(adj, dtype=np.float32)
        self.act = tf.keras.activations.get(activation)
        self.activation_name = activation

    def build(self, input_shape):          # (B, T, N, F)
        f = input_shape[-1]
        self.adj = tf.constant(self.adj_np)
        self.w = self.add_weight(name="w", shape=(f, self.units),
                                 initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,),
                                 initializer="zeros")

    def call(self, x):
        x = tf.einsum("btnf,fu->btnu", x, self.w)
        x = tf.einsum("mn,btnu->btmu", self.adj, x)
        return self.act(x + self.b)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(units=self.units, adj=self.adj_np.tolist(),
                   activation=self.activation_name)
        return cfg


# ----------------------------- Mô hình ------------------------------
def build_model(adj: np.ndarray, lookback=LOOKBACK, horizon=HORIZON,
                n_nodes=N_NODES, n_feats=1) -> Model:
    inp = layers.Input(shape=(lookback, n_nodes, n_feats), name="input_layer")

    # Khối GNN
    x = GraphConv(GCN_UNITS, adj, name="gcn_1")(inp)
    x = GraphConv(GCN_UNITS, adj, name="gcn_2")(x)
    x = layers.Reshape((lookback, n_nodes * GCN_UNITS))(x)

    # Khối LSTM theo sơ đồ
    x = layers.LSTM(256, return_sequences=True, name="lstm_1")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.1)(x)

    x = layers.LSTM(128, return_sequences=False, name="lstm_2")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.1)(x)

    # Đầu ra: sigmoid giữ dự báo trong [0, 1] ~ [0%, 100%]
    x = layers.Dense(96, activation="relu")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(horizon * n_nodes, activation="sigmoid")(x)
    out = layers.Reshape((horizon, n_nodes), name="output")(x)

    model = Model(inp, out, name="GNN_LSTM_Multistep")
    model.compile(optimizer=optimizers.Adam(1e-3), loss=losses.Huber(),
                  metrics=["mae"])
    return model


# ----------------------------- Dữ liệu ------------------------------
def load_data() -> np.ndarray:
    """Trả về mảng (thời gian, 4) với đơn vị %, thứ tự cột = FEATURES."""
    if CSV_PATH:
        import pandas as pd
        df = pd.read_csv(CSV_PATH)
        return df[FEATURES].values.astype(np.float32)

    # Dữ liệu giả lập để chạy thử (thay bằng log CloudSim thật)
    t = np.arange(4000)
    daily = np.sin(2 * np.pi * t / 96)
    cpu = np.clip(55 + 25 * daily + 4 * np.random.randn(len(t)), 0, 100)
    bw = np.clip(0.7 * cpu + 10 + 4 * np.random.randn(len(t)), 0, 100)
    err = np.clip(0.04 * np.maximum(cpu - 70, 0) ** 1.3
                  + 0.3 * np.abs(np.random.randn(len(t))), 0, 100)
    acc = np.clip(99 - 0.8 * err - 0.05 * np.maximum(bw - 75, 0)
                  + 0.5 * np.random.randn(len(t)), 0, 100)
    return np.stack([cpu, bw, err, acc], axis=1).astype(np.float32)


def make_windows(data: np.ndarray, lookback=LOOKBACK, horizon=HORIZON):
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i:i + lookback])
        y.append(data[i + lookback:i + lookback + horizon])
    X = np.asarray(X, dtype=np.float32)[..., None]   # (S, T, N, 1)
    y = np.asarray(y, dtype=np.float32)              # (S, H, N)
    return X, y


# ----------------------------- Đánh giá -----------------------------
def mape_score(true, pred, axis=(0, 1), eps=1e-8):
    """MAPE (%) trên thang gốc, bỏ qua mẫu có |true| < eps."""
    mask = np.abs(true) > eps
    err = np.where(mask, np.abs((true - pred) / np.where(mask, true, 1.0)), 0.0)
    return err.sum(axis=axis) / np.maximum(mask.sum(axis=axis), 1) * 100


def evaluate(true, pred):
    """true, pred: (S, H, N) với đơn vị %. MAE/RMSE tính theo điểm phần trăm."""
    mae = np.abs(pred - true).mean(axis=(0, 1))
    rmse = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1)))
    mape = mape_score(true, pred)

    print(f"{'Biến':<18}{'MAE (pp)':>10}{'RMSE (pp)':>11}{'MAPE (%)':>10}")
    for i, name in enumerate(FEATURES):
        m = f"{mape[i]:.2f}" if name in MAPE_VARS else "n/a"
        print(f"{name:<18}{mae[i]:>10.3f}{rmse[i]:>11.3f}{m:>10}")
    idx = [FEATURES.index(v) for v in MAPE_VARS]
    print(f"{'Trung bình':<18}{mae.mean():>10.3f}{rmse.mean():>11.3f}"
          f"{mape[idx].mean():>10.2f}   (MAPE: chỉ {', '.join(MAPE_VARS)})")

    print("\nMAPE theo bước dự báo (các biến liên tục):")
    step = mape_score(true[..., idx], pred[..., idx], axis=(0, 2))
    for h, v in enumerate(step, 1):
        print(f"  Bước +{h}: {v:.2f}%")


# ------------------------------- Main -------------------------------
def main():
    data = load_data() / 100.0            # % -> [0, 1]
    n = len(data)
    n_train, n_val = int(n * 0.7), int(n * 0.15)

    adj = build_adjacency(data[:n_train])
    print("Ma trận kề (đã chuẩn hoá):\n", np.round(adj, 3))

    X_tr, y_tr = make_windows(data[:n_train])
    X_va, y_va = make_windows(data[n_train - LOOKBACK:n_train + n_val])
    X_te, y_te = make_windows(data[n_train + n_val - LOOKBACK:])

    model = build_model(adj)
    model.summary()

    cbs = [callbacks.EarlyStopping(patience=12, restore_best_weights=True),
           callbacks.ReduceLROnPlateau(factor=0.5, patience=5)]
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
              epochs=EPOCHS, batch_size=BATCH, callbacks=cbs, verbose=2)

    pred = model.predict(X_te, verbose=0) * 100.0   # về lại %
    true = y_te * 100.0
    evaluate(true, pred)

    model.save("gnn_lstm_multistep.keras")


if __name__ == "__main__":
    main()
