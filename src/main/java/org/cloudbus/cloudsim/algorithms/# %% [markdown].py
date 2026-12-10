# %% [markdown]
# # So sánh độ chính xác của dự đoán quá tải (XGBoost) với thực tế
# 
# Notebook so sánh kết quả dự đoán quá tải của XGBoost (`xgboost_prs.csv`) với **mức sử dụng MIPS thực tế** (`vm_metrix_prediction.csv`).
# 
# - **Ngưỡng quá tải:** MIPS utilization ≥ **0.8** (khớp `MIPS_THRESHOLD = 0.8` trong `XGBoostOverloadClassifier`).
# - **Dự đoán:** mỗi dòng trong `xgboost_prs.csv` là kết quả phân loại của XGBoost tại thời điểm đó (`binary_class` = 1 ⇒ `OVERLOAD`, 0 ⇒ `NORMAL`).
# - **Thực tế:** giá trị `mips_utilization` được ghi cùng thời điểm trong `vm_metrix_prediction.csv` theo từng VM.
# 

# %%
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Đường dẫn dữ liệu (đặt cùng thư mục với notebook)
PRED_CSV = "xgboost_prs.csv"
ACTUAL_CSV = "vm_metrix_prediction.csv"
THRESHOLD = 0.8          # ngưỡng quá tải
MIN_TIME = 1005.0        # dữ liệu thực tế chỉ ghi từ thời điểm này

plt.rcParams["figure.facecolor"] = "white"
np.set_printoptions(precision=4, suppress=True)


# %% [markdown]
# ## 1. Đọc & làm sạch dữ liệu
# 
# `xgboost_prs.csv` có một vài dòng trùng lặp (cùng VM + thời điểm do chạy nhiều lần / log nhiều lần) → giữ dòng cuối cùng.
# 
# `vm_metrix_prediction.csv`: dữ liệu thực tế thô (mỗi VM 1 dòng / 5 đơn vị thời gian, chỉ từ t = 1005).

# %%
pred = pd.read_csv(PRED_CSV)
actual = pd.read_csv(ACTUAL_CSV)

# Loại bỏ dòng trùng (vm, time), giữ dòng cuối
pred = pred.drop_duplicates(subset=["vm_name", "time"], keep="last").copy()
pred["time"] = pred["time"].astype(float)
pred["binary_class"] = pred["binary_class"].astype(int)

actual["time"] = actual["time"].astype(float)
actual = actual.sort_values(["vm_name", "time"])

print(f"Dự đoán: {len(pred)} dòng (sau khi dedup), {pred['vm_name'].nunique()} VM")
print(f"Thực tế : {len(actual)} dòng, {actual['vm_name'].nunique()} VM")

# Gộp dự đoán với mức sử dụng MIPS thực tế tại cùng thời điểm
df = pred.merge(
    actual[["vm_name", "time", "mips_utilization"]],
    on=["vm_name", "time"], how="inner"
)
print(f"\nSố dòng ghép được (dự đoán có dữ liệu thực tế): {len(df)} / {len(pred)}")
print(f"Các dòng dự đoán sớm (t < {MIN_TIME:.0f}) không có dữ liệu thực tế sẽ không được so sánh: {len(pred) - len(df)}")

df["y_true"] = (df["mips_utilization"] >= THRESHOLD).astype(int)   # thực tế
df["y_pred"] = df["binary_class"].astype(int)                       # dự đoán
df.head()


# %% [markdown]
# ## 2. Bộ chỉ số đánh giá (không cần sklearn)

# %%
def confusion_matrix_2(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tp, fp, fn, tn

def compute_metrics(y_true, y_pred):
    tp, fp, fn, tn = confusion_matrix_2(y_true, y_pred)
    n = tp + fp + fn + tn
    accuracy  = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1,
        "n_samples": n,
    }

def fmt_m(m):
    return pd.Series({
        "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
        "Accuracy": round(m["accuracy"], 4),
        "Precision": round(m["precision"], 4),
        "Recall": round(m["recall"], 4),
        "F1": round(m["f1"], 4),
        "N": m["n_samples"],
    })


# %% [markdown]
# ## 3. Kết quả tổng thể

# %%
m = compute_metrics(df["y_true"], df["y_pred"])
overall = fmt_m(m)
overall.rename("Tổng thể").to_frame().T


# %% [markdown]
# ### Nhận xét
# - **Accuracy** = (TP + TN) / tổng số mẫu: tỷ lệ dự đoán đúng so với thực tế.
# - **Precision**: trong các lần dự đoán "quá tải", bao nhiêu % là đúng.
# - **Recall**: trong các lần thực tế quá tải, hệ thống dự đoán bắt được bao nhiêu %.
# - **F1**: trung bình điều hòa giữa Precision và Recall.
# 

# %% [markdown]
# ## 4. Ma trận nhầm lẫn (Confusion Matrix)

# %%
tp, fp, fn, tn = confusion_matrix_2(df["y_true"], df["y_pred"])
cm = np.array([[tn, fp], [fn, tp]])

fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Không quá tải\n(NORMAL)", "Quá tải\n(OVERLOAD)"])
ax.set_yticklabels(["Không quá tải\n(NORMAL)", "Quá tải\n(OVERLOAD)"])
ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                fontsize=16, color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.title(f"Confusion matrix (ngưỡng = {THRESHOLD})")
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 5. Kết quả theo từng VM
# 
# Xem thử độ chính xác có khác nhau giữa các VM không (fw1, vm01, vm02, vm03).

# %%
per_vm = []
for vm_name, g in df.groupby("vm_name"):
    m = compute_metrics(g["y_true"], g["y_pred"])
    row = fmt_m(m)
    row["vm_name"] = vm_name
    per_vm.append(row)

per_vm = pd.DataFrame(per_vm).set_index("vm_name")
per_vm


# %% [markdown]
# ## 6. Chuỗi thời gian: thực tế vs dự đoán
# 
# - **Đường xanh:** mức sử dụng MIPS thực tế theo thời gian.
# - **Đường đỏ ngang:** ngưỡng quá tải 0.8.
# - **Chấm cam:** thời điểm thực tế quá tải (MIPS ≥ 0.8).
# - **Chữ thập đỏ:** thời điểm mô hình dự đoán quá tải.
# 
# Ô màu xám: thời điểm dự đoán **đúng** (TP); ô đỏ: dự đoán quá tải **sai** (FP).

# %%
vms = sorted(df["vm_name"].unique())
fig, axes = plt.subplots(len(vms), 1, figsize=(16, 3.4 * len(vms)), sharex=True)

for ax, vm_name in zip(axes, vms):
    a = actual[actual["vm_name"] == vm_name].sort_values("time")
    d = df[df["vm_name"] == vm_name].sort_values("time")

    ax.plot(a["time"], a["mips_utilization"], color="#1f77b4", lw=1.2,
            label="MIPS utilization thực tế")
    ax.axhline(THRESHOLD, color="red", ls="--", lw=1, label=f"Ngưỡng {THRESHOLD}")

    tp = d[(d["y_true"] == 1) & (d["y_pred"] == 1)]
    fp = d[(d["y_true"] == 0) & (d["y_pred"] == 1)]
    fn = d[(d["y_true"] == 1) & (d["y_pred"] == 0)]

    ax.scatter(tp["time"], tp["mips_utilization"], color="green", marker="o", s=45,
               zorder=5, label=f"TP: dự đoán & thực tế quá tải ({len(tp)})")
    ax.scatter(fp["time"], fp["mips_utilization"], color="red", marker="x", s=80,
               zorder=5, label=f"FP: dự đoán quá tải nhưng thực tế không ({len(fp)})")
    ax.scatter(fn["time"], fn["mips_utilization"], color="orange", marker="o",
               s=45, facecolors="none", edgecolors="orange",
               zorder=5, label=f"FN: thực tế quá tải nhưng bỏ sót ({len(fn)})")

    ax.set_title(f"VM {vm_name}")
    ax.set_ylabel("MIPS utilization (0-1)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)

axes[-1].set_xlabel("Thời gian (đơn vị mô phỏng)")
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 7. Phân tích theo xác suất (probability)
# 
# Mô hình trả về xác suất quá tải. Dựa vào `probability` ta vẽ **ROC** và **PR curve** — ít phụ thuộc vào ngưỡng 0.5 nội tại của `binary_class`.

# %%
def roc_pr_curve(y_true, score):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score)
    s = score[order]; y = y_true[order]
    p_total = y.sum()
    n_total = len(y) - p_total

    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    fpr = fp / n_total if n_total else np.zeros_like(fp)
    tpr = tp / p_total if p_total else np.zeros_like(tp)
    precision = tp / (tp + fp)

    # Thêm điểm (0, 1) cho ROC và (1, ?) cho PR
    roc_x = np.r_[0.0, fpr, 1.0]
    roc_y = np.r_[0.0, tpr, 1.0]
    pr_x = np.r_[precision, 0.0]
    pr_y = np.r_[tpr, 0.0] if p_total else np.zeros_like(pr_x)

    def auc(x, y):
        return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))

    return auc(roc_x, roc_y), auc(pr_x[::-1], pr_y[::-1]), roc_x, roc_y, pr_x, pr_y, s, y

roc_auc, pr_auc, roc_x, roc_y, pr_x, pr_y, s, y = roc_pr_curve(df["y_true"], df["probability"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(roc_x, roc_y, label=f"XGBoost (AUC = {roc_auc:.4f})", lw=2)
ax1.plot([0, 1], [0, 1], ls="--", color="gray", label="Ngẫu nhiên (AUC = 0.5)")
ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
ax1.set_title("ROC Curve"); ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(pr_x, pr_y, label=f"XGBoost (AP ≈ {pr_auc:.4f})", lw=2)
base = df["y_true"].mean()
ax2.axhline(base, ls="--", color="gray", label=f"Baseline (tỷ lệ quá tải = {base:.3f})")
ax2.set_xlabel("Precision"); ax2.set_ylabel("Recall")
ax2.set_title("Precision-Recall Curve"); ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()
print(f"ROC AUC = {roc_auc:.4f} | PR AUC (AP) ≈ {pr_auc:.4f}")


# %% [markdown]
# ### Phân bố xác suất theo thực tế
# Xác suất model dự đoán khi VM thực sự quá tải so với khi không quá tải.

# %%
fig, ax = plt.subplots(figsize=(9, 5))
groups = [df.loc[df["y_true"] == v, "probability"].values for v in (0, 1)]
bp = ax.boxplot(groups, labels=["Không quá tải (thực tế)", "Quá tải (thực tế)"],
                showfliers=True, patch_artist=True)
for patch, color in zip(bp["boxes"], ["#9ecae1", "#fc9272"]):
    patch.set_facecolor(color)
ax.set_yscale("symlog")
ax.set_ylabel("Xác suất quá tải (log scale)")
ax.set_title("Phân bố xác suất dự đoán theo trạng thái thực tế")
plt.grid(alpha=0.3)
plt.show()


# %% [markdown]
# ## 8. Ground truth theo cửa sổ 70 mẫu (thay thế cho so sánh điểm)
# 
# Model XGBoost quyết định dựa trên **cửa sổ 70 mẫu gần nhất** (tính features: mean, max, overload_ratio...),
# không chỉ riêng điểm tại thời điểm t. Có thể so sánh thêm với định nghĩa thực tế: **"quá tải nếu đỉnh (max) mức sử dụng trong cửa sổ 70 mẫu cuối ≥ 0.8"**.
# 
# > ⚠️ `vm_metrix_prediction.csv` chỉ ghi từ t ≥ 1005, nên các cửa sổ đầu (chưa đủ 70 mẫu) sẽ dùng số mẫu hiện có.

# %%
def window_max_label(g):
    g = g.sort_values("time")
    v = g["mips_utilization"].to_numpy()
    out = []
    for i in range(len(v)):
        start = max(0, i - 69)          # cửa sổ 70 mẫu kết thúc tại i
        out.append(1 if v[start:i + 1].max() >= THRESHOLD else 0)
    return g.assign(y_true_window=out)

actual_w = actual.groupby("vm_name", group_keys=False).apply(window_max_label)
df = df.merge(actual_w[["vm_name", "time", "y_true_window"]], on=["vm_name", "time"], how="left")

m2 = compute_metrics(df["y_true_window"], df["y_pred"])
res = pd.concat([overall.rename("Điểm tức thời"),
                 fmt_m(m2).rename("Cửa sổ 70 mẫu (max ≥ 0.8)")], axis=1)
res


# %% [markdown]
# ## 9. Diễn biến độ chính xác theo thời gian
# 
# Accuracy trong từng khoảng thời gian để xem mô hình ổn định hay suy giảm theo thời gian mô phỏng.

# %%
df["time_bin"] = (df["time"] // 1000) * 1000
trend_rows = []
for tb, g in df.groupby("time_bin"):
    trend_rows.append({
        "time_bin": tb,
        "accuracy": compute_metrics(g["y_true"], g["y_pred"])["accuracy"],
        "n_pred": len(g),
    })
trend = pd.DataFrame(trend_rows)

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.bar(trend["time_bin"].astype(int), trend["accuracy"], width=700, color="#74c476", alpha=0.85,
       label="Accuracy")
for _, row in trend.iterrows():
    ax.text(row["time_bin"], row["accuracy"] + 0.02, f"{row['n_pred']}", ha="center", fontsize=8)
ax.axhline(1.0, ls="--", color="gray")
ax.set_ylim(0, 1.15); ax.set_xlabel("Khoảng thời gian (bắt đầu từ ...000)")
ax.set_ylabel("Accuracy"); ax.set_title("Độ chính xác theo thời gian (số trong cột = số dự đoán)")
ax.legend(); plt.grid(alpha=0.3)
plt.show()


# %% [markdown]
# ## 10. Kết luận
# 
# Tóm tắt các con số chính:

# %%
print("=== KẾT QUẢ TỔNG THỂ (ngưỡng 0.8) ===")
print(f"Số mẫu so sánh       : {m['n_samples']:,}")
print(f"Thực tế quá tải       : {m['TP'] + m['FN']:,} lần ({100 * (m['TP']+m['FN']) / m['n_samples']:.1f}%)")
print(f"Dự đoán quá tải       : {m['TP'] + m['FP']:,} lần")
print(f"Accuracy              : {m['accuracy']:.4f}")
print(f"Precision             : {m['precision']:.4f}  (dự đoán quá tải đúng {100*m['precision']:.1f}%)")
print(f"Recall                : {m['recall']:.4f}  (bắt được {100*m['recall']:.1f}% các lần quá tải thực tế)")
print(f"F1                    : {m['f1']:.4f}")



