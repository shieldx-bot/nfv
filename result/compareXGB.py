"""
Đánh giá mô hình XGBoost phát hiện lỗi (OVERLOAD) từ 2 file dữ liệu thật,
xuất biểu đồ theo CHUẨN ĐỊNH DẠNG IEEE (dùng cho bài báo khoa học):
  - Font Serif (Times New Roman / Liberation Serif)
  - Cỡ chữ phù hợp cột đơn IEEE (3.5 inch) hoặc 2 cột (7.16 inch)
  - Không màu mè, viền đen, lưới nhạt, độ phân giải cao
  - Xuất cả .png (300 dpi) và .pdf (vector) để chèn vào LaTeX

Yêu cầu thư viện:
    pip install pandas numpy scikit-learn matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    accuracy_score, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
)

# ------------------------------------------------------------------
# 0) CẤU HÌNH CHUNG
# ------------------------------------------------------------------
PRED_FILE = "/home/shieldx/Documents/project_backup/project/CloudSimSDN/xgboost_prs.csv"
METRIC_FILE = "/home/shieldx/Documents/project_backup/project/CloudSimSDN/vm_metrix_prediction.csv"
OVERLOAD_THRESHOLD = 0.6 
WINDOW_SIZE = 20

# --- Cấu hình style chuẩn IEEE ---
IEEE_COL_WIDTH = 3.5   # inch, chiều rộng 1 cột IEEE (double-column paper)
IEEE_FULL_WIDTH = 7.16  # inch, chiều rộng full-page (2 cột)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.2,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.edgecolor": "black",
    "axes.axisbelow": True,
})

GRAY_DARK = "#333333"
GRAY_MED = "#777777"

# ------------------------------------------------------------------
# 1) ĐỌC DỮ LIỆU VÀ TÍNH GROUND TRUTH
# ------------------------------------------------------------------
df_pred = pd.read_csv(PRED_FILE).drop_duplicates(subset=["vm_name", "time"]).reset_index(drop=True)
df_metric = pd.read_csv(METRIC_FILE)


def ground_truth_label(row, metric_df, threshold, window):
    T = row["time"]
    vm = row["vm_name"]
    w = metric_df[
        (metric_df["vm_name"] == vm) &
        (metric_df["time"] > T - window) &
        (metric_df["time"] <= T)
    ]
    if len(w) == 0:
        return np.nan
    return int((w["mips_utilization"] >= threshold).any())


df_pred["ground_truth"] = df_pred.apply(
    lambda r: ground_truth_label(r, df_metric, OVERLOAD_THRESHOLD, WINDOW_SIZE), axis=1
)
df_eval = df_pred.dropna(subset=["ground_truth"]).copy()
df_eval["ground_truth"] = df_eval["ground_truth"].astype(int)

y_true = df_eval["ground_truth"]
y_pred = df_eval["binary_class"].astype(int)
y_prob = df_eval["probability"]

# ------------------------------------------------------------------
# 2) TÍNH CÁC CHỈ SỐ
# ------------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
roc_auc = roc_auc_score(y_true, y_prob)
pr_auc = average_precision_score(y_true, y_prob)

print("=== KẾT QUẢ ===")
print(f"N = {len(df_eval)}  (NORMAL={int((y_true==0).sum())}, OVERLOAD={int((y_true==1).sum())})")
print(f"Confusion Matrix:\n{cm}")
print(f"Accuracy={accuracy:.4f}  Precision={precision:.4f}  Recall={recall:.4f}  "
      f"F1={f1:.4f}  Specificity={specificity:.4f}  ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}")

# ==================================================================
# HÌNH 1: CONFUSION MATRIX (đơn sắc, chuẩn IEEE, 1 cột)
# ==================================================================
fig1, ax1 = plt.subplots(figsize=(IEEE_COL_WIDTH, IEEE_COL_WIDTH * 0.85))

im = ax1.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max())

labels = ["Normal", "Overload"]
tag = np.array([["TN", "FP"], ["FN", "TP"]])
for i in range(2):
    for j in range(2):
        val = cm[i, j]
        color = "white" if val > cm.max() * 0.55 else "black"
        ax1.text(j, i - 0.12, f"{val}", ha="center", va="center",
                  fontsize=10, weight="bold", color=color)
        ax1.text(j, i + 0.20, tag[i, j], ha="center", va="center",
                  fontsize=7.5, color=color, style="italic")

ax1.set_xticks([0, 1]); ax1.set_xticklabels([f"Predicted\n{l}" for l in labels])
ax1.set_yticks([0, 1]); ax1.set_yticklabels([f"Actual\n{l}" for l in labels])
ax1.set_xlim(-0.5, 1.5); ax1.set_ylim(1.5, -0.5)
ax1.grid(False)
for spine in ax1.spines.values():
    spine.set_visible(True)
    spine.set_color("black")
    spine.set_linewidth(0.8)

# lưới chia ô
ax1.set_xticks(np.arange(-0.5, 2, 1), minor=True)
ax1.set_yticks(np.arange(-0.5, 2, 1), minor=True)
ax1.grid(which="minor", color="black", linewidth=0.6)
ax1.tick_params(which="minor", length=0)

fig1.tight_layout()
fig1.savefig("confusion_matrix_ieee.png")
fig1.savefig("confusion_matrix_ieee.pdf")
plt.close(fig1)
print("Đã lưu: confusion_matrix_ieee.png / .pdf")

# ==================================================================
# HÌNH 2: BẢNG CHỈ SỐ DẠNG TABLE-STYLE FIGURE (đơn sắc)
# ==================================================================
metrics_rows = [
    ("Accuracy", f"{accuracy:.3f}"),
    ("Precision", f"{precision:.3f}"),
    ("Recall", f"{recall:.3f}"),
    ("F1-score", f"{f1:.3f}"),
    ("Specificity", f"{specificity:.3f}"),
    ("ROC-AUC", f"{roc_auc:.3f}"),
    ("PR-AUC", f"{pr_auc:.3f}"),
]

fig2, ax2 = plt.subplots(figsize=(IEEE_COL_WIDTH, 2.2))
ax2.axis("off")
tbl = ax2.table(
    cellText=metrics_rows,
    colLabels=["Metric", "Value"],
    cellLoc="left", colLoc="left", loc="center",
    colWidths=[0.65, 0.35],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1, 1.35)
for j in range(2):
    cell = tbl[0, j]
    cell.set_facecolor("white")
    cell.set_text_props(weight="bold")
    cell.set_edgecolor("black")
for i in range(1, len(metrics_rows) + 1):
    for j in range(2):
        tbl[i, j].set_edgecolor("black")
        tbl[i, j].set_facecolor("white")
fig2.tight_layout()
fig2.savefig("metrics_table_ieee.png")
fig2.savefig("metrics_table_ieee.pdf")
plt.close(fig2)
print("Đã lưu: metrics_table_ieee.png / .pdf")

# ==================================================================
# HÌNH 3: BAR CHART (đơn sắc + hatch pattern thay cho màu, chuẩn IEEE)
# ==================================================================
bar_names = list(dict.fromkeys(["Accuracy", "Precision", "Recall", "F1-score",
                                 "Specificity", "ROC-AUC", "PR-AUC"]))
bar_vals = [accuracy, precision, recall, f1, specificity, roc_auc, pr_auc]
hatches = ["", "//", "xx", "\\\\", "..", "++", "oo"]

fig3, ax3 = plt.subplots(figsize=(IEEE_COL_WIDTH, IEEE_COL_WIDTH * 0.78))
bars = ax3.bar(bar_names, bar_vals, color="white", edgecolor="black", linewidth=0.8)
for bar, h in zip(bars, hatches):
    bar.set_hatch(h)
for bar, v in zip(bars, bar_vals):
    ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
              ha="center", va="bottom", fontsize=7.5)
ax3.set_ylim(0, 1.15)
ax3.set_ylabel("Score")
ax3.axhline(0.5, color="black", linestyle="--", linewidth=0.6)
plt.xticks(rotation=30, ha="right")
ax3.grid(axis="y", alpha=0.3)
ax3.grid(axis="x", visible=False)
fig3.tight_layout()
fig3.savefig("metrics_barchart_ieee.png")
fig3.savefig("metrics_barchart_ieee.pdf")
plt.close(fig3)
print("Đã lưu: metrics_barchart_ieee.png / .pdf")

# ==================================================================
# HÌNH 4: ROC CURVE (chuẩn IEEE, đơn sắc)
# ==================================================================
fpr, tpr, _ = roc_curve(y_true, y_prob)
fig4, ax4 = plt.subplots(figsize=(IEEE_COL_WIDTH, IEEE_COL_WIDTH * 0.9))
ax4.plot(fpr, tpr, color="black", linewidth=1.3, label=f"XGBoost (AUC = {roc_auc:.3f})")
ax4.plot([0, 1], [0, 1], color=GRAY_MED, linestyle="--", linewidth=0.8, label="Random")
ax4.set_xlabel("False Positive Rate")
ax4.set_ylabel("True Positive Rate")
ax4.set_xlim(0, 1); ax4.set_ylim(0, 1.02)
ax4.legend(loc="lower right", frameon=True, edgecolor="black", fancybox=False)
fig4.tight_layout()
fig4.savefig("roc_curve_ieee.png")
fig4.savefig("roc_curve_ieee.pdf")
plt.close(fig4)
print("Đã lưu: roc_curve_ieee.png / .pdf")

# ==================================================================
# HÌNH 5: PRECISION-RECALL CURVE (chuẩn IEEE, đơn sắc)
# ==================================================================
prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
fig5, ax5 = plt.subplots(figsize=(IEEE_COL_WIDTH, IEEE_COL_WIDTH * 0.9))
ax5.plot(rec_curve, prec_curve, color="black", linewidth=1.3,
          label=f"XGBoost (AP = {pr_auc:.3f})")
baseline = y_true.mean()
ax5.axhline(baseline, color=GRAY_MED, linestyle="--", linewidth=0.8,
            label=f"Baseline ({baseline:.3f})")
ax5.set_xlabel("Recall")
ax5.set_ylabel("Precision")
ax5.set_xlim(0, 1); ax5.set_ylim(0, 1.02)
ax5.legend(loc="upper right", frameon=True, edgecolor="black", fancybox=False)
fig5.tight_layout()
fig5.savefig("pr_curve_ieee.png")
fig5.savefig("pr_curve_ieee.pdf")
plt.close(fig5)
print("Đã lưu: pr_curve_ieee.png / .pdf")

print("\nHoàn tất! Tất cả biểu đồ đã được xuất theo chuẩn IEEE (.png 600dpi + .pdf vector).") 