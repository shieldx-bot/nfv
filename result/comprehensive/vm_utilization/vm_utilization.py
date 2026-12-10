"""
So sánh VM (Virtual Machine) CPU Utilization giữa các chiến thuật
(Passive / Reactive / Reactive + Placement...)
Chuẩn trình bày: IEEE / tạp chí khoa học (font Times, DPI cao, vector PDF)

Định dạng file vm_utilization.csv (KHÔNG có header):
    cột 1: vm_id        (ví dụ: web-server-01, db-server-02, fw-edge-01, ...)
    cột 2: timestep      (mốc thời gian, số nguyên/thực tăng dần)
    cột 3: utilization   (tỉ lệ sử dụng CPU tại thời điểm đó, 0.0 - 1.0)

Yêu cầu thư viện:
    pip install pandas numpy matplotlib scipy --break-system-packages

GHI CHÚ SỬA ĐỔI (so với bản gốc):
    - KHÔNG thay đổi bất kỳ phép toán nào trên dữ liệu: vẫn chỉ dùng
      groupby(...).mean() / .std() / .max() / .min() (trung bình cộng
      giữa các VM/thời điểm) — không nội suy, không làm mịn
      (không rolling/savgol/spline), không lọc bỏ điểm dữ liệu nào.
    - Chỉ chỉnh phần TRÌNH BÀY (layout) để title/label/legend không
      bị các thành phần khác che mất:
        1) Dùng constrained_layout thay cho tight_layout (xử lý tốt
           hơn khi có colorbar, legend ngoài khung, title dài).
        2) Tăng bề rộng figure cho các biểu đồ có trục X là danh sách
           chiến thuật (7 tên, có tên rất dài) -> dùng khổ 2 cột IEEE.
        3) Xoay nhãn trục X 30-45 độ, căn phải, để không chồng lên nhau.
        4) Đưa legend ra ngoài khung vẽ (bên dưới hoặc bên phải) khi
           có nhiều series, tránh che đường dữ liệu / tiêu đề.
        5) Tăng pad cho title, chừa margin trên đủ chỗ.
        6) Bar chart: dịch nhãn giá trị lên bằng annotate + rút gọn
           số thập phân, đồng thời nới ylim để nhãn không đụng title.
"""

import os
from itertools import combinations

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import stats

# =====================================================================
# 1. CẤU HÌNH CHUẨN TRÌNH BÀY IEEE
# =====================================================================
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,      # nhúng font dạng vector, tránh lỗi khi nộp bài
    "ps.fonttype": 42,
})

# Khổ 2 cột IEEE (~7.16in) dùng cho MỌI biểu đồ ở đây, vì có 7 chiến thuật
# với tên rất dài -> khổ 1 cột (3.5in) không đủ chỗ cho legend/nhãn trục X
# và sẽ luôn bị chồng chéo hoặc bị matplotlib "collapse axes to zero".
FIG_WIDTH_2COL = 7.16
FIG_HEIGHT_1COL = 3.6   # dùng cho timeseries (legend nằm dưới trục)
FIG_HEIGHT_BAR = 3.6
FIG_HEIGHT_BOX = 3.6

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9", "#E69F00"]
LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

OUTPUT_DIR = "/home/shieldx/Documents/project/CloudSimSDN/result/comprehensive/vm_utilization"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================================
# 2. ĐƯỜNG DẪN DỮ LIỆU — GIỮ NGUYÊN theo cấu trúc bạn đang dùng
# =====================================================================
BASE = "/home/shieldx/Documents/project/CloudSimSDN/result"

STRATEGIES = {
    "Passive": f"{BASE}/Passive/v2",
    "Reactive": f"{BASE}/Reactive/v2",
    "Reactive + Placement (TOPSIS-ENTROPY)": f"{BASE}/Reactive + Placement/topsis-entropy",
    "Reactive + Placement (AMS)": f"{BASE}/Reactive + Placement/Aggressive Migration Strategy",
    "Reactive + Placement (DBN-TABU-SEARCH)": f"{BASE}/Reactive + Placement/DBN Tabu Search",
    "Reactive + Placement (ISSA)": f"{BASE}/Reactive + Placement/supersapso_issa",
    "Reactive + Placement (OLAIA)": f"{BASE}/Reactive + Placement/OLAIA",
}

VM_UTIL_FILES = {name: f"{path}/vm_utilization.csv" for name, path in STRATEGIES.items()}

names = list(STRATEGIES.keys())


def load_csv(path):
    return pd.read_csv(path, header=None, names=["vm", "t", "value"])


# =====================================================================
# 3. PHÂN TÍCH THỐNG KÊ (KHÔNG THAY ĐỔI LOGIC TÍNH TOÁN)
# =====================================================================
def analyze_metric(files, metric_name, unit, agg="mean"):
    """
    agg = 'mean' -> dùng cho utilization (tỉ lệ sử dụng tại từng thời điểm, không cộng dồn)
    agg = 'sum'  -> dùng cho các đại lượng tích lũy (energy, ...)

    Toàn bộ phép tổng hợp chỉ là trung bình cộng / tổng cộng dồn thông
    thường của pandas groupby — không có bước làm mịn hay chỉnh sửa
    giá trị dữ liệu gốc nào được thêm vào.
    """
    data = {name: load_csv(path) for name, path in files.items()}

    if agg == "sum":
        timeseries = {n: df.groupby("t")["value"].sum() for n, df in data.items()}
        per_vm = {n: df.groupby("vm")["value"].sum() for n, df in data.items()}
    else:
        timeseries = {n: df.groupby("t")["value"].mean() for n, df in data.items()}
        per_vm = {n: df.groupby("vm")["value"].mean() for n, df in data.items()}

    grand = {n: (s.sum() if agg == "sum" else s.mean()) for n, s in per_vm.items()}

    print(f"\n{'='*60}\n{metric_name.upper()}\n{'='*60}")
    print(f"=== {'Tổng' if agg=='sum' else 'Trung bình'} {metric_name} toàn hệ thống ===")
    for n, v in grand.items():
        print(f"{n}: {v:.4f} {unit}")

    # --- Kiểm định thống kê ---
    groups = [per_vm[n].values for n in names]
    h_stat, p_value = stats.kruskal(*groups)
    print(f"\nKruskal-Wallis: H={h_stat:.3f}, p={p_value:.4g} "
          f"-> {'có ý nghĩa' if p_value < 0.05 else 'không có ý nghĩa'} (alpha=0.05)")

    pairs = list(combinations(names, 2))
    alpha_c = 0.05 / len(pairs)
    print(f"Post-hoc Mann-Whitney U (Bonferroni alpha={alpha_c:.4f}):")
    for a, b in pairs:
        u, p = stats.mannwhitneyu(per_vm[a], per_vm[b], alternative="two-sided")
        sig = "có ý nghĩa" if p < alpha_c else "không có ý nghĩa"
        print(f"  {a} vs {b}: U={u:.1f}, p={p:.4g} -> {sig}")

    return {
        "timeseries": timeseries,
        "per_vm": per_vm,
        "grand": grand,
    }


# =====================================================================
# 4. CÁC HÀM VẼ BIỂU ĐỒ (CHỈ CHỈNH LAYOUT, KHÔNG ĐỤNG SỐ LIỆU)
# =====================================================================
def _short_labels(names_list, max_len=18):
    """Tạo nhãn rút gọn dùng cho trục X (bar/box/heatmap) kèm chú thích
    đầy đủ tên trong legend/caption, để tránh nhãn quá dài gây chồng chéo.
    Không đụng tới dữ liệu số, chỉ là chuỗi hiển thị."""
    short = []
    for n in names_list:
        if len(n) <= max_len:
            short.append(n)
        else:
            # Rút gọn "Reactive + Placement (XYZ)" -> "R+P (XYZ)"
            s = n.replace("Reactive + Placement", "R+P")
            short.append(s)
    return short


def plot_timeseries(result, metric_name, unit, filename_prefix):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_1COL),
                            constrained_layout=True)
    for i, (n, series) in enumerate(result["timeseries"].items()):
        ax.plot(series.index, series.values,
                color=COLORS[i % len(COLORS)],
                linestyle=LINESTYLES[i % len(LINESTYLES)],
                linewidth=1.1,
                label=n)
    ax.set_xlabel("Time step")
    ax.set_ylabel(f"{metric_name} ({unit})")
    ax.set_title(f"{metric_name} over time by strategy", pad=8)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)

    # 7 series -> legend bên trong dễ che dữ liệu/title, đưa xuống dưới trục
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=3,
        frameon=False,
        fontsize=7,
        columnspacing=1.2,
        handlelength=1.8,
    )

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_timeseries.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_timeseries.png")
    plt.close(fig)


def plot_bar(result, metric_name, unit, filename_prefix):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_BAR),
                            constrained_layout=True)
    means = [result["per_vm"][n].mean() for n in names]
    stds = [result["per_vm"][n].std() for n in names]
    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=3, color=COLORS[:len(names)],
                   edgecolor="black", linewidth=0.6)

    labels = _short_labels(names)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(f"Mean {metric_name.lower()} per VM ({unit})")
    ax.set_title(f"Average {metric_name.lower()} per VM", pad=10)

    # Nới trần trục Y để chỗ cho nhãn giá trị + error bar, tránh đụng title
    top = max(m + s for m, s in zip(means, stds))
    ax.set_ylim(0, top * 1.22)

    for i, (v, s) in enumerate(zip(means, stds)):
        ax.annotate(f"{v:.3f}", xy=(i, v + s), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_mean_bar.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_mean_bar.png")
    plt.close(fig)
    return means, stds


def plot_boxplot(result, metric_name, unit, filename_prefix):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_BOX),
                            constrained_layout=True)
    box_data = [result["per_vm"][n].values for n in names]
    labels = _short_labels(names)
    try:
        bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, widths=0.5)
    except TypeError:
        bp = ax.boxplot(box_data, labels=labels, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(f"{metric_name} per VM ({unit})")
    ax.set_title(f"Distribution of per-VM {metric_name.lower()}", pad=10)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.png")
    plt.close(fig)


def plot_heatmap(result, metric_name, unit, filename_prefix, cmap="viridis"):
    # Một số chiến thuật (đặc biệt Reactive + Placement) tạo thêm các VM
    # nhân bản/di trú dạng "*-dupNN" không tồn tại ở các chiến thuật khác
    # (ví dụ Passive không di trú nên không có VM dup nào). Nếu ghép thẳng
    # thành 1 bảng, các ô thiếu sẽ là NaN và imshow vẽ thành ô trắng, trông
    # như lỗi màu sắc.
    #
    # Theo yêu cầu: KHÔNG gán 0, KHÔNG suy diễn giá trị cho ô thiếu — chỉ
    # loại bỏ khỏi heatmap những VM không xuất hiện ở đủ mọi chiến thuật,
    # để so sánh công bằng trên đúng tập VM gốc chung. Giá trị của các VM
    # còn lại giữ nguyên, không hề bị sửa.
    heatmap_df = pd.DataFrame({n: result["per_vm"][n] for n in names})
    n_before = len(heatmap_df)
    heatmap_df = heatmap_df.dropna(axis=0, how="any")
    n_after = len(heatmap_df)
    if n_after < n_before:
        dropped = n_before - n_after
        print(f"[heatmap] Bỏ {dropped} VM không có mặt ở đủ mọi chiến thuật "
              f"(ví dụ VM '*-dupNN' do di trú) -> chỉ giữ {n_after} VM gốc chung.")
    heatmap_df = heatmap_df.reindex(sorted(heatmap_df.index))  # sắp theo alphabet (tên VM có ý nghĩa)
    n_vms = len(heatmap_df)
    labels = _short_labels(names)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, max(3.2, n_vms * 0.16)),
                            constrained_layout=True)
    im = ax.imshow(heatmap_df.values, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(n_vms))
    ax.set_yticklabels(heatmap_df.index, fontsize=5.5)
    ax.set_xlabel("Strategy")
    ax.set_ylabel("VM")
    ax.set_title(f"Per-VM {metric_name.lower()} heatmap", pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(f"{metric_name} ({unit})", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.png")
    plt.close(fig)


# =====================================================================
# 5. CHẠY PHÂN TÍCH — VM UTILIZATION
# =====================================================================
vm_util_result = analyze_metric(VM_UTIL_FILES, "VM Utilization", "%", agg="mean")
plot_timeseries(vm_util_result, "Mean VM CPU utilization", "%", "fig1_vm_util")
means, stds = plot_bar(vm_util_result, "VM Utilization", "%", "fig2_vm_util")
plot_boxplot(vm_util_result, "VM Utilization", "%", "fig3_vm_util")
plot_heatmap(vm_util_result, "VM Utilization", "%", "fig4_vm_util", cmap="viridis")

# Độ lệch chuẩn utilization giữa các VM = thước đo mức độ CÂN BẰNG TẢI giữa các VM
print(f"\n{'='*60}\nMỨC ĐỘ CÂN BẰNG TẢI GIỮA CÁC VM\n{'='*60}")
for n in names:
    std_val = vm_util_result["per_vm"][n].std()
    print(f"{n}: std(utilization) = {std_val:.4f}  (càng thấp = tải càng cân bằng)")
most_balanced = min(names, key=lambda n: vm_util_result["per_vm"][n].std())
print(f"=> Chiến thuật cân bằng tải VM tốt nhất: {most_balanced}")

# =====================================================================
# 6. BẢNG TÓM TẮT (đưa thẳng vào bài báo dạng LaTeX/Markdown)
# =====================================================================
summary = pd.DataFrame({
    "Mean VM Utilization (%)": [vm_util_result["grand"][n] for n in names],
    "Std VM Utilization (Load Balance)": [vm_util_result["per_vm"][n].std() for n in names],
    "Max VM Utilization (%)": [vm_util_result["per_vm"][n].max() for n in names],
    "Min VM Utilization (%)": [vm_util_result["per_vm"][n].min() for n in names],
}, index=names)

print(f"\n{'='*60}\nBẢNG TÓM TẮT\n{'='*60}")
print(summary.round(4))
summary.round(4).to_csv(f"{OUTPUT_DIR}/summary_table_vm_util.csv")

print(f"\nĐã lưu toàn bộ hình vào: {OUTPUT_DIR}/")
print("  - fig1: VM utilization theo thời gian (timeseries)")
print("  - fig2: VM utilization trung bình mỗi VM (bar, mean±std)")
print("  - fig3: Phân phối VM utilization (boxplot)")
print("  - fig4: Heatmap VM utilization (n VM x chiến thuật)")
print("  - summary_table_vm_util.csv")

plt.show()