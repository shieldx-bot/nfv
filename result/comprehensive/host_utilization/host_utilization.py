"""
So sánh Host CPU Utilization giữa các chiến thuật
(Passive / Reactive / Reactive + Placement...)
Chuẩn trình bày: IEEE / tạp chí khoa học (font Times, DPI cao, vector PDF)

Định dạng file CSV đầu vào (KHÔNG có header):
    cột 1: host_id      (ví dụ: host1, host2, ...)
    cột 2: timestep      (mốc thời gian, số nguyên/thực tăng dần)
    cột 3: giá trị        (utilization tại thời điểm đó)

Yêu cầu thư viện:
    pip install pandas numpy matplotlib scipy --break-system-packages

GHI CHÚ SỬA ĐỔI (so với bản gốc):
    - KHÔNG thay đổi bất kỳ phép toán nào trên dữ liệu: vẫn chỉ dùng
      groupby(...).mean() / .sum() / .std() (trung bình cộng/tổng giữa
      các host/thời điểm) — không nội suy, không làm mịn, không lọc
      bỏ điểm dữ liệu nào.

    - ĐỒNG BỘ PHONG CÁCH TRÌNH BÀY với vm_utilization.py / vm_bw_utilization.py /
      sw_energy.py / link_utilization.py (bản cập nhật mới nhất), vì giờ đây
      có 7 chiến thuật (kể cả các tên rất dài dạng "Reactive + Placement (XYZ)"),
      khổ hẹp cũ (3.5in) sẽ không đủ chỗ và gây chồng chéo nhãn/legend/title:
        1) Dùng constrained_layout thay cho tight_layout (xử lý tốt hơn
           khi có colorbar, legend ngoài khung, title dài).
        2) Dùng khổ 2 cột IEEE (7.16in) cho MỌI biểu đồ thay vì khổ 1
           cột (3.5in) cũ.
        3) Mở rộng bảng màu/linestyle lên đủ 7 phần tử.
        4) Thêm hàm _short_labels() để rút gọn "Reactive + Placement"
           -> "R+P" trên trục X (bar/box/heatmap), tránh nhãn quá dài.
        5) Xoay nhãn trục X 30 độ, căn phải, để không chồng lên nhau
           (thay vì 10-20 độ cũ).
        6) Đưa legend timeseries ra ngoài khung (xuống dưới trục) với
           ncol=3 để chứa gọn 7 chiến thuật, thay vì loc="best" (dễ che
           dữ liệu/title khi có nhiều series).
        7) Tăng pad cho title, chừa margin trên đủ chỗ.
        8) Bar chart: dịch nhãn giá trị lên bằng annotate (thay vì
           ax.text thủ công) và nới ylim để nhãn không đụng title.
        9) Heatmap: tăng figsize theo chiều rộng 2 cột và xoay nhãn 30 độ.

    - HIỂN THỊ SỐ THỰC: 6 chữ số sau dấu phẩy (6f) — áp dụng cho print,
      nhãn bar chart, và khi ghi CSV. Không làm thay đổi giá trị float64
      gốc trong RAM khi tính toán.
"""

import os
from itertools import combinations

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import stats

# =====================================================================
# 0. CẤU HÌNH HIỂN THỊ SỐ THỰC — 6 CHỮ SỐ SAU DẤU PHẨY
# =====================================================================
FLOAT_FMT = "{:.6f}"

pd.set_option("display.float_format", FLOAT_FMT.format)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)

np.set_printoptions(precision=6, suppress=False,
                    linewidth=np.inf, threshold=np.inf)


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

OUTPUT_DIR = "/home/shieldx/Documents/project/CloudSimSDN/result/comprehensive/host_utilization"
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

UTIL_FILES = {name: f"{path}/host_utilization.csv" for name, path in STRATEGIES.items()}

names = list(STRATEGIES.keys())


def load_csv(path):
    return pd.read_csv(path, header=None, names=["host", "t", "value"])


def host_sort_key(h):
    digits = "".join(ch for ch in str(h) if ch.isdigit())
    return int(digits) if digits else str(h)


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


# =====================================================================
# 3. HÀM PHÂN TÍCH + VẼ DÙNG CHUNG CHO UTILIZATION (KHÔNG ĐỔI LOGIC TÍNH TOÁN)
# =====================================================================
def analyze_metric(files, metric_name, unit, agg="sum"):
    """
    agg = 'sum'  -> dùng cho energy (tổng tiêu thụ tích lũy)
    agg = 'mean' -> dùng cho utilization (mức sử dụng trung bình, vì % không cộng dồn có ý nghĩa)
    """
    data = {name: load_csv(path) for name, path in files.items()}

    # Diễn biến theo thời gian (tổng/trung bình toàn hệ thống tại mỗi timestep)
    if agg == "sum":
        timeseries = {n: df.groupby("t")["value"].sum() for n, df in data.items()}
        per_host = {n: df.groupby("host")["value"].sum() for n, df in data.items()}
    else:
        timeseries = {n: df.groupby("t")["value"].mean() for n, df in data.items()}
        per_host = {n: df.groupby("host")["value"].mean() for n, df in data.items()}

    grand = {n: (s.sum() if agg == "sum" else s.mean()) for n, s in per_host.items()}

    print(f"\n{'='*60}\n{metric_name.upper()}\n{'='*60}")
    print(f"=== {'Tổng' if agg=='sum' else 'Trung bình'} {metric_name} toàn hệ thống ===")
    for n, v in grand.items():
        print(f"{n}: {v:.6f} {unit}")

    # --- Kiểm định thống kê ---
    groups = [per_host[n].values for n in names]
    h_stat, p_value = stats.kruskal(*groups)
    print(f"\nKruskal-Wallis: H={h_stat:.6f}, p={p_value:.6f} "
          f"-> {'có ý nghĩa' if p_value < 0.05 else 'không có ý nghĩa'} (alpha=0.05)")

    pairs = list(combinations(names, 2))
    alpha_c = 0.05 / len(pairs)
    print(f"Post-hoc Mann-Whitney U (Bonferroni alpha={alpha_c:.6f}):")
    for a, b in pairs:
        u, p = stats.mannwhitneyu(per_host[a], per_host[b], alternative="two-sided")
        sig = "có ý nghĩa" if p < alpha_c else "không có ý nghĩa"
        print(f"  {a} vs {b}: U={u:.6f}, p={p:.6f} -> {sig}")

    return {
        "timeseries": timeseries,
        "per_host": per_host,
        "grand": grand,
    }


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
    means = [result["per_host"][n].mean() for n in names]
    stds = [result["per_host"][n].std() for n in names]
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=3, color=COLORS[:len(names)],
           edgecolor="black", linewidth=0.6)

    labels = _short_labels(names)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(f"Mean {metric_name.lower()} per host ({unit})")
    ax.set_title(f"Average {metric_name.lower()} per host", pad=10)

    # Nới trần trục Y để chỗ cho nhãn giá trị + error bar, tránh đụng title
    top = max(m + s for m, s in zip(means, stds))
    ax.set_ylim(0, top * 1.22)

    for i, (v, s) in enumerate(zip(means, stds)):
        ax.annotate(f"{v:.6f}", xy=(i, v + s), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_mean_bar.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_mean_bar.png")
    plt.close(fig)
    return means, stds


def plot_boxplot(result, metric_name, unit, filename_prefix):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_BOX),
                            constrained_layout=True)
    box_data = [result["per_host"][n].values for n in names]
    labels = _short_labels(names)
    try:
        bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, widths=0.5)
    except TypeError:
        bp = ax.boxplot(box_data, labels=labels, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(f"{metric_name} per host ({unit})")
    ax.set_title(f"Distribution of per-host {metric_name.lower()}", pad=10)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.png")
    plt.close(fig)


def plot_heatmap(result, metric_name, unit, filename_prefix, cmap="YlOrRd"):
    heatmap_df = pd.DataFrame({n: result["per_host"][n] for n in names})
    heatmap_df = heatmap_df.reindex(sorted(heatmap_df.index, key=host_sort_key))
    n_hosts = len(heatmap_df)
    labels = _short_labels(names)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, max(3.2, n_hosts * 0.16)),
                            constrained_layout=True)
    im = ax.imshow(heatmap_df.values, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(n_hosts))
    ax.set_yticklabels(heatmap_df.index, fontsize=6)
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Host")
    ax.set_title(f"Per-host {metric_name.lower()} heatmap", pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(f"{metric_name} ({unit})", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.png")
    plt.close(fig)


# =====================================================================
# 4. CHẠY PHÂN TÍCH — UTILIZATION
# =====================================================================
# Lưu ý: utilization dùng agg='mean' vì đây là tỉ lệ sử dụng CPU tại từng thời điểm,
# không nên cộng dồn theo thời gian như energy.
util_result = analyze_metric(UTIL_FILES, "Utilization", "%", agg="mean")
plot_timeseries(util_result, "Mean CPU utilization", "%", "fig1_util")
means_u, stds_u = plot_bar(util_result, "Utilization", "%", "fig2_util")
plot_boxplot(util_result, "Utilization", "%", "fig3_util")
# Với utilization, cmap "viridis" trực quan hơn để thấy vùng tải cao/thấp
plot_heatmap(util_result, "Utilization", "%", "fig4_util", cmap="viridis")

# Độ lệch chuẩn utilization giữa các host = thước đo mức độ CÂN BẰNG TẢI (load balancing)
# std thấp -> tải được phân bố đều hơn giữa các host -> chiến thuật đặt tải (placement) tốt hơn
print(f"\n{'='*60}\nMỨC ĐỘ CÂN BẰNG TẢI (Load Balancing)\n{'='*60}")
for n in names:
    std_val = util_result["per_host"][n].std()
    print(f"{n}: std(utilization) = {std_val:.6f}  "
          f"(càng thấp = tải càng cân bằng)")
most_balanced = min(names, key=lambda n: util_result["per_host"][n].std())
print(f"=> Chiến thuật cân bằng tải tốt nhất: {most_balanced}")

# =====================================================================
# 6. BẢNG TÓM TẮT TỔNG HỢP (đưa thẳng vào bài báo)
# =====================================================================
summary = pd.DataFrame({
    "Mean Utilization (%)": [util_result["grand"][n] for n in names],
    "Std Utilization (Load Balance)": [util_result["per_host"][n].std() for n in names],
}, index=names)

print(f"\n{'='*60}\nBẢNG TÓM TẮT\n{'='*60}")
print(summary.round(6).to_string(float_format=lambda x: f"{x:.6f}"))
summary.round(6).to_csv(f"{OUTPUT_DIR}/summary_table.csv", float_format="%.6f")
print(f"\nĐã lưu toàn bộ hình vào: {OUTPUT_DIR}/")
print("  - fig1-4: Utilization (timeseries, bar, boxplot, heatmap)")
print(f"  - summary_table.csv")

plt.show()