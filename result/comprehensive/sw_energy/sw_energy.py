"""
So sánh Switch Energy Consumption giữa các chiến thuật
(Passive / Reactive / Reactive + Placement...)
Chuẩn trình bày: IEEE / tạp chí khoa học (font Times, DPI cao, vector PDF)

Định dạng file sw_energy.csv (KHÔNG có header):
    cột 1: switch_id     (ví dụ: core, edge1, edge2, ...)
    cột 2: timestep       (mốc thời gian, số nguyên/thực tăng dần)
    cột 3: energy          (năng lượng tiêu thụ tại thời điểm đó)

Yêu cầu thư viện:
    pip install pandas numpy matplotlib scipy --break-system-packages

GHI CHÚ SỬA ĐỔI (so với bản gốc):
    - KHÔNG thay đổi bất kỳ phép toán nào trên dữ liệu: vẫn chỉ dùng
      groupby(...).sum() / .mean() / .std() (tổng/trung bình cộng giữa
      các switch/thời điểm) — không nội suy, không làm mịn, không lọc
      bỏ điểm dữ liệu nào.

    - ĐỒNG BỘ PHONG CÁCH TRÌNH BÀY với vm_utilization.py / vm_bw_utilization.py
      (bản cập nhật mới nhất), vì giờ đây có 7 chiến thuật (kể cả các tên
      rất dài dạng "Reactive + Placement (XYZ)"), khổ hẹp cũ (3.5in) sẽ
      không đủ chỗ và gây chồng chéo nhãn/legend/title:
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
        9) Heatmap: numbers-in-cell vẫn giữ (switch ít, cần rõ số liệu)
           nhưng tăng figsize theo chiều rộng 2 cột và xoay nhãn 30 độ.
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

OUTPUT_DIR = "/home/shieldx/Documents/project/CloudSimSDN/result/comprehensive/sw_energy"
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

SW_ENERGY_FILES = {name: f"{path}/sw_energy.csv" for name, path in STRATEGIES.items()}

names = list(STRATEGIES.keys())


def load_csv(path):
    return pd.read_csv(path, header=None, names=["entity", "t", "value"])


def entity_sort_key(h):
    """
    Sắp xếp ổn định dù entity có số (edge1, edge2) hay không (core).
    Entity không có số xếp trước theo alphabet; entity có số xếp theo giá trị số.
    """
    digits = "".join(ch for ch in str(h) if ch.isdigit())
    if digits:
        return (1, int(digits), str(h))
    return (0, 0, str(h))


# =====================================================================
# 3. PHÂN TÍCH THỐNG KÊ (KHÔNG THAY ĐỔI LOGIC TÍNH TOÁN)
# =====================================================================
def analyze_metric(files, metric_name, unit, agg="sum"):
    """
    agg = 'sum'  -> dùng cho energy (tổng tiêu thụ tích lũy)
    agg = 'mean' -> dùng cho utilization (mức sử dụng trung bình)
    """
    data = {name: load_csv(path) for name, path in files.items()}

    if agg == "sum":
        timeseries = {n: df.groupby("t")["value"].sum() for n, df in data.items()}
        per_entity = {n: df.groupby("entity")["value"].sum() for n, df in data.items()}
    else:
        timeseries = {n: df.groupby("t")["value"].mean() for n, df in data.items()}
        per_entity = {n: df.groupby("entity")["value"].mean() for n, df in data.items()}

    grand = {n: (s.sum() if agg == "sum" else s.mean()) for n, s in per_entity.items()}

    print(f"\n{'='*60}\n{metric_name.upper()}\n{'='*60}")
    print(f"=== {'Tổng' if agg=='sum' else 'Trung bình'} {metric_name} toàn hệ thống ===")
    for n, v in grand.items():
        print(f"{n}: {v:.4f} {unit}")

    best = min(grand, key=grand.get)
    print(f"=> Chiến thuật tiết kiệm năng lượng nhất: {best}")

    # --- Kiểm định thống kê ---
    groups = [per_entity[n].values for n in names]
    h_stat, p_value = stats.kruskal(*groups)
    print(f"\nKruskal-Wallis: H={h_stat:.3f}, p={p_value:.4g} "
          f"-> {'có ý nghĩa' if p_value < 0.05 else 'không có ý nghĩa'} (alpha=0.05)")

    pairs = list(combinations(names, 2))
    alpha_c = 0.05 / len(pairs)
    print(f"Post-hoc Mann-Whitney U (Bonferroni alpha={alpha_c:.4f}):")
    for a, b in pairs:
        u, p = stats.mannwhitneyu(per_entity[a], per_entity[b], alternative="two-sided")
        sig = "có ý nghĩa" if p < alpha_c else "không có ý nghĩa"
        print(f"  {a} vs {b}: U={u:.1f}, p={p:.4g} -> {sig}")

    return {
        "timeseries": timeseries,
        "per_entity": per_entity,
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
    means = [result["per_entity"][n].mean() for n in names]
    stds = [result["per_entity"][n].std() for n in names]
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=3, color=COLORS[:len(names)],
           edgecolor="black", linewidth=0.6)

    labels = _short_labels(names)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(f"Mean {metric_name.lower()} per switch ({unit})")
    ax.set_title(f"Average {metric_name.lower()} per switch", pad=10)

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
    box_data = [result["per_entity"][n].values for n in names]
    labels = _short_labels(names)
    try:
        bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, widths=0.5)
    except TypeError:
        bp = ax.boxplot(box_data, labels=labels, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(f"{metric_name} per switch ({unit})")
    ax.set_title(f"Distribution of per-switch {metric_name.lower()}", pad=10)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.png")
    plt.close(fig)


def plot_heatmap(result, metric_name, unit, filename_prefix, cmap="YlOrRd"):
    heatmap_df = pd.DataFrame({n: result["per_entity"][n] for n in names})
    heatmap_df = heatmap_df.reindex(sorted(heatmap_df.index, key=entity_sort_key))
    n_rows = len(heatmap_df)
    labels = _short_labels(names)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, max(3.2, n_rows * 0.35)),
                            constrained_layout=True)
    im = ax.imshow(heatmap_df.values, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(heatmap_df.index, fontsize=7)
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Switch")
    ax.set_title(f"Per-switch {metric_name.lower()} heatmap", pad=10)

    # Số lượng switch ít (core + edge1-5) -> ghi số liệu trực tiếp lên từng ô cho rõ ràng
    vmax = np.nanmax(heatmap_df.values)
    for i in range(n_rows):
        for j in range(len(names)):
            val = heatmap_df.values[i, j]
            color = "white" if val > vmax * 0.6 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(f"{metric_name} ({unit})", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.png")
    plt.close(fig)


# =====================================================================
# 5. CHẠY PHÂN TÍCH — SWITCH ENERGY
# =====================================================================
sw_energy_result = analyze_metric(SW_ENERGY_FILES, "Switch Energy", "kWh", agg="sum")
plot_timeseries(sw_energy_result, "Total switch energy consumption", "kWh", "fig1_sw_energy")
means, stds = plot_bar(sw_energy_result, "Switch Energy", "kWh", "fig2_sw_energy")
plot_boxplot(sw_energy_result, "Switch Energy", "kWh", "fig3_sw_energy")
plot_heatmap(sw_energy_result, "Switch Energy", "kWh", "fig4_sw_energy", cmap="YlOrRd")

# =====================================================================
# 6. BẢNG TÓM TẮT (đưa thẳng vào bài báo dạng LaTeX/Markdown)
# =====================================================================
summary = pd.DataFrame({
    "Total Switch Energy (kWh)": [sw_energy_result["grand"][n] for n in names],
    "Mean per Switch (kWh)": means,
    "Std per Switch": stds,
    "Reduction vs Worst (%)": [
        (max(sw_energy_result["grand"].values()) - sw_energy_result["grand"][n])
        / max(sw_energy_result["grand"].values()) * 100
        for n in names
    ],
}, index=names)

print(f"\n{'='*60}\nBẢNG TÓM TẮT\n{'='*60}")
print(summary.round(4))
summary.round(4).to_csv(f"{OUTPUT_DIR}/summary_table_sw_energy.csv")

print(f"\nĐã lưu toàn bộ hình vào: {OUTPUT_DIR}/")
print("  - fig1: Switch energy theo thời gian (timeseries)")
print("  - fig2: Switch energy trung bình mỗi switch (bar, mean±std)")
print("  - fig3: Phân phối switch energy (boxplot)")
print("  - fig4: Heatmap switch energy (switch x chiến thuật, có ghi số liệu)")
print("  - summary_table_sw_energy.csv")

plt.show()