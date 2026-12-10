"""
So sánh các chỉ số mạng giữa các chiến thuật (Passive / Reactive / Reactive + Placement...):
- Link Utilization Downlink (theo switch: core, edge1..edgeN)
- Link Utilization Uplink   (theo host)

Chuẩn trình bày: IEEE / tạp chí khoa học (font Times, DPI cao, vector PDF)

Định dạng CSV đầu vào (KHÔNG có header), cột 1 có thể là "Switch: edgeX" / host_id:
cột 1: entity_id
cột 2: timestep
cột 3: giá trị (utilization)

Yêu cầu thư viện:
pip install pandas numpy matplotlib scipy --break-system-packages

GHI CHÚ SỬA ĐỔI (so với bản gốc):
    - KHÔNG thay đổi bất kỳ phép toán nào trên dữ liệu: vẫn chỉ dùng
      groupby(...).mean() / .sum() / .std() (trung bình cộng/tổng giữa
      các entity/thời điểm) — không nội suy, không làm mịn, không lọc
      bỏ điểm dữ liệu nào.

    - ĐỒNG BỘ PHONG CÁCH TRÌNH BÀY với vm_utilization.py / vm_bw_utilization.py /
      sw_energy.py (bản cập nhật mới nhất), vì giờ đây có 7 chiến thuật (kể cả
      các tên rất dài dạng "Reactive + Placement (XYZ)"), khổ hẹp cũ (3.5in)
      sẽ không đủ chỗ và gây chồng chéo nhãn/legend/title:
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

OUTPUT_DIR = "/home/shieldx/Documents/project/CloudSimSDN/result/comprehensive/link"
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
names = list(STRATEGIES.keys())

# Chỉ giữ lại link down và up (bỏ VM BW)
LINK_DOWN_FILES = {n: f"{p}/link_utilization_down.csv" for n, p in STRATEGIES.items()}
LINK_UP_FILES = {n: f"{p}/link_utilization_up.csv" for n, p in STRATEGIES.items()}

# Đơn vị (link utilization thường là tỉ lệ 0-1, để trống hoặc đổi thành "%" nếu đã nhân 100)
LINK_UNIT = ""

# =====================================================================
# 3. HÀM ĐỌC / TIỆN ÍCH
# =====================================================================

def load_csv(path):
    return pd.read_csv(path, header=None, names=["entity", "t", "value"])

def clean_entity_name(name):
    """'Switch: edge1' -> 'edge1' ; 'host05' -> 'host05' (giữ nguyên nếu không có prefix)."""
    return str(name).replace("Switch: ", "").strip()

def entity_sort_key(name):
    """core trước, rồi edge1..edgeN hoặc host1..hostN theo thứ tự số."""
    s = clean_entity_name(name)
    if s.lower() == "core":
        return (0, "", 0)
    digits = "".join(ch for ch in s if ch.isdigit())
    prefix = "".join(ch for ch in s if not ch.isdigit())
    return (1, prefix, int(digits) if digits else 0)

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
# 4. PHÂN TÍCH THỐNG KÊ (dùng chung cho mọi metric, KHÔNG ĐỔI LOGIC)
# =====================================================================

def analyze_metric(files, metric_name, unit, agg="mean"):
    """
    agg = 'mean' -> utilization (tỉ lệ sử dụng tại từng thời điểm, không cộng dồn)
    agg = 'sum'  -> đại lượng tích lũy (energy, tổng dữ liệu truyền, ...)
    """
    data = {}
    for n, path in files.items():
        df = load_csv(path)
        df["entity"] = df["entity"].map(clean_entity_name)
        data[n] = df

    if agg == "sum":
        timeseries = {n: df.groupby("t")["value"].sum() for n, df in data.items()}
        per_entity = {n: df.groupby("entity")["value"].sum() for n, df in data.items()}
    else:
        timeseries = {n: df.groupby("t")["value"].mean() for n, df in data.items()}
        per_entity = {n: df.groupby("entity")["value"].mean() for n, df in data.items()}

    grand = {n: (s.sum() if agg == "sum" else s.mean()) for n, s in per_entity.items()}

    # In kết quả thống kê
    print(f"\n{'='*60}\n{metric_name.upper()}\n{'='*60}")
    print(f"=== {'Tổng' if agg=='sum' else 'Trung bình'} {metric_name} toàn hệ thống ===")
    for n, v in grand.items():
        print(f"{n}: {v:.6f} {unit}")

    groups = [per_entity[n].values for n in names]
    h_stat, p_value = stats.kruskal(*groups)
    print(f"\nKruskal-Wallis: H={h_stat:.3f}, p={p_value:.4g} "
          f"-> {'có ý nghĩa' if p_value < 0.05 else 'không có ý nghĩa'} (alpha=0.05)")

    pairs = list(combinations(names, 2))
    alpha_c = 0.05 / len(pairs)
    pairwise_results = []
    print(f"Post-hoc Mann-Whitney U (Bonferroni alpha={alpha_c:.4f}):")
    for a, b in pairs:
        u, p = stats.mannwhitneyu(per_entity[a], per_entity[b], alternative="two-sided")
        sig = "có ý nghĩa" if p < alpha_c else "không có ý nghĩa"
        print(f"  {a} vs {b}: U={u:.1f}, p={p:.4g} -> {sig}")
        pairwise_results.append((a, b, u, p, sig))

    stats_results = {
        "kruskal": (h_stat, p_value, p_value < 0.05),
        "pairwise": pairwise_results,
        "bonferroni_alpha": alpha_c
    }

    return {
        "timeseries": timeseries,
        "per_entity": per_entity,
        "grand": grand,
        "stats": stats_results
    }

# =====================================================================
# 5. CÁC HÀM VẼ BIỂU ĐỒ (CHỈ CHỈNH LAYOUT, KHÔNG ĐỤNG SỐ LIỆU)
# =====================================================================

def plot_timeseries(result, metric_name, unit, filename_prefix, entity_label="entity"):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_1COL),
                            constrained_layout=True)
    for i, (n, series) in enumerate(result["timeseries"].items()):
        ax.plot(series.index, series.values,
                color=COLORS[i % len(COLORS)],
                linestyle=LINESTYLES[i % len(LINESTYLES)],
                linewidth=1.1,
                label=n)
    ax.set_xlabel("Time step")
    ylabel = f"{metric_name} ({unit})" if unit else metric_name
    ax.set_ylabel(ylabel)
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

def plot_bar(result, metric_name, unit, filename_prefix, entity_label="entity"):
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
    ylabel = f"Mean {metric_name.lower()} per {entity_label} ({unit})" if unit else f"Mean {metric_name.lower()} per {entity_label}"
    ax.set_ylabel(ylabel)
    ax.set_title(f"Average {metric_name.lower()} per {entity_label}", pad=10)

    # Nới trần trục Y để chỗ cho nhãn giá trị + error bar, tránh đụng title
    max_m = max(means) if max(means) > 0 else 1
    top = max(m + s for m, s in zip(means, stds))
    ax.set_ylim(0, top * 1.22 if top > 0 else max_m * 1.22)

    for i, (v, s) in enumerate(zip(means, stds)):
        ax.annotate(f"{v:.4f}", xy=(i, v + s), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_mean_bar.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_mean_bar.png")
    plt.close(fig)
    return means, stds

def plot_boxplot(result, metric_name, unit, filename_prefix, entity_label="entity"):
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
    ylabel = f"{metric_name} per {entity_label} ({unit})" if unit else f"{metric_name} per {entity_label}"
    ax.set_ylabel(ylabel)
    ax.set_title(f"Distribution of per-{entity_label} {metric_name.lower()}", pad=10)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.png")
    plt.close(fig)

def plot_heatmap(result, metric_name, unit, filename_prefix, entity_label="entity",
                 cmap="viridis", sort_key=None):
    heatmap_df = pd.DataFrame({n: result["per_entity"][n] for n in names})
    if sort_key is not None:
        heatmap_df = heatmap_df.reindex(sorted(heatmap_df.index, key=sort_key))
    else:
        heatmap_df = heatmap_df.reindex(sorted(heatmap_df.index))
    n_rows = len(heatmap_df)
    labels = _short_labels(names)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, max(3.2, n_rows * 0.16)),
                            constrained_layout=True)
    im = ax.imshow(heatmap_df.values, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(heatmap_df.index, fontsize=5.5)
    ax.set_xlabel("Strategy")
    ax.set_ylabel(entity_label.capitalize())
    ax.set_title(f"Per-{entity_label} {metric_name.lower()} heatmap", pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(f"{metric_name} ({unit})" if unit else metric_name, fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.png")
    plt.close(fig)

def print_load_balance(result, metric_name):
    print(f"\n{'='*60}\nMỨC ĐỘ CÂN BẰNG TẢI — {metric_name}\n{'='*60}")
    for n in names:
        std_val = result["per_entity"][n].std()
        print(f"{n}: std = {std_val:.6f}  (càng thấp = tải càng cân bằng)")
    best = min(names, key=lambda n: result["per_entity"][n].std())
    print(f"=> Chiến thuật cân bằng tải tốt nhất ({metric_name}): {best}")

# =====================================================================
# 5b. HÀM LƯU KẾT QUẢ THỐNG KÊ
# =====================================================================

def save_statistics(stat_results, metric_name, filename):
    """Ghi kết quả kiểm định thống kê vào file văn bản."""
    with open(os.path.join(OUTPUT_DIR, filename), "w", encoding="utf-8") as f:
        f.write(f"THỐNG KÊ CHO {metric_name}\n")
        f.write("=" * 60 + "\n")
        h, p, sig = stat_results["kruskal"]
        f.write(f"Kruskal-Wallis: H = {h:.3f}, p = {p:.4g}, "
                f"ý nghĩa = {'CÓ' if sig else 'KHÔNG'} (alpha=0.05)\n\n")
        f.write(f"Bonferroni alpha = {stat_results['bonferroni_alpha']:.4f}\n")
        for a, b, u, p, sig in stat_results["pairwise"]:
            f.write(f"{a} vs {b}: U = {u:.1f}, p = {p:.4g} -> {'có ý nghĩa' if sig else 'không có ý nghĩa'}\n")
    print(f"Đã lưu kết quả thống kê vào {OUTPUT_DIR}/{filename}")

# =====================================================================
# 6. CHẠY PHÂN TÍCH — LINK UTILIZATION DOWNLINK (theo switch: core/edge)
# =====================================================================

link_down_result = analyze_metric(LINK_DOWN_FILES, "Downlink Utilization", LINK_UNIT, agg="mean")
plot_timeseries(link_down_result, "Mean downlink utilization", LINK_UNIT, "fig1_link_down", "switch")
plot_bar(link_down_result, "Downlink Utilization", LINK_UNIT, "fig2_link_down", "switch")
plot_boxplot(link_down_result, "Downlink Utilization", LINK_UNIT, "fig3_link_down", "switch")
plot_heatmap(link_down_result, "Downlink Utilization", LINK_UNIT, "fig4_link_down", "switch",
             cmap="YlOrRd", sort_key=entity_sort_key)
print_load_balance(link_down_result, "Downlink Utilization")
save_statistics(link_down_result["stats"], "Downlink Utilization", "stats_downlink.txt")

# =====================================================================
# 7. CHẠY PHÂN TÍCH — LINK UTILIZATION UPLINK (theo host)
# =====================================================================

link_up_result = analyze_metric(LINK_UP_FILES, "Uplink Utilization", LINK_UNIT, agg="mean")
plot_timeseries(link_up_result, "Mean uplink utilization", LINK_UNIT, "fig5_link_up", "host")
plot_bar(link_up_result, "Uplink Utilization", LINK_UNIT, "fig6_link_up", "host")
plot_boxplot(link_up_result, "Uplink Utilization", LINK_UNIT, "fig7_link_up", "host")
plot_heatmap(link_up_result, "Uplink Utilization", LINK_UNIT, "fig8_link_up", "host",
             cmap="YlOrRd", sort_key=entity_sort_key)
print_load_balance(link_up_result, "Uplink Utilization")
save_statistics(link_up_result["stats"], "Uplink Utilization", "stats_uplink.txt")

# =====================================================================
# 8. BẢNG TÓM TẮT TỔNG HỢP (chỉ còn downlink và uplink)
# =====================================================================

summary = pd.DataFrame({
    "Mean Downlink Utilization": [link_down_result["grand"][n] for n in names],
    "Std Downlink (Load Balance)": [link_down_result["per_entity"][n].std() for n in names],
    "Mean Uplink Utilization": [link_up_result["grand"][n] for n in names],
    "Std Uplink (Load Balance)": [link_up_result["per_entity"][n].std() for n in names],
}, index=names)

print(f"\n{'='*60}\nBẢNG TÓM TẮT TỔNG HỢP\n{'='*60}")
print(summary.round(6))
summary.round(6).to_csv(f"{OUTPUT_DIR}/summary_table_network.csv")

print(f"\nĐã lưu toàn bộ hình vào: {OUTPUT_DIR}/")
print("  - fig1-4:  Downlink Utilization theo switch (timeseries, bar, boxplot, heatmap)")
print("  - fig5-8:  Uplink Utilization theo host (timeseries, bar, boxplot, heatmap)")
print("  - summary_table_network.csv")
print("  - stats_downlink.txt, stats_uplink.txt (kết quả kiểm định thống kê)")

plt.show()