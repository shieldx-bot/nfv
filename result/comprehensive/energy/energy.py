"""
So sánh mức tiêu thụ năng lượng giữa các chiến thuật (strategies)
(Passive / Reactive / Reactive + Placement...)
Chuẩn trình bày: IEEE / tạp chí khoa học (font Times, DPI cao, vector PDF)

Giả định định dạng file CSV đầu vào (KHÔNG có header):
    cột 1: host_id      (ví dụ: host1, host2, ...)
    cột 2: timestep      (mốc thời gian, số nguyên/thực tăng dần)
    cột 3: energy        (giá trị năng lượng tiêu thụ tại thời điểm đó)

Nếu file của bạn có header hoặc cột khác, chỉnh lại phần ĐỌC DỮ LIỆU bên dưới.

Yêu cầu thư viện:
    pip install pandas numpy matplotlib scipy --break-system-packages

GHI CHÚ SỬA ĐỔI (so với bản gốc):
    - KHÔNG thay đổi bất kỳ phép toán nào trên dữ liệu: vẫn chỉ dùng
      groupby(...).sum() / .mean() / .std() (tổng/trung bình cộng giữa
      các host/thời điểm) — không nội suy, không làm mịn, không lọc
      bỏ điểm dữ liệu nào.

    - ĐỒNG BỘ PHONG CÁCH TRÌNH BÀY với vm_utilization.py / vm_bw_utilization.py /
      sw_energy.py / link_utilization.py / host_utilization.py (bản cập nhật
      mới nhất), vì giờ đây có 7 chiến thuật (kể cả các tên rất dài dạng
      "Reactive + Placement (XYZ)"), khổ hẹp cũ (3.5in) sẽ không đủ chỗ và
      gây chồng chéo nhãn/legend/title:
        1) Dùng constrained_layout thay cho tight_layout (xử lý tốt hơn
           khi có colorbar, legend ngoài khung, title dài).
        2) Dùng khổ 2 cột IEEE (7.16in) cho MỌI biểu đồ thay vì khổ 1
           cột (3.5in) cũ.
        3) Mở rộng bảng màu/linestyle lên đủ 7 phần tử.
        4) Thêm hàm _short_labels() để rút gọn "Reactive + Placement"
           -> "R+P" trên trục X (bar/box/heatmap), tránh nhãn quá dài.
        5) Xoay nhãn trục X 30 độ, căn phải, để không chồng lên nhau
           (thay vì không xoay/20 độ cũ).
        6) Đưa legend timeseries ra ngoài khung (xuống dưới trục) với
           ncol=3 để chứa gọn 7 chiến thuật, thay vì loc="best" (dễ che
           dữ liệu/title khi có nhiều series).
        7) Tăng pad cho title, chừa margin trên đủ chỗ.
        8) Bar chart: dịch nhãn giá trị lên bằng annotate (thay vì
           ax.text thủ công) và nới ylim để nhãn không đụng title.
        9) Heatmap: tăng figsize theo chiều rộng 2 cột và xoay nhãn 30 độ.
        10) Chuyển các biểu đồ sang dạng hàm dùng chung (plot_timeseries,
            plot_bar, plot_boxplot, plot_heatmap) để dễ bảo trì, thay vì
            viết lặp lại code cho từng hình như bản gốc; tất cả file .pdf/
            .png được lưu vào OUTPUT_DIR thay vì thư mục hiện hành.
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

OUTPUT_DIR = "/home/shieldx/Documents/project/CloudSimSDN/result/comprehensive/energy"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================================
# 2. ĐỌC DỮ LIỆU CÁC CHIẾN THUẬT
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

FILES = {name: f"{path}/host_energy.csv" for name, path in STRATEGIES.items()}

names = list(STRATEGIES.keys())


def load_energy_csv(path):
    return pd.read_csv(path, header=None, names=["host", "t", "energy"])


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


data = {name: load_energy_csv(path) for name, path in FILES.items()}

# =====================================================================
# 3. TỔNG HỢP SỐ LIỆU (KHÔNG THAY ĐỔI LOGIC TÍNH TOÁN)
# =====================================================================
# 3a. Tổng năng lượng tiêu thụ toàn hệ thống theo thời gian (sum theo host)
timeseries = {
    name: df.groupby("t")["energy"].sum()
    for name, df in data.items()
}

# 3b. Tổng năng lượng tiêu thụ TÍCH LŨY của mỗi host trong suốt thời gian chạy
per_host_total = {
    name: df.groupby("host")["energy"].sum()
    for name, df in data.items()
}

# 3c. Tổng năng lượng toàn hệ thống (một con số duy nhất) — thước đo hiệu năng chính
grand_total = {name: s.sum() for name, s in per_host_total.items()}

print("=== Tổng năng lượng tiêu thụ toàn hệ thống ===")
for name, val in grand_total.items():
    print(f"{name}: {val:.4f}")

best = min(grand_total, key=grand_total.get)
print(f"\n=> Chiến thuật tiết kiệm năng lượng nhất: {best}")

# =====================================================================
# 4. KIỂM ĐỊNH THỐNG KÊ (chứng minh khác biệt có ý nghĩa, không phải ngẫu nhiên)
# =====================================================================
groups = [per_host_total[name].values for name in FILES]

# Kruskal-Wallis: không giả định phân phối chuẩn, phù hợp dữ liệu năng lượng thực tế
h_stat, p_value = stats.kruskal(*groups)
print(f"\nKruskal-Wallis test: H = {h_stat:.3f}, p-value = {p_value:.4g}")
if p_value < 0.05:
    print("=> Khác biệt giữa các chiến thuật có ý nghĩa thống kê (p < 0.05)")
else:
    print("=> Chưa đủ bằng chứng khác biệt có ý nghĩa thống kê (p >= 0.05)")

# Kiểm định cặp (post-hoc) bằng Mann-Whitney U + hiệu chỉnh Bonferroni
pairs = list(combinations(names, 2))
alpha_corrected = 0.05 / len(pairs)
print(f"\nPost-hoc Mann-Whitney U (Bonferroni alpha = {alpha_corrected:.4f}):")
for a, b in pairs:
    u_stat, p = stats.mannwhitneyu(per_host_total[a], per_host_total[b], alternative="two-sided")
    sig = "có ý nghĩa" if p < alpha_corrected else "không có ý nghĩa"
    print(f"  {a} vs {b}: U={u_stat:.1f}, p={p:.4g} -> {sig}")

# =====================================================================
# 5. CÁC HÀM VẼ BIỂU ĐỒ (CHỈ CHỈNH LAYOUT, KHÔNG ĐỤNG SỐ LIỆU)
# =====================================================================
def plot_timeseries(timeseries, filename_prefix):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_1COL),
                            constrained_layout=True)
    for i, (name, series) in enumerate(timeseries.items()):
        ax.plot(
            series.index, series.values,
            color=COLORS[i % len(COLORS)],
            linestyle=LINESTYLES[i % len(LINESTYLES)],
            linewidth=1.1,
            label=name,
        )
    ax.set_xlabel("Time step")
    ax.set_ylabel("Total energy consumption (kWh)")
    ax.set_title("Energy consumption over time by strategy", pad=8)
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


def plot_bar(per_host_total, filename_prefix):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_BAR),
                            constrained_layout=True)
    means = [per_host_total[n].mean() for n in names]
    stds = [per_host_total[n].std() for n in names]
    x = np.arange(len(names))
    ax.bar(
        x, means, yerr=stds, capsize=3,
        color=COLORS[: len(names)], edgecolor="black", linewidth=0.6,
    )

    labels = _short_labels(names)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean energy per host (kWh)")
    ax.set_title("Average energy consumption per host", pad=10)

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


def plot_boxplot(per_host_total, filename_prefix):
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_2COL, FIG_HEIGHT_BOX),
                            constrained_layout=True)
    box_data = [per_host_total[n].values for n in names]
    labels = _short_labels(names)
    try:
        bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, widths=0.5)  # matplotlib >= 3.9
    except TypeError:
        bp = ax.boxplot(box_data, labels=labels, patch_artist=True, widths=0.5)       # matplotlib < 3.9
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Energy per host (kWh)")
    ax.set_title("Distribution of per-host energy consumption", pad=10)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_boxplot.png")
    plt.close(fig)


def plot_heatmap(per_host_total, filename_prefix, cmap="YlOrRd"):
    heatmap_df = pd.DataFrame({n: per_host_total[n] for n in names})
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
    ax.set_title("Per-host energy consumption heatmap", pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Energy (kWh)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.pdf")
    fig.savefig(f"{OUTPUT_DIR}/{filename_prefix}_heatmap.png")
    plt.close(fig)


# =====================================================================
# 6. VẼ CÁC BIỂU ĐỒ
# =====================================================================
plot_timeseries(timeseries, "fig1_energy")
means, stds = plot_bar(per_host_total, "fig2_energy")
plot_boxplot(per_host_total, "fig3_energy")
plot_heatmap(per_host_total, "fig4_energy", cmap="YlOrRd")

# =====================================================================
# 7. BẢNG TÓM TẮT (đưa thẳng vào bài báo dạng LaTeX/Markdown)
# =====================================================================
summary = pd.DataFrame({
    "Total Energy (kWh)": [grand_total[n] for n in names],
    "Mean per Host (kWh)": means,
    "Std per Host": stds,
    "Reduction vs Worst (%)": [
        (max(grand_total.values()) - grand_total[n]) / max(grand_total.values()) * 100
        for n in names
    ],
}, index=names)

print("\n=== Bảng tóm tắt ===")
print(summary.round(4))
summary.round(4).to_csv(f"{OUTPUT_DIR}/summary_table.csv")
print(f"\nĐã lưu bảng: {OUTPUT_DIR}/summary_table.csv")
print(f"Đã lưu 4 hình vào {OUTPUT_DIR}/: fig1_energy_timeseries.*, fig2_energy_mean_bar.*, "
      "fig3_energy_boxplot.*, fig4_energy_heatmap.*")

plt.show()