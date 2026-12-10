"""
Sinh dữ liệu MIPS bằng CHUỖI FOURIER và TRÍCH XUẤT ĐẶC TRƯNG trong cùng một script.

    x(t) = a0 + sum_{k=1..K} [ a_k*cos(2*pi*k*f0*t) + b_k*sin(2*pi*k*f0*t) ]

Nhãn nhị phân: 0 = bình thường, 1 = lỗi (gộp: quá tải / suy giảm tài nguyên / gián đoạn).
Không lưu tín hiệu thô; chỉ ghi nối tiếp (append) bảng đặc trưng sau mỗi CHUNK_SIZE kịch bản.

Xuất:
  - features_mips.csv (mỗi dòng = 1 cửa sổ: đặc trưng + scenario_id + label + fault_type)
  - (tùy chọn) vm_mips.csv nếu SAVE_RAW = True
  - 5 biểu đồ trong thư mục figures/ (Fig.1 - Fig.5)
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

# ========================= CẤU HÌNH =========================
RANDOM_SEED = 42

MIPS_MAX = 1

NUM_SCENARIOS = 50000
DURATION_PER_SCENARIO = 600   # giây
SAMPLING_RATE = 10            # mẫu/giây

CHUNK_SIZE = 100              # ghi vào file sau mỗi 100 kịch bản

P_FAULT = 0.5

FAULT_TYPE_PROBS = {
    'overload': 0.34,
    'degradation': 0.33,
    'outage': 0.33,
}

# --- Tham số chuỗi Fourier ---
PERIOD_RANGE = (30.0, 300.0)    # chu kỳ cơ bản T (giây) -> f0 = 1/T
K_RANGE = (2, 10)               # số hài K
DECAY_ALPHA_RANGE = (0.8, 2.0)  # biên độ hài ~ 1/k^alpha

# --- Tham số trích xuất đặc trưng ---
WINDOW_SEC = 60                 # độ dài cửa sổ (giây)
STRIDE_SEC = 30                 # bước trượt (giây)
OVERLOAD_TH = 0.6               # ngưỡng quá tải để tính overload_ratio
ZERO_TH = 0.01                  # dưới mức này coi là ~0 (gián đoạn)

WIN = WINDOW_SEC * SAMPLING_RATE
STRIDE = STRIDE_SEC * SAMPLING_RATE

FILE_FEATURES = 'features_mips.csv'
FILE_RAW = 'vm_mips.csv'
SAVE_RAW = False                # True: ghi thêm cả tín hiệu thô (rất nặng)

RESUME = False

# ========================= CHUỖI FOURIER =========================
def fourier_series(t, f0, a, b):
    """sum_{k=1..K} [ a_k*cos(2*pi*k*f0*t) + b_k*sin(2*pi*k*f0*t) ]"""
    k = np.arange(1, len(a) + 1)
    arg = 2 * np.pi * f0 * np.outer(t, k)
    return np.cos(arg) @ a + np.sin(arg) @ b

def random_fourier_coeffs(K, alpha, rng):
    k = np.arange(1, K + 1)
    A = rng.uniform(0.5, 1.0, K) / (k ** alpha)
    phi = rng.uniform(0, 2 * np.pi, K)
    return A * np.cos(phi), A * np.sin(phi)

# ========================= SINH THAM SỐ KỊCH BẢN =========================
def generate_scenario_params(num_scenarios, rng):
    scenarios = []
    ftypes = list(FAULT_TYPE_PROBS.keys())
    fprobs = list(FAULT_TYPE_PROBS.values())

    for _ in range(num_scenarios):
        is_fault = rng.random() < P_FAULT

        if not is_fault:
            fault_type = 'normal'
            base = rng.uniform(0.05, 0.45)
            amp = rng.uniform(0.03, max(0.04, min(0.12, 0.58 - base)))
        else:
            fault_type = str(rng.choice(ftypes, p=fprobs))
            if fault_type == 'overload':
                base = rng.uniform(0.65, 0.90)
                amp = rng.uniform(0.05, min(0.3, 1.0 - base + 0.05))
            else:
                base = rng.uniform(0.30, 0.70)
                amp = rng.uniform(0.05, 0.20)

        sc = {
            'label': int(is_fault),
            'fault_type': fault_type,
            'base': base, 'amp': amp,
            'period': rng.uniform(*PERIOD_RANGE),
            'K': int(rng.integers(K_RANGE[0], K_RANGE[1] + 1)),
            'alpha': rng.uniform(*DECAY_ALPHA_RANGE),
        }

        if fault_type == 'degradation':
            sc['degrade_mode'] = str(rng.choice(['linear', 'exp', 'step']))
            sc['degrade_start'] = rng.uniform(0.0, 0.4)
            sc['degrade_end_factor'] = rng.uniform(0.1, 0.5)
        if fault_type == 'outage':
            sc['n_outages'] = int(rng.integers(1, 4))
            sc['outage_len_frac'] = rng.uniform(0.10, 0.40)
            sc['recover'] = bool(rng.random() < 0.5)

        scenarios.append(sc)
    return scenarios

# ========================= HÀM TẠO LỖI =========================
def degradation_envelope(n, mode, start_frac, end_factor, rng):
    env = np.ones(n)
    start_frac = float(np.clip(start_frac, 0.0, 0.95))
    s = int(start_frac * n)
    m = n - s
    if m <= 1:
        return env
    if mode == 'linear':
        env[s:] = np.linspace(1.0, end_factor, m)
    elif mode == 'exp':
        k = -np.log(end_factor)
        env[s:] = np.exp(-k * np.linspace(0, 1, m))
    else:  # step
        steps = int(rng.integers(2, 5))
        levels = np.linspace(1.0, end_factor, steps + 1)[1:]
        chunks = np.array_split(np.arange(m), steps)
        for lv, idx in zip(levels, chunks):
            env[s + idx] = lv
    return env

def outage_mask(n, n_outages, len_frac, recover, rng):
    mask = np.ones(n)
    seg_len = max(1, int(len_frac * n))
    if not recover:
        start = int(rng.integers(int(0.2 * n), int(0.7 * n)))
        mask[start:] = 0
        return mask
    for _ in range(n_outages):
        start = int(rng.integers(0, max(1, n - seg_len)))
        mask[start:start + seg_len] = 0
    return mask

# ========================= SINH MỘT ĐOẠN TÍN HIỆU =========================
def generate_segment(t_seg, cfg, rng):
    n = len(t_seg)
    base, amp = cfg['base'], cfg['amp']
    ftype = cfg['fault_type']

    f0 = 1.0 / cfg['period']
    a, b = random_fourier_coeffs(cfg['K'], cfg['alpha'], rng)

    # Bỏ hài vượt Nyquist để tránh aliasing
    k_max = int((SAMPLING_RATE / 2.0) // f0)
    if k_max < len(a):
        a, b = a[:max(k_max, 1)], b[:max(k_max, 1)]

    osc = fourier_series(t_seg, f0, a, b)
    half_range = (osc.max() - osc.min()) / 2.0
    if half_range > 1e-12:
        osc = osc / half_range * (amp * MIPS_MAX)

    mips = base * MIPS_MAX + osc
    noise_scale = 0.015

    if ftype == 'degradation':
        env = degradation_envelope(n, cfg['degrade_mode'],
                                   cfg['degrade_start'], cfg['degrade_end_factor'], rng)
        mips *= env
        noise_scale = 0.025

    mips += rng.normal(0, noise_scale * MIPS_MAX, n)

    if ftype == 'outage':
        mask = outage_mask(n, cfg['n_outages'], cfg['outage_len_frac'], cfg['recover'], rng)
        mips = mips * mask + (1 - mask) * np.abs(rng.normal(0, 0.003, n))

    return np.clip(mips, 0, MIPS_MAX * 1.05)

# ========================= TRÍCH ĐẶC TRƯNG (VECTOR HÓA) =========================
def extract_features_windows(seg):
    """
    seg: tín hiệu 1 kịch bản (seg_n,). Trả về dict các mảng đặc trưng, mỗi mảng (n_windows,).
    Dùng sliding_window_view để không phải lặp Python qua từng cửa sổ.
    """
    W = np.lib.stride_tricks.sliding_window_view(seg, WIN)[::STRIDE]   # (nw, WIN), là view
    nw = W.shape[0]

    mean = W.mean(axis=1)
    std = W.std(axis=1)

    # Xu hướng: hệ số góc hồi quy tuyến tính theo thời gian (dạng đóng, vector hóa)
    x = np.arange(WIN) / SAMPLING_RATE
    xc = x - x.mean()
    slope = (W - mean[:, None]) @ xc / (xc @ xc)

    # Đặc trưng phổ
    spec = np.abs(np.fft.rfft(W - mean[:, None], axis=1))              # (nw, WIN//2+1)
    freqs = np.fft.rfftfreq(WIN, d=1.0 / SAMPLING_RATE)
    ssum = spec.sum(axis=1)
    safe = np.where(ssum > 0, ssum, 1.0)
    centroid = (spec * freqs).sum(axis=1) / safe
    bandwidth = np.sqrt((spec * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / safe)
    centroid = np.where(ssum > 0, centroid, 0.0)
    bandwidth = np.where(ssum > 0, bandwidth, 0.0)

    half = WIN // 2
    delta_half = W[:, half:].mean(axis=1) - W[:, :half].mean(axis=1)

    return {
        'mean': mean,
        'std': std,
        'min': W.min(axis=1),
        'max': W.max(axis=1),
        'median': np.median(W, axis=1),
        'skew': stats.skew(W, axis=1),
        'kurtosis': stats.kurtosis(W, axis=1),
        'spectral_centroid': centroid,
        'spectral_bandwidth': bandwidth,
        'overload_ratio': (W > OVERLOAD_TH).mean(axis=1),
        'zero_ratio': (W < ZERO_TH).mean(axis=1),
        'trend_slope': slope,
        'delta_half': delta_half,
    }

def append_csv(df, path, write_header):
    df.to_csv(path, mode='a', header=write_header, index=False)

# ========================= CHUẨN BỊ FILE / RESUME =========================
seg_n = int(DURATION_PER_SCENARIO * SAMPLING_RATE)
if seg_n < WIN:
    raise ValueError("Cửa sổ dài hơn kịch bản: giảm WINDOW_SEC hoặc tăng DURATION_PER_SCENARIO.")
n_win_per_scn = (seg_n - WIN) // STRIDE + 1
start_scenario = 0

if RESUME and os.path.exists(FILE_FEATURES):
    done = pd.read_csv(FILE_FEATURES, usecols=['scenario_id'])
    start_scenario = int(done['scenario_id'].max()) + 1
    expected = start_scenario * n_win_per_scn
    if len(done) != expected:
        print(f"⚠️ {FILE_FEATURES}: {len(done)} dòng, kỳ vọng {expected} -> cắt lại")
        pd.read_csv(FILE_FEATURES).iloc[:expected].to_csv(FILE_FEATURES, index=False)
    del done
    print(f"▶️ Chạy tiếp từ kịch bản {start_scenario}")
else:
    for path in (FILE_FEATURES, FILE_RAW):
        if os.path.exists(path):
            os.remove(path)

# ========================= SINH + TRÍCH ĐẶC TRƯNG THEO KHỐI =========================
print("=" * 70)
print(f"SINH (FOURIER) + TRÍCH ĐẶC TRƯNG: {NUM_SCENARIOS} kịch bản, "
      f"mỗi kịch bản {n_win_per_scn} cửa sổ, ghi mỗi {CHUNK_SIZE} kịch bản")
print("=" * 70)

rng_params = np.random.default_rng(RANDOM_SEED)
scenarios = generate_scenario_params(NUM_SCENARIOS, rng_params)
t_local = np.arange(seg_n) / SAMPLING_RATE      # thời gian cục bộ: Fourier tuần hoàn từ t=0

for chunk_start in range(start_scenario, NUM_SCENARIOS, CHUNK_SIZE):
    chunk_end = min(chunk_start + CHUNK_SIZE, NUM_SCENARIOS)
    rng_chunk = np.random.default_rng([RANDOM_SEED, chunk_start])

    feat_parts = []
    raw_parts = []

    for i in range(chunk_start, chunk_end):
        cfg = scenarios[i]
        seg = generate_segment(t_local, cfg, rng_chunk)

        feats = extract_features_windows(seg)
        nw = len(feats['mean'])
        fdf = pd.DataFrame(feats)
        fdf.insert(0, 'window_start', (np.arange(nw) * STRIDE) / SAMPLING_RATE)
        fdf.insert(0, 'scenario_id', i)
        fdf['label'] = cfg['label']
        fdf['fault_type'] = cfg['fault_type']
        feat_parts.append(fdf)

        if SAVE_RAW:
            raw_parts.append(pd.DataFrame({
                'time': i * DURATION_PER_SCENARIO + t_local, 'mips': seg}))

    first = (chunk_start == 0)
    append_csv(pd.concat(feat_parts, ignore_index=True), FILE_FEATURES, first)
    if SAVE_RAW:
        append_csv(pd.concat(raw_parts, ignore_index=True), FILE_RAW, first)

    print(f"💾 Đã ghi kịch bản {chunk_start}–{chunk_end - 1} ({chunk_end}/{NUM_SCENARIOS})")
    del feat_parts, raw_parts

# ========================= THỐNG KÊ =========================
print(f"\n✅ Đã lưu {FILE_FEATURES}")
df_feat = pd.read_csv(FILE_FEATURES)
print(f"   Tổng số cửa sổ: {len(df_feat)}, số cột: {df_feat.shape[1]}")
print("\n📊 Phân bố nhãn nhị phân (theo cửa sổ):")
print(df_feat['label'].value_counts().sort_index())
print("\n📊 Chi tiết loại lỗi (chỉ để tham khảo):")
print(df_feat['fault_type'].value_counts())


# =====================================================================
# ========================= TRỰC QUAN HÓA (BỔ SUNG) ====================
# =====================================================================
# Phần dưới đây CHỈ bổ sung 5 biểu đồ phục vụ báo cáo, KHÔNG thay đổi
# bất kỳ tham số nào trong khối "CẤU HÌNH" ở trên và không ảnh hưởng
# tới quá trình sinh dữ liệu / ghi CSV đã thực hiện phía trên.
# =====================================================================
import matplotlib
matplotlib.use('Agg')  # vẽ và lưu file, không cần màn hình hiển thị
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

FIG_DIR = 'figures'
os.makedirs(FIG_DIR, exist_ok=True)

ORDER = ['normal', 'overload', 'degradation', 'outage']
TITLES = {'normal': 'Normal', 'overload': 'Overload',
          'degradation': 'Degradation', 'outage': 'Outage'}
COLORS = {'normal': 'tab:green', 'overload': 'tab:red',
          'degradation': 'tab:orange', 'outage': 'tab:purple'}

FEATURE_COLS = ['mean', 'std', 'min', 'max', 'median', 'skew', 'kurtosis',
                 'spectral_centroid', 'spectral_bandwidth', 'overload_ratio',
                 'zero_ratio', 'trend_slope', 'delta_half']

# Giới hạn số điểm dùng cho boxplot/PCA để việc vẽ khả thi với tập dữ liệu
# rất lớn (NUM_SCENARIOS=50000 -> hàng trăm nghìn cửa sổ). Việc lấy mẫu này
# chỉ phục vụ khâu VẼ BIỂU ĐỒ, không ảnh hưởng tới file CSV đã lưu.
PLOT_SAMPLE_SIZE = 20000
plot_rng = np.random.default_rng(RANDOM_SEED + 1)
if len(df_feat) > PLOT_SAMPLE_SIZE:
    sample_idx = plot_rng.choice(len(df_feat), size=PLOT_SAMPLE_SIZE, replace=False)
    df_plot = df_feat.iloc[sample_idx].reset_index(drop=True)
else:
    df_plot = df_feat

print("\n" + "=" * 70)
print("PLOTTING FIGURES (Fig.1 - Fig.5) ->", FIG_DIR)
print("=" * 70)

# ---- Chuẩn bị 1 tín hiệu đại diện cho mỗi trạng thái (dùng cho Fig.1 & Fig.3) ----
def pick_representative_index(scenarios, fault_type, rng):
    idxs = [i for i, sc in enumerate(scenarios) if sc['fault_type'] == fault_type]
    return int(rng.choice(idxs))

rep_rng = np.random.default_rng(RANDOM_SEED + 999)
rep_signals = {}
for ft in ORDER:
    idx = pick_representative_index(scenarios, ft, rep_rng)
    rep_signals[ft] = generate_segment(t_local, scenarios[idx], rep_rng)

# ---- Fig. 1. Representative MIPS Time-Series Profiles (2x2 layout) ----
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for ax, ft in zip(axes.flat, ORDER):
    ax.plot(t_local, rep_signals[ft], linewidth=0.7, color=COLORS[ft])
    ax.set_title(TITLES[ft])
    ax.set_ylabel('MIPS (normalized)')
    ax.grid(alpha=0.3)
for ax in axes[-1, :]:
    ax.set_xlabel('Time (s)')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig1_timeseries_profiles.png'), dpi=150)
plt.close(fig)
print("  [OK] Fig.1 saved")

# ---- Fig. 2. Feature Distribution Across Operating Conditions (2-column layout) ----
feat_cols_fig2 = ['mean', 'std', 'trend_slope', 'spectral_centroid', 'zero_ratio']
n_cols_fig2 = 2
n_rows_fig2 = int(np.ceil(len(feat_cols_fig2) / n_cols_fig2))
fig, axes = plt.subplots(n_rows_fig2, n_cols_fig2, figsize=(10, 4.2 * n_rows_fig2))
axes_list = list(axes.flat)
for ax, col in zip(axes_list, feat_cols_fig2):
    sns.boxplot(data=df_plot, x='fault_type', y=col, hue='fault_type', order=ORDER,
                palette=COLORS, legend=False, ax=ax, showfliers=False)
    ax.set_title(col)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=30)
# Ẩn các ô thừa (nếu số đặc trưng không chia hết cho số cột)
for ax in axes_list[len(feat_cols_fig2):]:
    ax.axis('off')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig2_feature_distribution.png'), dpi=150)
plt.close(fig)
print("  [OK] Fig.2 saved")

# ---- Fig. 3. Frequency-Domain Characteristics (PSD) ----
# Vùng tần số có ý nghĩa bị giới hạn bởi PERIOD_RANGE và K_RANGE (f0 = 1/period,
# hài cao nhất ~ K_max/period_min), nên chỉ hiển thị dải tần thấp này để thấy rõ
# cấu trúc hài do chuỗi Fourier sinh ra; phần tần số cao hầu như chỉ là nhiễu nền.
f_zoom_max = min(SAMPLING_RATE / 2.0, K_RANGE[1] / PERIOD_RANGE[0] * 1.5)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ft in ORDER:
    seg = rep_signals[ft]
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / SAMPLING_RATE)
    psd = (np.abs(np.fft.rfft(seg - seg.mean())) ** 2) / len(seg)
    axes[0].semilogy(freqs, psd, label=TITLES[ft], color=COLORS[ft], linewidth=1.1)
    axes[1].semilogy(freqs, psd, label=TITLES[ft], color=COLORS[ft], linewidth=1.3)

axes[0].set_xlim(0, SAMPLING_RATE / 2)
axes[0].set_title('Full range (0 - Nyquist)')
axes[1].set_xlim(0, f_zoom_max)
axes[1].set_title(f'Characteristic frequency range (0 - {f_zoom_max:.2f} Hz)')
for ax in axes:
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Power Spectral Density (log scale)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig3_psd.png'), dpi=150)
plt.close(fig)
print("  [OK] Fig.3 saved")

# ---- Fig. 4. Feature Correlation Matrix ----
corr = df_feat[FEATURE_COLS].corr(method='pearson')
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            vmin=-1, vmax=1, square=True, ax=ax,
            cbar_kws={'label': 'Pearson correlation coefficient'})
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig4_correlation_matrix.png'), dpi=150)
plt.close(fig)
print("  [OK] Fig.4 saved")

# ---- Fig. 5. PCA-Based Feature Space Visualization ----
X = df_plot[FEATURE_COLS].values
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2, random_state=RANDOM_SEED)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(8, 7))
for ft in ORDER:
    mask = (df_plot['fault_type'].values == ft)
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=5, alpha=0.35,
               label=TITLES[ft], color=COLORS[ft], edgecolors='none')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)')
legend = ax.legend(markerscale=3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig5_pca_feature_space.png'), dpi=150)
plt.close(fig)
print("  [OK] Fig.5 saved")

print(f"\nDone: 5 figures saved to '{FIG_DIR}/'")
