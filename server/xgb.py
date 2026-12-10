
"""
Tạo dữ liệu time series cho 1 VM với nhiều kịch bản tải khác nhau.
Ghi (append) từng kịch bản vào CSV ngay khi sinh xong -> không tốn RAM.
Tự động chia thành nhiều file theo cấu hình: vm_mips_00000.csv, vm_mips_00001.csv, ...
Mỗi file gồm 2 cột: time, mips
"""

import numpy as np
import pandas as pd
import os
import glob

# ========================= CẤU HÌNH =========================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

MIPS_MAX = 1
BW_MAX   = 1

NUM_SCENARIOS = 100000
DURATION_PER_SCENARIO = 200      # giây
SAMPLING_RATE = 10               # mẫu/giây

# ---- Cấu hình chia file ----
SCENARIOS_PER_FILE = 10000        # số kịch bản trong mỗi file
OUTPUT_DIR  = 'output'           # thư mục chứa các file
FILE_PREFIX = 'vm_mips'          # tiền tố tên file -> vm_mips_00000.csv

# Cứ sau bao nhiêu kịch bản thì in tiến trình
PRINT_EVERY = 100

# ========================= SINH THAM SỐ MỘT KỊCH BẢN =========================
def generate_one_scenario_params():
    base = np.random.uniform(0.05, 0.95)

    max_amp = min(0.5, 1.0 - base - 0.05)
    if max_amp < 0.05:
        amp = 0.05
    else:
        amp = np.random.uniform(0.05, max_amp)

    n_harmonics = np.random.randint(2, 11)

    f_min = np.random.uniform(0.001, 0.01)
    f_max = np.random.uniform(0.02, 0.08)
    if f_max <= f_min:
        f_max = f_min + 0.01

    return {
        'base': base,
        'amp': amp,
        'n_harmonics': n_harmonics,
        'freq_range': (f_min, f_max)
    }

# ========================= SINH MỘT ĐOẠN FOURIER =========================
def generate_segment(t_segment, config, seed_offset=0):
    np.random.seed(RANDOM_SEED + seed_offset)
    n = len(t_segment)

    base = config['base']
    amp  = config['amp']
    n_harm = config['n_harmonics']
    f_min, f_max = config['freq_range']

    # --- MIPS ---
    freqs = np.random.uniform(f_min, f_max, n_harm)
    amps = np.random.uniform(0.4, 1.0, n_harm) * (amp * MIPS_MAX / n_harm)
    phases = np.random.uniform(0, 2*np.pi, n_harm)

    mips = np.full(n, base * MIPS_MAX)
    for f, a, p in zip(freqs, amps, phases):
        mips += a * np.sin(2*np.pi * f * t_segment + p)

    # --- BW ---
    bw_amps = np.random.uniform(0.3, 0.9, n_harm) * (amp * BW_MAX * 0.8 / n_harm)
    bw_phases = phases + np.random.uniform(-np.pi/3, np.pi/3, n_harm)
    bw = np.full(n, base * BW_MAX)
    for f, a, p in zip(freqs, bw_amps, bw_phases):
        bw += a * np.sin(2*np.pi * f * t_segment + p)

    # Nhiễu Gaussian
    mips += np.random.normal(0, 0.015 * MIPS_MAX, n)
    bw   += np.random.normal(0, 0.015 * BW_MAX, n)

    # Giới hạn
    mips = np.clip(mips, 0, MIPS_MAX * 1.05)
    bw   = np.clip(bw,   0, BW_MAX * 1.05)

    return mips, bw

# ========================= BỘ TÍCH LUỸ THỐNG KÊ =========================
class RunningStats:
    """Tính mean/std/min/max theo kiểu cộng dồn, không cần giữ toàn bộ dữ liệu."""
    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sum_sq = 0.0
        self.min = np.inf
        self.max = -np.inf

    def update(self, arr):
        self.n += arr.size
        self.sum += arr.sum()
        self.sum_sq += np.square(arr).sum()
        self.min = min(self.min, arr.min())
        self.max = max(self.max, arr.max())

    @property
    def mean(self):
        return self.sum / self.n

    @property
    def std(self):
        return np.sqrt(max(self.sum_sq / self.n - self.mean ** 2, 0.0))

# ========================= TIỆN ÍCH TÊN FILE =========================
def file_path_for(file_idx):
    return os.path.join(OUTPUT_DIR, f"{FILE_PREFIX}_{file_idx:05d}.csv")

# ========================= TẠO DỮ LIỆU (APPEND TỪNG KỊCH BẢN) =========================
print("=" * 80)
print(f"TẠO DỮ LIỆU CHO 1 VM VỚI {NUM_SCENARIOS} KỊCH BẢN KHÁC NHAU")
num_files = -(-NUM_SCENARIOS // SCENARIOS_PER_FILE)   # làm tròn lên
print(f"Chia thành {num_files} file, mỗi file {SCENARIOS_PER_FILE} kịch bản")
print("=" * 80)

# Chuẩn bị thư mục và xoá các file cũ cùng tiền tố
os.makedirs(OUTPUT_DIR, exist_ok=True)
for old in glob.glob(os.path.join(OUTPUT_DIR, f"{FILE_PREFIX}_*.csv")):
    os.remove(old)

segment_samples = int(DURATION_PER_SCENARIO * SAMPLING_RATE)
stats_mips = RunningStats()

for i in range(NUM_SCENARIOS):
    config = generate_one_scenario_params()

    start_idx = i * segment_samples
    # Trục thời gian của kịch bản i (liên tục theo toàn bộ chuỗi)
    t_seg = (start_idx + np.arange(segment_samples)) / SAMPLING_RATE

    mips_seg, _ = generate_segment(t_seg, config, seed_offset=i * 100)

    # ---- Chọn file theo chỉ số kịch bản ----
    file_idx = i // SCENARIOS_PER_FILE
    write_header = (i % SCENARIOS_PER_FILE == 0)   # kịch bản đầu tiên của mỗi file

    # ---- Append ngay xuống file ----
    pd.DataFrame({'time': t_seg, 'mips': mips_seg}).to_csv(
        file_path_for(file_idx), mode='a', header=write_header, index=False)

    # ---- Cập nhật thống kê ----
    stats_mips.update(mips_seg)

    if (i + 1) % PRINT_EVERY == 0:
        print(f"Đã sinh và ghi {i+1}/{NUM_SCENARIOS} kịch bản "
              f"(đang ghi file {file_idx + 1}/{num_files})...")

print(f"\n✅ Đã lưu {num_files} file vào thư mục '{OUTPUT_DIR}/' "
      f"({FILE_PREFIX}_00000.csv ... {FILE_PREFIX}_{num_files - 1:05d}.csv)")

# ========================= THỐNG KÊ NHANH =========================
print("\n📊 Thống kê MIPS (toàn bộ dữ liệu):")
print(f"   Trung bình: {stats_mips.mean:.4f}, Độ lệch: {stats_mips.std:.4f}, "
      f"Min: {stats_mips.min:.4f}, Max: {stats_mips.max:.4f}")

print("\n🎯 HOÀN TẤT!")
