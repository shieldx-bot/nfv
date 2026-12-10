"""
SF_DTM.py — Tính MTTR / MTBF / Availability từ timeline workload timeout.

NGUỒN DỮ LIỆU
  1) workload_timeout_per_timestep.csv trong thư mục experiment
     (ghi bởi input_metrix_prediction_vm mỗi tick giám sát;
      cột: time, cum_timeouts, timeout_in_tick)
  2) file `result` cùng thư mục (tổng completed / timed-out của cả run —
     nguồn CHUẨN cho tổng số; CSV có thể thiếu timeout xảy ra sau tick
     giám sát cuối cùng, lệch ~0.1%)

ĐỊNH NGHĨA (kiểm chứng với cơ chế simulator)
  - Sự cố (incident/episode) = chuỗi tick liên tiếp có timeout_in_tick > 0.
    Cloudlet bị kill đúng tại arrival + T_SLA (xem
    CloudletSchedulerSpaceSharedMonitor.processTimeout), nên các đợt timeout
    là dấu vết của những đợt quá tải gây mất SLA.
  - TẦNG SỰ CỐ (từ CSV, đo trực tiếp — không còn tham số giả định):
      DT_total = tổng chiều dài các episode          (độ phân giải 1 tick)
      MTTR     = DT_total / n_ep      (thời lượng đợt sự cố trung bình)
      MTBF     = (T - DT_total) / n_ep (khoảng cách giữa hai sự cố)
      A_time   = (T - DT_total) / T    (availability theo thời gian)
  - TẦNG REQUEST (từ file `result`, chuẩn hóa theo số request — KHÔNG chia
    downtime user-giây cho giây đồng hồ: N x T_SLA >> T sẽ cho availability
    âm vô nghĩa):
      A_req    = completed / (completed + timed_out)
      DT_user  = timed_out x T_SLA     (user-giây mất mát, báo cáo riêng)
  - MTTR tầng request ≡ T_SLA = 180 s với MỌI chiến thuật (tính chất của cơ
    chế deadline, không phải kết quả đo) — KHÔNG dùng để so sánh chiến thuật.
    Chỉ số dùng để so sánh: MTBF, A_time (tầng sự cố) và A_req (tầng request).

GHI CHÚ
  - T_SLA = Configuration.TIME_OUT
    (src/main/java/org/cloudbus/cloudsim/sdn/Configuration.java:120)
  - Chạy trên TOÀN BỘ run (T_START = T_END = None). Chỉ đặt cửa sổ khi có lý
    do rõ ràng và khai báo trong paper — cửa sổ [600, 1050] loại cả 3 fault
    injection (t=20 config, t=50 host, t=60 link).
"""

import os
import re

import pandas as pd

# =========================
# Cấu hình đầu vào
# =========================

# Thư mục experiment (chứa workload_timeout_per_timestep.csv và file `result`)
EXP_DIR = "/home/shieldx/Documents/project_backup/project/CloudSimSDN"

TIMEOUT_CSV = os.path.join(EXP_DIR, "workload_timeout_per_timestep.csv")
RESULT_FILE = os.path.join(EXP_DIR, "result.txt")

# SLA timeout của mô phỏng (giây) — request thất bại bị kill đúng tại
# arrival + T_SLA, nên downtime mỗi request thất bại đúng bằng T_SLA.
T_SLA = 180.0

# Cửa sổ phân tích (giây mô phỏng); None = toàn bộ run (khuyến nghị).
T_START = None   # ví dụ: 600
T_END = None     # ví dụ: 1050

# Lọc nhiễu: chỉ giữ episode dài tối thiểu N tick vi phạm (1 = giữ tất cả).
MIN_EPISODE_TICKS = 1

# File kết quả; None = tự đặt tên trong thư mục của script này.
OUTPUT_CSV = None

# =========================
# Đọc và tiền xử lý dữ liệu
# =========================

if not os.path.exists(TIMEOUT_CSV):
    raise FileNotFoundError(f"Không tìm thấy file timeout: {TIMEOUT_CSV}")

df = pd.read_csv(TIMEOUT_CSV)

if T_START is not None:
    df = df[df["time"] >= T_START]
if T_END is not None:
    df = df[df["time"] <= T_END]

if df.empty:
    raise ValueError("Không có dữ liệu trong khoảng thời gian đã chọn.")

T = float(df["time"].iloc[-1] - df["time"].iloc[0] + 1)  # độ dài quan sát (tick)

# =========================
# Tầng sự cố: episode = chuỗi tick liên tiếp có timeout_in_tick > 0
# =========================

episodes = []  # (tick_bat_dau, tick_ket_thuc, so_tick_violate)

start = prev = None
n_pos_in_run = 0
value = int(df["timeout_in_tick"].max() / 2)
print(f"Ngưỡng lọc nhiễu = {value}")
for t, v, c in zip(df["time"], df["timeout_in_tick"], df["cum_timeouts"]):
    if v > value:
        if start is None:
            start = t
            n_pos_in_run = 0
        prev = t
        n_pos_in_run += 1
    elif start is not None:
        episodes.append((start, prev, n_pos_in_run))
        start = None
if start is not None:
    episodes.append((start, prev, n_pos_in_run))
    
n_ep =  df["timeout_in_tick"].max()
print(f"Len: {n_ep}")
# Chiều dài episode đếm theo số tick có timeout (mỗi tick giám sát = 1 s) —
# thận trọng hơn hiệu tick cuối - tick đầu, vì giữa 2 tick có thể có tick
# bị thiếu trong log.
dt_total = float(sum(n_pos for _, _, n_pos in episodes))
n_drop_window = float(df["timeout_in_tick"].sum())

if n_ep > 0:
    ep_durations = [n_pos for _, _, n_pos in episodes]
    mttr_inc = dt_total / n_ep                       # thời lượng đợt sự cố TB
    mtbf_inc = (T - dt_total) / n_ep                 # khoảng cách giữa 2 sự cố
    ep_min, ep_max = min(ep_durations), max(ep_durations)
    ep_median = float(pd.Series(ep_durations).median())
else:
    mttr_inc = mtbf_inc = ep_min = ep_max = ep_median = float("nan")
# a_time = (T - dt_total) / T if T > 0 else float("nan")
a_time = mtbf_inc/ (mtbf_inc + mttr_inc)
# =========================
# Tầng request: từ file `result` (nguồn chuẩn cho tổng số)
# =========================

n_completed = n_timed_out = None
a_req = float("nan")
dt_user = float("nan")
cum_last = float(df["cum_timeouts"].iloc[-1])
diff_pct = float("nan")

if os.path.exists(RESULT_FILE):
    with open(RESULT_FILE) as f:
        txt = f.read()
    m1 = re.search(r"Workloads Num:\s*(\d+)", txt)
    m2 = re.search(r"Workloads Timed Out Num:\s*(\d+)", txt)
    if m1 and m2:
        n_completed = int(m1.group(1))
        n_timed_out = int(m2.group(1))
        n_sub = n_completed + n_timed_out
        if n_sub > 0:
            a_req = n_completed / n_sub
        dt_user = n_timed_out * T_SLA  # user-giây mất mát (KHÔNG chia cho T)
        if n_timed_out > 0 and cum_last > 0:
            diff_pct = (cum_last - n_timed_out) / n_timed_out * 100.0
else:
    print(f"[cảnh báo] không tìm thấy {RESULT_FILE} — bỏ qua tầng request.")

# =========================
# In kết quả
# =========================

window_note = "toàn bộ run" if (T_START is None and T_END is None) \
    else f"[{T_START}, {T_END}]"
print("=== Kết quả tính toán chỉ số ===")
print(f"Experiment              : {os.path.normpath(EXP_DIR)}")
print(f"Khoảng thời gian        : {window_note} (T = {T:.0f} tick, T_SLA = {T_SLA:.0f} s)")
print("--- Tầng sự cố (từ timeline timeout) ---")
print(f"Số sự cố (episode)      : {n_ep}")
if n_ep > 0:
    print(f"DT_total (đo được)      : {dt_total:.0f} s "
          f"(chiều dài episode min/med/max: {ep_min:.0f}/{ep_median:.0f}/{ep_max:.0f} s)")
    print(f"MTTR (thời lượng đợt)   : {mttr_inc:.2f} s/episode")
    print(f"MTBF (cách nhau giữa 2) : {mtbf_inc:.2f} s/episode")
print(f"Availability (theo thời gian): {a_time*100:.2f}%")
print(f"Số timeout trong khoảng : {n_drop_window:.0f}")
print("--- Tầng request (từ file result) ---")
if n_timed_out is not None:
    print(f"DT_user (user-giây mất mát = timed_out x T_SLA): {dt_user:.0f} s")
    if not pd.isna(diff_pct):
        print(f"Kiểm tra chéo cum_timeouts vs result: lệch {diff_pct:+.3f}%")
print() 

# =========================
# Lưu kết quả ra file CSV
# =========================

label = os.path.basename(os.path.normpath(EXP_DIR).rstrip(os.sep))
parent = os.path.basename(os.path.dirname(os.path.normpath(EXP_DIR).rstrip(os.sep)))
rows = [
    ("observation_window", window_note),
    ("T_s", T),
    ("T_SLA_s", T_SLA),
    ("n_incidents", n_ep),
    ("dt_total_s", dt_total),
    ("mttr_incident_s", mttr_inc),
    ("mtbf_incident_s", mtbf_inc),
    ("availability_time", a_time),
    ("n_timeout_in_window", n_drop_window),
    ("n_completed_run", n_completed if n_completed is not None else float("nan")),
    ("n_timed_out_run", n_timed_out if n_timed_out is not None else float("nan")),
    ("availability_request", a_req),
    ("dt_user_lost_s", dt_user),
    ("cum_vs_result_diff_pct", diff_pct),
]
df_results = pd.DataFrame(rows, columns=["metric", "value"])

if OUTPUT_CSV is None:
    suffix = "" if (T_START is None and T_END is None) else f"({T_START:g}-{T_END:g})"
    OUTPUT_CSV = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"mttr_summary_{parent}_{label}{suffix}.csv",
    )
df_results.to_csv(OUTPUT_CSV, index=False)
print(f"\nKết quả đã lưu vào file '{OUTPUT_CSV}'")
