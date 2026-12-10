#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tính MTTR cấp dịch vụ (service-level) cho TỪNG VM từ 2 file log của simulation:
  - vm_utilization.csv   : ten_vm,thoi_gian,cpu_utilization   (SDNVm.updateMonitorCPU)
  - vm_bw_utilization.csv: ten_vm,thoi_gian,data_rate_Bps     (SDNVm.updateMonitorBW)

Ngoài ra tính 2 nhóm chỉ số bổ trợ (từ dữ liệu có sẵn, không cần chạy lại mô phỏng):
  A. MTTD — thời gian từ lỗi bắt đầu đến lúc được PHÁT HIỆN:
     - passive: phát hiện qua ngưỡng cpu>0.9, xác nhận sau PASSIVE_CONFIRM_SAMPLES mẫu
       liên tiếp (= REQUIRED_HIGH_SAMPLES = 10 trong input_metrix_prediction_vm.java).
     - proactive: lần flag OVERLOAD đầu tiên trong xgboost_prs.csv (binary_class==1).
     - 3 lỗi inject cố định (SimpleExample.java): config t=20, host t=50, link t=60.
  B. Chuẩn hóa khối lượng dịch vụ — chống "phục hồi bằng cách vứt tải" (load-shedding):
     - completion_ratio = Workloads Num / (Workloads Num + Workloads Timed Out Num),
       đọc từ file text <exp_dir>/result.
     - total_mi_processed = Σ cpu_util × mips×pes × 1s (mips từ <N>vnf.json, dup thừa hưởng gốc).

Định nghĩa sự cố (khớp với các ngưỡng trong code Java):
  1. "quá tải (workload)"  : cpu_utilization > CPU_OVERLOAD_THRESHOLD
     ( = CPU_UTILIZATION_THRESHOLD = 0.9 trong input_metrix_prediction_vm.checkAndScaleVm )
  2. "quá tải băng thông"  : bw_utilization > BW_OVERLOAD_THRESHOLD
     ( = BW_UTILIZATION_THRESHOLD = 0.9; bw_utilization = dataRate / vm_bw / 100.0,
       đúng công thức dòng 166 của input_metrix_prediction_vm.java )
  3. "suy giảm hiệu suất"  : cpu vượt baseline của chính VM đó (median toàn run, đã loại
     các tick quá tải) theo hệ số DEGRADE_RATIO (sàn DEGRADE_FLOOR) trong ít nhất
     DEGRADE_MIN_TICKS tick liên tiếp — dùng để bắt các ca suy giảm không vượt ngưỡng 0.9
     (host/link degradation trong cửa sổ fault-injection).

Lưu ý: chỉ dựa trên 2 file utilization nên KHÔNG phân biệt được suy giảm do host hay do
link (BW của phần lớn VM bản nhân bản = 0); mọi ca loại 3 đều gán nhãn "suy giảm hiệu suất".

Sự cố = chuỗi tick liên tiếp vi phạm ngưỡng (tick cách nhau <= 1.5 bước log).
  fault_start    = tick đầu tiên của chuỗi
  fault_end      = tick đầu tiên trở về ngưỡng an toàn (phục hồi)
  recovery_time  = fault_end - fault_start
Sự cố còn mở đến tick cuối cùng của VM => recovered = False.

LƯU Ý QUAN TRỌNG (đã kiểm chứng trên dữ liệu 1vnf/issa): ngoài quá tải, dữ liệu CPU của
các VM ở ngoài cửa sổ fault-injection vẫn dao động nhiễu 0.05–0.40, KHÔNG có tín hiệu
"suy giảm" tách bạch được một cách khách quan từ 2 file này (BW của phần lớn VM nhân bản
= 0 quanh năm). Vì vậy detector loại 3 MẶC ĐỊNH TẮT; bật bằng cờ --detect-degrade nếu
muốn chấp nhận heuristic (kết quả sẽ phụ thuộc tham số).

Cách chạy:
  .venv/bin/python calculate_mttr_from_utilization.py [thu_muc_experiment] [--topology 1vnf.json]
      [--detect-degrade --degrade-floor 0.25 --degrade-ratio 2.0 --degrade-min-ticks 3]
Mặc định: experiments/1vnf/issa, topology 1vnf.json (để lấy bw capacity từng VM).
Kết quả: <experiment>/mttr_from_utilization.csv (từng sự cố)
         <experiment>/mttr_per_vm_summary.csv   (tổng hợp theo VM)
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

# ---- Ngưỡng lấy trực tiếp từ code Java của project ----
CPU_OVERLOAD_THRESHOLD = 0.90   # input_metrix_prediction_vm.CPU_UTILIZATION_THRESHOLD
BW_OVERLOAD_THRESHOLD = 0.90    # input_metrix_prediction_vm.BW_UTILIZATION_THRESHOLD
BW_FORMULA_DIVISOR = 100.0      # (bwRate / vm.getBw()) / 100.0 — công thức gốc của code

# ---- Tham số MTTD (khớp code Java) ----
PASSIVE_CONFIRM_SAMPLES = 10.0  # input_metrix_prediction_vm.REQUIRED_HIGH_SAMPLES (tick 1s)
# 3 lỗi inject cố định trong SimpleExample.java (giống nhau mọi thang đo/chiến thuật)
INJECT_FAULTS = [
    ('inject-config', 20.0),    # ConfigurationFaultScenario: t=20, severity 0.8
    ('inject-host', 50.0),      # HostGradualFaultScenario: t=50..60
    ('inject-link', 60.0),      # NetworkLinkFaultScenario: t=60..70
]
INJECT_AFFECTED_WINDOW = 30.0   # VM "bị ảnh hưởng" = cpu>0.9 trong [onset, onset+30]
PREDICTION_GRID = 20.0          # chu kỳ dự đoán proactive (input_metrix_prediction_vm: clock()%20==0)

# ---- Tham số detector "suy giảm hiệu suất" (chỉ dùng khi --detect-degrade) ----
DEGRADE_RATIO = 2.0             # cpu > DEGRADE_RATIO * baseline
DEGRADE_FLOOR = 0.25            # ... và cpu > sàn tuyệt đối này (chống VM baseline ~ 0)
DEGRADE_MIN_TICKS = 3           # phải duy trì >= N tick liên tiếp (lọc nhiễu đơn tick)

TICK_GAP_TOLERANCE = 1.5        # tick liền nhau nếu khoảng cách <= 1.5 * bước log


def load_topology_specs(topology_path):
    """mips×pes và bw của từng VM/middlebox trong file topology JSON."""
    with open(topology_path) as f:
        spec = json.load(f)
    mips_map, bw_map = {}, {}
    for n in spec.get('nodes', []):
        name = n.get('name')
        if not name:
            continue
        if 'mips' in n:
            mips_map[name] = float(n['mips']) * float(n.get('pes', 1))
        if 'bw' in n:
            bw_map[name] = float(n['bw'])
    return mips_map, bw_map


def spec_of(vm_name, table):
    """VM nhân bản (-dupNN) thừa hưởng thông số của VM gốc."""
    if vm_name in table:
        return table[vm_name]
    return table.get(vm_name.split('-dup')[0])


def strategy_of(exp_dir):
    return os.path.basename(os.path.normpath(exp_dir))


def load_prediction_flags(exp_dir):
    """Flag OVERLOAD của proactive: dict vm -> mảng thời điểm (đã sort) binary_class==1.
    Trả về None nếu thiếu xgboost_prs.csv (passive hoặc run không log dự đoán)."""
    path = os.path.join(exp_dir, 'xgboost_prs.csv')
    if not os.path.exists(path):
        return None
    prs = pd.read_csv(path)
    cls = pd.to_numeric(prs['binary_class'], errors='coerce')
    flags = prs[cls == 1][['vm_name', 'time']]
    return {vm: np.sort(g['time'].to_numpy(float))
            for vm, g in flags.groupby('vm_name')}


def first_flag(flags_by_vm, vm, t_from, t_to):
    """Thời điểm flag OVERLOAD đầu tiên của vm trong [t_from, t_to] (NaN nếu không có)."""
    if flags_by_vm is None:
        return np.nan
    times = flags_by_vm.get(vm)
    if times is None or len(times) == 0:
        return np.nan
    i = np.searchsorted(times, t_from)
    if i < len(times) and times[i] <= t_to:
        return float(times[i])
    return np.nan


def consecutive_runs(times, values, mask):
    """Sinh các chuỗi tick liên tiếp thoả `mask`.
    Trả về list (start_time, end_time, [tick times], [values], recovered_open)
    với end_time = tick ĐẦU TIÊN quay về an toàn ngay sau chuỗi (NaN nếu hết dữ liệu)."""
    runs = []
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return runs
    step = np.median(np.diff(np.unique(times))) if len(np.unique(times)) > 1 else 1.0
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if times[i] - times[prev] > step * TICK_GAP_TOLERANCE:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    out = []
    last_t = times[-1]
    for a, b in runs:
        end_t = np.nan
        if b + 1 < len(times) and times[b + 1] - times[b] <= step * TICK_GAP_TOLERANCE:
            end_t = times[b + 1]          # tick đầu tiên trở về an toàn
        out.append({
            'start_t': times[a],
            'open_end_t': times[b],       # tick cuối cùng còn vi phạm
            'end_t': end_t,
            'ticks': times[a:b + 1],
            'values': values[a:b + 1],
            'recovered': not np.isnan(end_t) or times[b] < last_t,
        })
    return out


def episodes_from_mask(df_vm, mask, kind, min_ticks=1):
    times = df_vm['time'].to_numpy(float)
    vals = df_vm['value'].to_numpy(float)
    eps = []
    for r in consecutive_runs(times, vals, mask):
        n_ticks = len(r['ticks'])
        if kind == 'degrade' and n_ticks < min_ticks:
            continue
        eps.append({
            'kind': kind,
            'fault_start': r['start_t'],
            'fault_end': r['end_t'] if r['recovered'] else np.nan,
            'last_fault_tick': r['open_end_t'],
            'recovered': bool(r['recovered'] and not np.isnan(r['end_t'])),
            'n_ticks': n_ticks,
            'peak': float(np.max(r['values'])),
        })
    return eps


def merge_overlapping(eps):
    """Gộp các sự cố chồng lấn trên cùng một VM (ví dụ quá tải CPU + BW cùng lúc)."""
    if not eps:
        return []
    eps = sorted(eps, key=lambda e: e['fault_start'])
    sev = {'overload': 2, 'bw_overload': 2, 'degrade': 1}
    merged = [dict(eps[0])]
    for e in eps[1:]:
        cur = merged[-1]
        cur_span_end = cur['fault_end'] if cur['recovered'] else cur['last_fault_tick']
        if e['fault_start'] <= cur_span_end:      # chồng lấn -> gộp
            cur['peak'] = max(cur['peak'], e['peak'])
            cur['n_ticks'] += e['n_ticks']
            if sev[e['kind']] > sev[cur['kind']]:
                cur['kind'] = e['kind']
            if not cur['recovered'] or (not e['recovered']):
                cur['recovered'] = cur['recovered'] and e['recovered']
            if e['recovered'] and (np.isnan(cur['fault_end']) or e['fault_end'] > cur['fault_end']):
                if cur['recovered']:
                    cur['fault_end'] = max(cur['fault_end'], e['fault_end'])
            if not cur['recovered']:
                cur['fault_end'] = np.nan
            cur['last_fault_tick'] = max(cur['last_fault_tick'], e['last_fault_tick'])
        else:
            merged.append(dict(e))
    return merged


def compute_for_experiment(exp_dir, topology_path, detect_degrade=False,
                           degrade_floor=DEGRADE_FLOOR, degrade_ratio=DEGRADE_RATIO,
                           degrade_min_ticks=DEGRADE_MIN_TICKS):
    cpu_path = os.path.join(exp_dir, 'vm_utilization.csv')
    bw_path = os.path.join(exp_dir, 'vm_bw_utilization.csv')
    cpu = pd.read_csv(cpu_path, header=None, names=['vm', 'time', 'value'])
    bw = pd.read_csv(bw_path, header=None, names=['vm', 'time', 'value'])

    _, caps = load_topology_specs(topology_path)
    bw['bwcap'] = bw['vm'].map(lambda v: spec_of(v, caps))
    missing = sorted(bw.loc[bw['bwcap'].isna(), 'vm'].unique())
    if missing:
        print(f"[cảnh báo] không tìm thấy bw trong topology cho: {missing} -> bỏ qua BW của các VM này")
    bw = bw.dropna(subset=['bwcap']).copy()
    # Công thức gốc trong input_metrix_prediction_vm.java (dòng 166)
    bw['value'] = bw['value'] / bw['bwcap'] / BW_FORMULA_DIVISOR

    rows = []
    for vm in sorted(cpu['vm'].unique()):
        dcpu = cpu[cpu['vm'] == vm].sort_values('time').reset_index(drop=True)
        eps = []

        over_mask = dcpu['value'].to_numpy(float) > CPU_OVERLOAD_THRESHOLD
        cpu_eps = episodes_from_mask(dcpu, over_mask, 'overload')

        dbw = bw[bw['vm'] == vm].sort_values('time').reset_index(drop=True)
        bw_eps = []
        if len(dbw):
            bw_over = dbw['value'].to_numpy(float) > BW_OVERLOAD_THRESHOLD
            bw_eps = episodes_from_mask(dbw, bw_over, 'bw_overload')

        # baseline CPU: median toàn run, LOẠI các tick đang quá tải để không bị kéo lên
        vals = dcpu['value'].to_numpy(float)
        calm = vals[~over_mask]
        baseline = float(np.median(calm)) if len(calm) else 0.0
        deg_eps = []
        if detect_degrade:
            degrade_thr = max(degrade_floor, degrade_ratio * baseline)
            degrade_mask = (vals > degrade_thr) & ~over_mask
            deg_eps = episodes_from_mask(dcpu, degrade_mask, 'degrade',
                                         min_ticks=degrade_min_ticks)

        eps = cpu_eps + bw_eps + deg_eps
        eps = merge_overlapping(eps)

        peak_bw_vm = float(dbw['value'].max()) if len(dbw) else 0.0
        for e in eps:
            kind = e['kind']
            if kind == 'overload':
                ftype = 'quá tải (workload)'
            elif kind == 'bw_overload':
                ftype = 'quá tải băng thông'
            else:
                ftype = 'suy giảm hiệu suất'
            rec_time = (e['fault_end'] - e['fault_start']) if e['recovered'] else np.nan
            # duration_s = số tick đang vi phạm ngưỡng, kể cả ca CHƯA phục hồi
            # (đếm từ fault_start đến tick vi phạm cuối cùng) — đầu vào cho chỉ số
            # TỔNG thời gian sự cố, nên không phụ thuộc việc ca có hồi phục hay không
            dur = (e['fault_end'] if e['recovered'] else e['last_fault_tick']) - e['fault_start']
            rows.append({
                'vm': vm,
                'detector': kind,
                'fault_type': ftype,
                'fault_start': e['fault_start'],
                'fault_end': e['fault_end'],
                'recovery_time': rec_time,
                'duration_s': dur,
                'recovered': e['recovered'],
                'n_ticks': e['n_ticks'],
                'peak_cpu': e['peak'] if kind in ('overload', 'degrade') else np.nan,
                'peak_bw_util': e['peak'] if kind == 'bw_overload' else np.nan,
                'baseline_cpu': baseline if kind == 'degrade' else np.nan,
            })

    cols = ['vm', 'detector', 'fault_type', 'fault_start', 'fault_end', 'recovery_time',
            'duration_s', 'recovered', 'n_ticks', 'peak_cpu', 'peak_bw_util', 'baseline_cpu']
    out = pd.DataFrame(rows, columns=cols).sort_values(
        ['vm', 'fault_start']).reset_index(drop=True)
    return out


def compute_mttd(episodes, cpu, exp_dir, mode):
    """MTTD = thời gian lỗi bắt đầu -> được phát hiện.

    (a) Gắn mttd_s cho từng EPISODE quá tải workload:
        - passive: onset = tick đầu vượt ngưỡng (= fault_start), xác nhận sau
          PASSIVE_CONFIRM_SAMPLES mẫu => mttd = 10 s với mọi episode.
        - proactive: flag OVERLOAD đầu tiên trong [fault_start, fault_end]
          (phải nằm TRƯỚC khi episode kết thúc — flag muộn hơn tính là bỏ sót).
    (b) Riêng 3 LỖI INJECT (config/host/link — thường không tạo episode utilization
        vì được xử lý ở mức hành động): VM bị ảnh hưởng = cpu>0.9 trong cửa sổ
        [onset, onset+30]; passive phát hiện tại (tick vượt ngưỡng + 10), proactive
        tại flag đầu tiên tính từ onset (được phép flag trước khi vượt ngưỡng).

    Trả về (episodes thêm cột fault_class + mttd_s, DataFrame sự kiện inject)."""
    mode_passive = (mode == 'passive')
    flags = load_prediction_flags(exp_dir)
    cpu_by_vm = {vm: (g['time'].to_numpy(float), g['value'].to_numpy(float))
                 for vm, g in cpu.groupby('vm')}

    def passive_first_crossing(vm, t0, t1):
        tt, vv = cpu_by_vm.get(vm, (None, None))
        if tt is None:
            return np.nan
        m = (tt >= t0) & (tt <= t1) & (vv > CPU_OVERLOAD_THRESHOLD)
        return float(tt[m].min()) if m.any() else np.nan

    # (a) episodes
    mttd, fclass = [], []
    for e in episodes.itertuples():
        cls = 'workload-overload'
        for name, onset in INJECT_FAULTS:
            if onset <= e.fault_start < onset + INJECT_AFFECTED_WINDOW:
                cls = name
                break
        if mode_passive:
            mttd.append(PASSIVE_CONFIRM_SAMPLES)
        elif flags is None:
            mttd.append(np.nan)
        else:
            t_to = e.fault_end if e.recovered else e.fault_start + 60.0
            # cho phép flag SỚM hơn onset tối đa 1 chu kỳ dự đoán — proactive có thể
            # báo động TRƯỚC khi utilization vượt ngưỡng (lợi thế dự đoán), tính 0 s
            flag = first_flag(flags, e.vm, e.fault_start - PREDICTION_GRID,
                              max(t_to, e.fault_start + 1.0))
            mttd.append(max(0.0, flag - e.fault_start) if not np.isnan(flag) else np.nan)
        fclass.append(cls)
    episodes = episodes.copy()
    episodes['fault_class'] = fclass
    episodes['mttd_s'] = mttd

    # (b) lỗi inject
    rows = []
    for name, onset in INJECT_FAULTS:
        w1 = onset + INJECT_AFFECTED_WINDOW
        for vm, (tt, vv) in cpu_by_vm.items():
            m = (tt >= onset) & (tt <= w1) & (vv > CPU_OVERLOAD_THRESHOLD)
            if not m.any():
                continue
            if mode_passive:
                det = float(tt[m].min()) + PASSIVE_CONFIRM_SAMPLES
            else:
                det = first_flag(flags, vm, onset, w1)
            rows.append({
                'vm': vm, 'fault_class': name, 'onset': onset,
                'detection_time': det,
                'mttd_s': (det - onset) if not np.isnan(det) else np.nan,
                'detected': not np.isnan(det),
            })
    inject = pd.DataFrame(rows, columns=['vm', 'fault_class', 'onset',
                                         'detection_time', 'mttd_s', 'detected'])
    return episodes, inject


def service_context(exp_dir, cpu, mips_map):
    """Khối lượng dịch vụ: tỉ lệ hoàn thành workload (file result) + tổng MI xử lý."""
    completed = timed_out = np.nan
    result_path = os.path.join(exp_dir, 'result')
    if os.path.exists(result_path):
        txt = open(result_path, errors='ignore').read()
        m1 = re.search(r'Workloads Num:\s*(\d+)', txt)
        m2 = re.search(r'Workloads Timed Out Num:\s*(\d+)', txt)
        if m1:
            completed = int(m1.group(1))
        if m2:
            timed_out = int(m2.group(1))
    ratio = np.nan
    if not (np.isnan(completed) or np.isnan(timed_out)) and (completed + timed_out) > 0:
        ratio = completed / float(completed + timed_out)
    mips = cpu['vm'].map(lambda v: spec_of(v, mips_map))
    total_mi = float((cpu['value'] * mips * 1.0).dropna().sum())
    return {
        'completed_workloads': completed,
        'timed_out_workloads': timed_out,
        'completion_ratio': ratio,
        'total_mi_processed': total_mi,
    }


def per_vm_summary(episodes):
    g = episodes.groupby('vm')
    summary = pd.DataFrame({
        'n_faults': g.size(),
        'n_overload': g.apply(lambda d: (d.detector != 'degrade').sum()),
        'n_degrade': g.apply(lambda d: (d.detector == 'degrade').sum()),
        'total_fault_time': g['duration_s'].sum(),
        'mttr_mean': g['recovery_time'].mean(),
        'mttr_median': g['recovery_time'].median(),
        'mttr_max': g['recovery_time'].max(),
        'unrecovered': g['recovered'].apply(lambda r: (~r).sum()),
    }).reset_index()
    return summary


def overall_summary(episodes, inject=None, svc=None):
    """TỔNG thời gian sự cố (chỉ số chính, tính trên TẤT CẢ các ca kể cả chưa phục hồi)
    + MTTR trung bình/trung vị làm chỉ số phụ (chỉ các ca đã phục hồi)
    + MTTD theo lớp sự cố (workload-overload / inject) + khối lượng dịch vụ."""
    inject = inject if inject is not None else pd.DataFrame(
        columns=['vm', 'fault_class', 'onset', 'detection_time', 'mttd_s', 'detected'])
    svc = svc or {}
    rows = []
    groups = [('TẤT CẢ', episodes)] + [(ft, d) for ft, d in episodes.groupby('fault_type')]
    for name, d in groups:
        rec = d[d.recovered]
        rt = rec['recovery_time'].astype(float)
        mttd = d['mttd_s'].dropna().astype(float) if 'mttd_s' in d else pd.Series(dtype=float)
        rows.append({
            'scope': 'episode',
            'fault_class': name,
            'n_events': int(len(d)),
            'total_fault_time_s': float(d['duration_s'].sum()),
            'n_unrecovered': int((~d.recovered).sum()),
            'mttr_mean': rt.mean() if len(rt) else np.nan,
            'mttr_median': rt.median() if len(rt) else np.nan,
            'mttr_max': rt.max() if len(rt) else np.nan,
            'mttd_mean': mttd.mean() if len(mttd) else np.nan,
            'mttd_median': mttd.median() if len(mttd) else np.nan,
            'n_mttd_missing': int(d['mttd_s'].isna().sum()) if 'mttd_s' in d else 0,
        })
    for name, d in inject.groupby('fault_class'):
        mttd = d['mttd_s'].dropna().astype(float)
        rows.append({
            'scope': 'inject',
            'fault_class': name,
            'n_events': int(len(d)),
            'total_fault_time_s': np.nan,
            'n_unrecovered': np.nan,
            'mttr_mean': np.nan,
            'mttr_median': np.nan,
            'mttr_max': np.nan,
            'mttd_mean': mttd.mean() if len(mttd) else np.nan,
            'mttd_median': mttd.median() if len(mttd) else np.nan,
            'n_mttd_missing': int((~d.detected).sum()),
        })
    out = pd.DataFrame(rows)
    for k, v in svc.items():
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('exp_dir', nargs='?', default='/home/shieldx/Documents/project_backup/project/CloudSimSDN/')
    ap.add_argument('--topology', default=None,
                    help='file JSON topology (mặc định: <N>vnf.json suy từ exp_dir)')
    ap.add_argument('--detect-degrade', action='store_true',
                    help='bật detector "suy giảm hiệu suất" (heuristic, mặc định TẮT)')
    ap.add_argument('--degrade-floor', type=float, default=DEGRADE_FLOOR)
    ap.add_argument('--degrade-ratio', type=float, default=DEGRADE_RATIO)
    ap.add_argument('--degrade-min-ticks', type=int, default=DEGRADE_MIN_TICKS)
    args = ap.parse_args()

    topo = args.topology
    if topo is None:
        scale = os.path.basename(os.path.normpath(args.exp_dir).rsplit(os.sep, 2)[-2])
        cand = f'{scale}.json'
        topo = cand if os.path.exists(cand) else 'sdn-example-physical.json'

    episodes = compute_for_experiment(
        args.exp_dir, topo, detect_degrade=args.detect_degrade,
        degrade_floor=args.degrade_floor, degrade_ratio=args.degrade_ratio,
        degrade_min_ticks=args.degrade_min_ticks)

    # MTTD: passive = ngưỡng + 10 mẫu xác nhận; proactive = flag xgboost_prs.csv
    mode = 'passive' if strategy_of(args.exp_dir) == 'passive' else 'proactive'
    if mode == 'proactive' and not os.path.exists(os.path.join(args.exp_dir, 'xgboost_prs.csv')):
        print("[cảnh báo] proactive nhưng thiếu xgboost_prs.csv -> MTTD = NaN (không đoán)")
    cpu = pd.read_csv(os.path.join(args.exp_dir, 'vm_utilization.csv'),
                      header=None, names=['vm', 'time', 'value'])
    episodes, inject = compute_mttd(episodes, cpu, args.exp_dir, mode)

    # Khối lượng dịch vụ (chống "phục hồi bằng cách vứt tải")
    mips_map, _ = load_topology_specs(topo)
    svc = service_context(args.exp_dir, cpu, mips_map)

    out_ep = os.path.join(args.exp_dir, 'mttr_from_utilization.csv')
    episodes.to_csv(out_ep, index=False)
    summary = per_vm_summary(episodes)
    out_sm = os.path.join(args.exp_dir, 'mttr_per_vm_summary.csv')
    summary.to_csv(out_sm, index=False)
    out_inj = os.path.join(args.exp_dir, 'mttd_inject_events.csv')
    inject.to_csv(out_inj, index=False)

    # MTTR trung bình cộng toàn hệ thống + theo loại sự cố
    overall = overall_summary(episodes, inject, svc)
    out_ov = os.path.join(args.exp_dir, 'mttr_overall_summary.csv')
    overall.to_csv(out_ov, index=False)

    print(f"== Sự cố cấp dịch vụ từ utilization — {args.exp_dir} (topology: {topo}) ==")
    print(f"Số VM có sự cố: {episodes.vm.nunique()} / {len(episodes)} sự cố")
    print(episodes.fault_type.value_counts().to_string())

    print("\n== TỔNG THỜI GIAN SỰ CỐ + MTTD (giây) ==")
    print("   [chỉ số chính: total_fault_time_s] | MTTR = chỉ số phụ | MTTD = phát hiện lỗi")
    print(overall.to_string(index=False))

    cr = svc.get('completion_ratio')
    if not np.isnan(cr or np.nan):
        print(f"\n== KHỐI LƯỢNG DỊCH VỤ: hoàn thành {svc['completed_workloads']:.0f} / "
              f"bị bỏ {svc['timed_out_workloads']:.0f} -> completion_ratio = {cr:.1%} | "
              f"tổng MI xử lý = {svc['total_mi_processed']/1e12:.2f}×10^12 ==")
        if cr < 0.5:
            print("   [CẢNH BÁO] completion_ratio < 50%: 'phục hồi' có thể là PHỤC HỒI RỖNG "
                  "(load-shedding) — MTTR thấp không phản ánh chất lượng dịch vụ.")
    if len(inject):
        print("\n== MTTD LỖI INJECT (SimpleExample.java: config t=20, host t=50, link t=60) ==")
        print(inject.to_string(index=False))

    if (~episodes.recovered).any():
        print("\nCÁC SỰ CỐ CHƯA PHỤC HỒI (đã tính duration đến tick vi phạm cuối):")
        print(episodes[~episodes.recovered].to_string(index=False))
    print(f"\nĐã ghi: {out_ep}")
    print(f"Đã ghi: {out_sm}")
    print(f"Đã ghi: {out_inj}")
    print(f"Đã ghi: {out_ov}")
    print("\nTổng hợp theo VM (top 15 theo tổng thời gian sự cố):")
    print(summary.sort_values('total_fault_time', ascending=False).head(15).to_string(index=False))


if __name__ == '__main__':
    main()
