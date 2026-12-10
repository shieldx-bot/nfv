#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dòng thời gian workload bị TIMEOUT theo timestep — dùng chung cho mọi chiến thuật.

Nguồn dữ liệu: file chi tiết per-workload mà simulation TỰ GHI kèm file workload input
(WorkloadParser.getResultFileName: file `result_<ten_workload>.csv` nằm CẠNH file
workload .csv). Mỗi dòng = 1 workload: cột 3 là SubmitTime; dòng bị fail kết thúc bằng
token "TimeOut" (WorkloadResultWriter.printWorkload, dòng 120-123).

CẢNH BÁO QUAN TRỌNG: cả 4 chiến thuật dùng CHUNG file workload của mỗi thang đo, nên
detail file bị run sau GHI ĐÈ run trước — và các run hiện tại (fourier_ranked_load)
đã mất detail file (chỉ còn tổng cuối trong file `result`). Vì vậy:
  1. Timeline chỉ tạo được cho các run CHẠY SAU NÀY, với quy trình giữ file chi tiết:
     ngay sau mỗi run, copy detail file vào thư mục chiến thuật:
       cp experiments/<scale>/result_<workload>.csv experiments/<scale>/<strategy>/
     (hoặc cho mỗi chiến thuật một bản copy riêng của file workload).
  2. Script tìm detail file theo thứ tự: <exp_dir>/result_*.csv (bản per-strategy,
     đúng chuẩn) -> experiments/<scale>/result_*.csv (bản chung — CHỈ đúng cho run
     cuối cùng, script sẽ in cảnh báo).

Cách chạy:
  .venv/bin/python calculate_workload_timeout_timeline.py experiments/1vnf/issa [--bin 10]
  .venv/bin/python calculate_workload_timeout_timeline.py --all [--bin 10]
Kết quả:
  <exp_dir>/workload_timeouts.csv                (dòng thời gian của 1 run)
  experiments/workload_timeout_timeline.csv      (--all: gộp dài format so sánh chéo)
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

SCALES = ['1vnf', '5vnf', '10vnf', '25vnf']
STRATEGIES = ['passive', 'issa', 'reactive', 'topsis']


def workload_timeout_timeline(detail_csv, bin_s=10.0):
    """Hàm dùng chung: parse 1 file chi tiết per-workload -> dòng thời gian timeout.

    Tham số: detail_csv = đường dẫn file `result_<workload>.csv`; bin_s = độ rộng
    timestep (giây mô phỏng).
    Trả về DataFrame: t_start, submitted, completed, timed_out (số lượng TRONG bin),
    cum_* (lũy tiến), cum_timeout_ratio.
    Mốc thời gian dùng là SubmitTime (thời điểm workload được nộp vào hệ thống) —
    "timed_out trong bin t" = các workload nộp ở bin t mà sau đó bị timeout.
    """
    submitted, failed = [], []
    with open(detail_csv, errors='ignore') as f:
        for line in f:
            tokens = [t.strip() for t in line.split(',')]
            if not tokens or not tokens[0].isdigit():
                continue          # header / dòng trống / dòng tổng kết (#...)
            try:
                submit = float(tokens[2])
            except (IndexError, ValueError):
                continue
            if tokens[-1] == 'TimeOut':
                failed.append(submit)
            else:
                submitted.append(submit)

    n_total = len(submitted) + len(failed)
    if n_total == 0:
        raise ValueError(f'{detail_csv}: không có dòng workload nào parse được')

    sub = np.asarray(submitted, float)
    fai = np.asarray(failed, float)
    t_end = math.ceil(max(sub.max() if len(sub) else 0,
                          fai.max() if len(fai) else 0) / bin_s) * bin_s
    edges = np.arange(0, t_end + bin_s, bin_s)

    def hist_cum(arr):
        h, _ = np.histogram(arr, bins=edges) if len(arr) else \
               (np.zeros(len(edges) - 1), edges)
        return h, np.cumsum(h)

    hs, cs = hist_cum(sub)
    hf, cf = hist_cum(fai)
    out = pd.DataFrame({
        't_start': edges[:-1],
        't_end': edges[1:],
        'submitted': hs,
        'completed': hs - hf,
        'timed_out': hf,
        'cum_submitted': cs,
        'cum_completed': cs - cf,
        'cum_timed_out': cf,
    })
    out['cum_timeout_ratio'] = out['cum_timed_out'] / out['cum_submitted'].clip(lower=1)
    return out


def find_detail_file(exp_dir):
    """Tìm file chi tiết per-workload cho 1 thư mục experiment (xem docstring đầu file)."""
    # 1) bản per-strategy: copy đặt ngay trong thư mục chiến thuật (chuẩn khuyến nghị)
    own = sorted(glob.glob(os.path.join(exp_dir, 'result_*.csv')))
    if own:
        return own[0], 'own'
    # 2) bản chung cạnh file workload (chỉ đại diện cho run CUỐI CÙNG của thang đo)
    scale = os.path.basename(os.path.normpath(exp_dir).rsplit(os.sep, 2)[-2])
    shared = sorted(glob.glob(os.path.join('experiments', scale, 'result_*.csv')))
    if shared:
        return shared[0], 'shared'
    return None, 'missing'


def measure_experiment(exp_dir, bin_s=10.0, quiet=False):
    """Chạy cho 1 thư mục experiment; ghi <exp_dir>/workload_timeouts.csv."""
    detail, src = find_detail_file(exp_dir)
    if detail is None:
        if not quiet:
            print(f"[bỏ qua] {exp_dir}: không tìm thấy result_*.csv — cần chạy lại sim "
                  f"và giữ lại file chi tiết (xem hướng dẫn ở đầu script)")
        return None
    tl = workload_timeout_timeline(detail, bin_s)
    out_path = os.path.join(exp_dir, 'workload_timeouts.csv')
    tl.to_csv(out_path, index=False)
    if not quiet:
        tag = {'own': '', 'shared': '  [CẢNH BÁO: file chung — chỉ đúng cho run CUỐI của thang đo]'}[src]
        last = tl.iloc[-1]
        print(f"{exp_dir}: {last.cum_timed_out:.0f} timeout / {last.cum_submitted:.0f} "
              f"({last.cum_timeout_ratio:.1%}) — đã ghi {out_path}{tag}")
    return tl


def main():
    ap = argparse.ArgumentParser(description='Dòng thời gian workload timeout theo timestep')
    ap.add_argument('exp_dir', nargs='?', default=None)
    ap.add_argument('--all', action='store_true', help='chạy cả 16 run (4 thang x 4 chiến thuật)')
    ap.add_argument('--bin', type=float, default=10.0, help='độ rộng timestep (giây, mặc định 10)')
    args = ap.parse_args()

    if args.all:
        combined = []
        for s in SCALES:
            for st in STRATEGIES:
                tl = measure_experiment(os.path.join('experiments', s, st), args.bin, quiet=True)
                if tl is not None:
                    tl.insert(0, 'strategy', st)
                    tl.insert(0, 'scale', s)
                    combined.append(tl)
        if not combined:
            print("Không có thư mục nào có file chi tiết. Hãy chạy lại mô phỏng và giữ "
                  "result_<workload>.csv (xem hướng dẫn ở đầu script).")
            return
        all_df = pd.concat(combined, ignore_index=True)
        out_all = os.path.join('experiments', 'workload_timeout_timeline.csv')
        all_df.to_csv(out_all, index=False)
        print(f"Đã ghi bảng gộp: {out_all}")

        # Bảng so sánh nhanh: cum_timed_out tại vài mốc thời gian
        checkpoints = [50, 100, 200, 500, 1000]
        piv = all_df[all_df.t_start.isin(checkpoints)].pivot_table(
            index=['scale', 't_start'], columns='strategy', values='cum_timed_out')
        print("\nCumulative timed-out workloads tại các mốc thời gian:")
        print(piv.to_string())
        return

    if not args.exp_dir:
        ap.error('cần chỉ định thư mục experiment hoặc dùng --all')
    measure_experiment(args.exp_dir, args.bin)


if __name__ == '__main__':
    main()
