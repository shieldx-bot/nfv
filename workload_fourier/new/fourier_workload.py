#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fourier workload generator — mô hình flow end-to-end, không phụ thuộc link.

Mục đích duy nhất của file này: sinh workload CSV từ topology (nodes + policies)
kèm bộ phân tích + biểu đồ kiểm chứng khoa học, phục vụ bài báo Q1.

Đặc trưng:
- BỎ QUA hoàn toàn phần "links" trong topology JSON: workload không còn ràng
  buộc cứng với link vật lý/ảo. Mỗi policy (SFC) sinh một dòng lưu lượng
  end-to-end gồm 2 chặng (VM nguồn -> VM đích); trường "link" trong CSV chỉ
  mang TÊN FLOW để tầng SDN/NFV route qua chuỗi VNF thích hợp ở runtime.
- CPU demand (tại nguồn/đích) và BW demand (trên đường ống end-to-end, dung
  lượng = policies[].bandwidth) đều là chuỗi Fourier:
      f(t) = offset + trend*t + SUM_k A_k * sin(2*pi*f_k*t + phi_k)
- Arrival là quá trình Poisson không thuần nhất (thinning) với intensity
  cũng điều biến theo Fourier.
- Mỗi lần chạy tự động xuất: workload CSV, 10 hình PNG phân tích (tiếng Anh),
  analysis_report.md và analysis_stats.json.

Cách dùng: chỉnh khối CONFIG bên dưới rồi chạy  ->  python fourier_workload.py
"""

import bisect
import csv
import json
import math
import os
import random
import zlib
from dataclasses import dataclass, field

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===========================================================================
# CONFIG — TOÀN BỘ CẤU HÌNH HARD-CODE Ở ĐÂY, KHÔNG CÓ CLI
# ===========================================================================
CONFIG = {
    # ----- Input / Output -----
    "topology_json": "/home/shieldx/Documents/project_backup/project/CloudSimSDN/lavp_topology/virtualv2/virtual-sfc-1vnf.json",          # nguồn duy nhất: nodes + policies
    "out_dir": "workload_out_1v1nf(5000)",              # thư mục xuất mọi kết quả
    "scenario": "q1_balanced",              # tên kịch bản (đặt tên tùy ý)

    # ----- Thời gian & tái lập -----
    "horizon": 5000.0,                       # thời lượng mô phỏng (giây)
    "seed": 42,                             # seed sinh workload (tái lập 100%)
    "t_peak_frac": 0.5,                     # vị trí đỉnh tải (theo tỉ lệ horizon)


    # ----- Cấu hình tải Fourier -----
    "load_intensity": 0.5555,                  # hệ số nhân toàn cục demand
    "max_overload": 1.25,                   # trần demand (x lần năng lực)
    "cpu_offset_frac": 0.55,                # nền tải CPU (x mips VM)
    "cpu_amp_frac": 0.40,                   # biên dao động CPU
    "cpu_harmonics": 3,                     # số bậc điều hòa CPU
    "bw_offset_frac": 0.55,                 # nền tải BW (x bandwidth flow)
    "bw_amp_frac": 0.40,                    # biên dao động BW
    "bw_harmonics": 3,                      # số bậc điều hòa BW
    "arrival_base": 100.0,                   # tốc độ request nền (req/s, tổng)
    "arrival_var": 20.0,                    # biên dao động arrival rate
    "arrival_harmonics": 2,                 # số bậc điều hòa arrival
    "cpu_floor_frac": 0.06,                 # sàn tải CPU (tránh demand = 0)
    "bw_floor_frac": 0.05,                  # sàn tải BW
    "phase_jitter": True,                   # lệch pha ngẫu nhiên (có seed) từng VM/flow

    # ----- Phân tích & biểu đồ -----
    "window": 1.0,                          # cửa sổ thống kê (giây)
    "overload_threshold": 1.0,              # ngưỡng quá tải (x năng lực)
    "dpi": 200,                             # độ phân giải hình PNG
}

# Giá trị mặc định khi node/flow thiếu thuộc tính trong topology JSON
DEFAULT_VM_MIPS = 5_000_000
DEFAULT_NODE_BW = 3_000_000
DEFAULT_FLOW_BW = 3_000_000

# Header CSV giữ nguyên format simulator CloudSim+SDN (không đổi)
CSV_HEADER = (
    "atime,name.1,zeros,w.1.1,link.1.2,name.2,p.1.2,w.2.1,link.2.3,name.3,p.2.3,"
    "w.3,link.3.2,name.2,p.3.2,w.2.2,link.2.1,name.1,p.2.1,w.1.2"
)


# ===========================================================================
# 1. FOURIER PROFILE
# ===========================================================================
class FourierProfile:
    """f(t) = offset + trend*t + SUM_k A_k * sin(2*pi*f_k*t + phi_k)."""

    def __init__(self, offset=0.0, trend=0.0, harmonics=()):
        self.offset = float(offset)
        self.trend = float(trend)
        self.harmonics = [(float(f), float(a), float(p)) for f, a, p in harmonics]

    def eval(self, t):
        y = self.offset + self.trend * t
        for f, a, p in self.harmonics:
            y += a * math.sin(2.0 * math.pi * f * t + p)
        return y

    def eval_many(self, times):
        ts = np.asarray(times, dtype=float)
        y = np.full_like(ts, self.offset) + self.trend * ts
        for f, a, p in self.harmonics:
            y += a * np.sin(2.0 * np.pi * f * ts + p)
        return y

    def max_rate(self, t_start, t_end, n=4000):
        return float(np.max(self.eval_many(np.linspace(t_start, t_end, n))))

    def scaled(self, k):
        """Nhân toàn bộ profile với hệ số k (giữ nguyên tần số/pha)."""
        return FourierProfile(self.offset * k, self.trend * k,
                              [(f, a * k, p) for f, a, p in self.harmonics])

    @staticmethod
    def constant(value):
        return FourierProfile(offset=value)

    @staticmethod
    def aligned(offset, trend, freq_list, amp_list, t_peak):
        """Căn đỉnh về t_peak: phi_k = pi/2 - 2*pi*f_k*t_peak."""
        harmonics = [(f, a, math.pi / 2.0 - 2.0 * math.pi * f * t_peak)
                     for f, a in zip(freq_list, amp_list)]
        return FourierProfile(offset, trend, harmonics)


def _stable_hash(name):
    """Hash ổn định giữa các lần chạy (khác built-in hash() bị salt)."""
    return zlib.crc32(str(name).encode("utf-8")) & 0xFFFFFFFF


def _make_profile(cap, offset_frac, amp_frac, n_harm, horizon, t_peak, tag,
                  jitter, seed, weights=(0.55, 0.28, 0.17)):
    """Tạo Fourier profile cho 1 tài nguyên (VM hoặc flow), có lệch pha riêng."""
    f0 = 1.0 / horizon
    freqs = [f0 * k for k in range(1, n_harm + 1)]
    wts = list(weights[:n_harm]) + [0.0] * max(0, n_harm - len(weights))
    sw = sum(wts) or 1.0
    amps = [amp_frac * cap * w / sw for w in wts]
    phases = [math.pi / 2.0 - 2.0 * math.pi * f * t_peak for f in freqs]
    if jitter:
        rng = random.Random(seed + _stable_hash(tag))
        phases = [p + rng.uniform(0.0, math.pi) for p in phases]
    return FourierProfile(offset_frac * cap, 0.0, list(zip(freqs, amps, phases)))


# ===========================================================================
# 2. NẠP TOPOLOGY (CHỈ nodes + policies, BỎ QUA links)
# ===========================================================================
def load_topology(path):
    """Đọc nodes (mips, bw) và policies (SFC) từ topology JSON.

    Phần "links" của file được bỏ qua một cách chủ ý — workload end-to-end
    không phụ thuộc vào topology link.
    """
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)

    vm_mips, node_bw, vnfs = {}, {}, {}
    for node in doc.get("nodes", []):
        name = node.get("name")
        if not name:
            continue
        vm_mips[name] = float(node.get("mips", DEFAULT_VM_MIPS))
        node_bw[name] = float(node.get("bw", DEFAULT_NODE_BW))
        if node.get("type") == "middlebox":
            vnfs[name] = node.get("vnf_type", "VNF")

    policies = []
    for pol in doc.get("policies", []):
        src, dst, fname = pol.get("source"), pol.get("destination"), pol.get("flowname")
        if not (src and dst and fname):
            continue
        policies.append({
            "name": pol.get("name", fname),
            "flowname": fname,
            "src": src,
            "dst": dst,
            "sfc": list(pol.get("sfc", []) or []),
            "bw": float(pol.get("bandwidth", DEFAULT_FLOW_BW)),
        })
    if not policies:
        raise ValueError(f"Không tìm thấy policy nào trong {path}")
    return vm_mips, node_bw, vnfs, policies


# ===========================================================================
# 3. XÂY DỰNG ĐẶC TẢ TẢI (TrafficSpec)
# ===========================================================================
@dataclass
class TrafficSpec:
    name: str
    horizon: float
    seed: int
    arrival_rate: FourierProfile                  # tổng (mọi flow), req/s
    cpu_demand: dict = field(default_factory=dict)  # {vm: FourierProfile}
    bw_demand: dict = field(default_factory=dict)   # {flowname: FourierProfile}
    flow_weight: dict = field(default_factory=dict) # {flowname: w}, sum = 1
    vm_flow_weight: dict = field(default_factory=dict)  # {(vm, flow): w}
    load_intensity: float = 1.0
    max_overload: float = 1.25
    cpu_floor: float = 0.06
    bw_floor: float = 0.05


def build_spec(cfg, vm_mips, policies):
    """Tạo TrafficSpec từ CONFIG + topology đã nạp."""
    horizon = cfg["horizon"]
    t_peak = cfg["t_peak_frac"] * horizon
    seed = cfg["seed"]
    jitter = cfg["phase_jitter"]

    # Endpoints = các VM xuất hiện ở nguồn/đích của policy nào đó
    endpoints = []
    for pol in policies:
        for vm in (pol["src"], pol["dst"]):
            if vm not in endpoints:
                endpoints.append(vm)

    # Chia tổng arrival rate cho các flow (đều nhau)
    n_flow = len(policies)
    flow_weight = {pol["flowname"]: 1.0 / n_flow for pol in policies}

    # Demand CPU của một VM được chia cho các flow chạm tới VM đó
    touch_count = {}
    for pol in policies:
        for vm in (pol["src"], pol["dst"]):
            touch_count[vm] = touch_count.get(vm, 0) + 1
    vm_flow_weight = {(pol["src"], pol["flowname"]): 1.0 / touch_count[pol["src"]]
                      for pol in policies}
    for pol in policies:
        vm_flow_weight[(pol["dst"], pol["flowname"])] = 1.0 / touch_count[pol["dst"]]

    cpu_demand = {vm: _make_profile(vm_mips.get(vm, DEFAULT_VM_MIPS),
                                     cfg["cpu_offset_frac"], cfg["cpu_amp_frac"],
                                     cfg["cpu_harmonics"], horizon, t_peak, vm,
                                     jitter, seed)
                  for vm in endpoints}
    bw_demand = {pol["flowname"]: _make_profile(pol["bw"],
                                                cfg["bw_offset_frac"], cfg["bw_amp_frac"],
                                                cfg["bw_harmonics"], horizon, t_peak,
                                                pol["flowname"], jitter, seed)
                 for pol in policies}
    arrival_rate = _make_profile(1.0, cfg["arrival_base"], cfg["arrival_var"],
                                 cfg["arrival_harmonics"], horizon, t_peak,
                                 "__arrival__", False, seed)

    return TrafficSpec(
        name=cfg["scenario"], horizon=horizon, seed=seed,
        arrival_rate=arrival_rate, cpu_demand=cpu_demand, bw_demand=bw_demand,
        flow_weight=flow_weight, vm_flow_weight=vm_flow_weight,
        load_intensity=cfg["load_intensity"], max_overload=cfg["max_overload"],
        cpu_floor=cfg["cpu_floor_frac"], bw_floor=cfg["bw_floor_frac"],
    )


# ===========================================================================
# 4. GENERATOR — REQUEST 2 CHẠNG (NGUỒN -> ĐÍCH), LINK = TÊN FLOW
# ===========================================================================
@dataclass
class Step:
    proc_vm: str
    cloudlet_len: int
    link: str = None       # mang TÊN FLOW (VD: http, video, sql...)
    dst_vm: str = None
    pkt_len: int = None


@dataclass
class WorkloadRequest:
    atime: float
    submit_vm: str
    submit_pkt_size: int = 0
    steps: list = field(default_factory=list)

    def total_cpu(self):
        return sum(s.cloudlet_len for s in self.steps)

    def total_bw(self):
        return sum(s.pkt_len or 0 for s in self.steps)


def _poisson_arrivals(rate_profile, t_start, t_end, seed, intensity=1.0):
    """Poisson không thuần nhất bằng thinning (công thức Lewis & Shedler)."""
    rng = random.Random(seed)
    lam_max = max(rate_profile.max_rate(t_start, t_end), 1e-6)
    times = []
    t = t_start
    while t < t_end:
        t += -math.log(1.0 - rng.random()) / lam_max
        if t >= t_end:
            break
        if rng.random() < max(rate_profile.eval(t), 0.0) * intensity / lam_max:
            times.append(t)
    return times


def _clamp(raw, floor, cap, max_overload, intensity):
    return min(max(raw * intensity, floor * cap), max_overload * cap)


def _build_request(t, rate_t, spec, pol, vm_mips):
    """Sinh 1 request end-to-end cho policy `pol` tại thời điểm t."""
    rate = max(rate_t, 1e-9)
    src, dst, fname = pol["src"], pol["dst"], pol["flowname"]

    cap_src = vm_mips.get(src, DEFAULT_VM_MIPS)
    cap_dst = vm_mips.get(dst, DEFAULT_VM_MIPS)
    demand_src = _clamp(spec.cpu_demand[src].eval(t), spec.cpu_floor, cap_src,
                        spec.max_overload, spec.load_intensity)
    demand_dst = _clamp(spec.cpu_demand[dst].eval(t), spec.cpu_floor, cap_dst,
                        spec.max_overload, spec.load_intensity)
    w_src = spec.vm_flow_weight.get((src, fname), 1.0)
    w_dst = spec.vm_flow_weight.get((dst, fname), 1.0)
    cloudlet_src = max(1, int(round(demand_src * w_src / rate)))
    cloudlet_dst = max(1, int(round(demand_dst * w_dst / rate)))

    # Đường ống end-to-end: dung lượng = policies[].bandwidth
    cap_flow = pol["bw"]
    demand_bw = _clamp(spec.bw_demand[fname].eval(t), spec.bw_floor, cap_flow,
                       spec.max_overload, spec.load_intensity)
    pkt = max(1, int(round(demand_bw / rate)))

    steps = [
        Step(proc_vm=src, cloudlet_len=cloudlet_src, link=fname,
             dst_vm=dst, pkt_len=pkt),
        Step(proc_vm=dst, cloudlet_len=cloudlet_dst, link=None,
             dst_vm=None, pkt_len=None),
    ]
    return WorkloadRequest(atime=t, submit_vm=src, submit_pkt_size=0, steps=steps)


def generate_requests(spec, policies, vm_mips):
    """Sinh toàn bộ request cho mọi policy, sắp xếp theo thời gian."""
    requests = []
    for pol in policies:
        fname = pol["flowname"]
        rate_f = spec.arrival_rate.scaled(spec.flow_weight[fname])
        seed_f = (spec.seed + _stable_hash(fname)) % 1_000_003
        for t in _poisson_arrivals(rate_f, 0.0, spec.horizon, seed_f,
                                   spec.load_intensity):
            requests.append(_build_request(t, rate_f.eval(t), spec, pol, vm_mips))
    requests.sort(key=lambda r: r.atime)
    return requests


def write_workload_csv(path, requests):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER.split(","))
        for req in requests:
            parts = [f"{req.atime:.10g}", req.submit_vm, str(req.submit_pkt_size)]
            for step in req.steps:
                parts.append(str(step.cloudlet_len))
                if step.link is not None:
                    parts.extend([step.link, step.dst_vm, str(step.pkt_len)])
            writer.writerow(parts)


# ===========================================================================
# 5. PHÂN TÍCH WORKLOAD
# ===========================================================================
@dataclass
class OverloadEpisode:
    kind: str
    key: str
    start: float
    end: float
    duration: float
    peak: float


@dataclass
class ResourceStats:
    kind: str
    key: str
    capacity: float
    mean: float
    max: float
    overload_frac: float
    episodes: list = field(default_factory=list)


def _bin_sums(times, values, edges):
    """Tổng giá trị rơi vào từng bin [edges[i], edges[i+1])."""
    if len(times) == 0:
        return np.zeros(len(edges) - 1)
    sums, _ = np.histogram(np.asarray(times), bins=edges,
                           weights=np.asarray(values, dtype=float))
    return sums


def _episodes(bin_starts, intensity, threshold, kind, key, window):
    """Rút trích các đợt quá tải liên tục (gộp nếu cách nhau < window)."""
    episodes, start, peak = [], None, 0.0
    for g, val in zip(bin_starts, intensity):
        if val >= threshold:
            if start is None:
                start = g
            peak = max(peak, val)
        elif start is not None and g - start > window:
            episodes.append(OverloadEpisode(kind, key, start, g, g - start, peak))
            start, peak = None, 0.0
    if start is not None:
        end = bin_starts[-1] + window
        episodes.append(OverloadEpisode(kind, key, start, end, end - start, peak))
    return episodes


def analyze_workload(requests, policies, vm_mips, node_bw, window, threshold,
                     horizon):
    """Phân tích workload: cường độ CPU/BW theo thời gian + thống kê quá tải.

    Trả về dict chứa mọi chuỗi/bảng cần thiết cho báo cáo và biểu đồ.
    """
    n_bins = int(math.ceil(horizon / window))
    edges = np.linspace(0.0, n_bins * window, n_bins + 1)
    bin_starts = edges[:-1]

    times = np.asarray([r.atime for r in requests])

    # --- CPU theo VM (endpoints) ---
    cpu_by_vm = {}
    for r in requests:
        for s in r.steps:
            cpu_by_vm.setdefault(s.proc_vm, ([], []))
            cpu_by_vm[s.proc_vm][0].append(r.atime)
            cpu_by_vm[s.proc_vm][1].append(s.cloudlet_len)
    cpu_intensity = {}
    for vm, (ts, vals) in cpu_by_vm.items():
        cap = vm_mips.get(vm, DEFAULT_VM_MIPS) * window
        cpu_intensity[vm] = _bin_sums(ts, vals, edges) / cap

    # --- BW theo flow ---
    bw_by_flow = {}
    for r in requests:
        for s in r.steps:
            if s.link is not None and s.pkt_len is not None:
                bw_by_flow.setdefault(s.link, ([], []))
                bw_by_flow[s.link][0].append(r.atime)
                bw_by_flow[s.link][1].append(s.pkt_len)
    flow_caps = {pol["flowname"]: pol["bw"] for pol in policies}
    bw_intensity = {}
    for fname, (ts, vals) in bw_by_flow.items():
        cap = flow_caps.get(fname, DEFAULT_FLOW_BW) * window
        bw_intensity[fname] = _bin_sums(ts, vals, edges) / cap

    # --- Arrival rate theo flow ---
    arrival_rate = {}
    for pol in policies:
        fname = pol["flowname"]
        ts = [r.atime for r in requests if r.submit_vm == pol["src"]]
        arrival_rate[fname] = _bin_sums(ts, np.ones(len(ts)), edges) / window

    # --- Traversal qua VNF (dẫn xuất từ SFC của policy) ---
    vnf_names = sorted({v for pol in policies for v in pol["sfc"]})
    vnf_util = {}
    for v in vnf_names:
        total = np.zeros(n_bins)
        for pol in policies:
            if v in pol["sfc"]:
                ts, vals = bw_by_flow.get(pol["flowname"], ([], []))
                total += _bin_sums(ts, vals, edges)
        cap = node_bw.get(v, DEFAULT_NODE_BW) * window
        vnf_util[v] = total / cap if cap > 0 else total

    # --- Thống kê ---
    stats = []
    for vm, iv in cpu_intensity.items():
        stats.append(ResourceStats(
            "cpu", vm, vm_mips.get(vm, 0.0),
            float(np.mean(iv)), float(np.max(iv)),
            float(np.mean(iv >= threshold)),
            _episodes(bin_starts, iv, threshold, "cpu", vm, window)))
    for fname, iv in bw_intensity.items():
        stats.append(ResourceStats(
            "bw", fname, flow_caps.get(fname, 0.0),
            float(np.mean(iv)), float(np.max(iv)),
            float(np.mean(iv >= threshold)),
            _episodes(bin_starts, iv, threshold, "bw", fname, window)))

    # --- Inter-arrival (gộp mọi flow) ---
    interarrival = np.diff(np.sort(times)) if len(times) > 1 else np.array([])

    return {
        "edges": edges, "bin_starts": bin_starts, "window": window,
        "threshold": threshold, "n_requests": len(requests),
        "cpu_intensity": cpu_intensity, "bw_intensity": bw_intensity,
        "arrival_rate": arrival_rate, "vnf_util": vnf_util,
        "flow_caps": flow_caps, "stats": stats,
        "interarrival": interarrival,
        "req_cpu": np.asarray([r.total_cpu() for r in requests]) if requests else np.array([]),
        "req_bw": np.asarray([r.total_bw() for r in requests]) if requests else np.array([]),
    }


# ===========================================================================
# 6. BỘ BIỂU ĐỒ KIỂM CHỨNG KHOA HỌC (10 HÌNH, NHÃN TIẾNG ANH)
# ===========================================================================
def _save(fig, path, dpi):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _plot_lines(ax, x, series, ylabel, title, threshold=None, cmap="tab20"):
    colors = plt.get_cmap(cmap)(np.linspace(0, 1, max(len(series), 1)))
    for color, (key, y) in zip(colors, series.items()):
        ax.plot(x, y, label=key, lw=1.2, color=color)
    if threshold is not None:
        ax.axhline(threshold, color="red", ls="--", lw=1.2,
                   label=f"Overload threshold ({threshold:.0%})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def fig_cpu_intensity(res, out, cfg):
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    _plot_lines(ax, res["bin_starts"], res["cpu_intensity"],
                "CPU utilization (x VM capacity)",
                "CPU utilization per endpoint VM over time",
                threshold=cfg["overload_threshold"])
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
              borderaxespad=0.0)
    return _save(fig, out, cfg["dpi"])


def fig_bw_intensity(res, out, cfg):
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    _plot_lines(ax, res["bin_starts"], res["bw_intensity"],
                "Bandwidth utilization (x flow capacity)",
                "End-to-end bandwidth utilization per flow over time",
                threshold=cfg["overload_threshold"])
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
              borderaxespad=0.0)
    return _save(fig, out, cfg["dpi"])


def fig_arrival_rate(res, out, cfg):
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    _plot_lines(ax, res["bin_starts"], res["arrival_rate"],
                "Request arrival rate (req/s)",
                "Windowed request arrival rate per flow")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
              borderaxespad=0.0)
    return _save(fig, out, cfg["dpi"])


def fig_interarrival_hist(res, out, cfg):
    ia = res["interarrival"]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    mean_ia = float(np.mean(ia)) if len(ia) else 1.0
    ax.hist(ia, bins=60, density=True, alpha=0.75,
            edgecolor="white", label="Empirical inter-arrival times")
    xs = np.linspace(0, np.quantile(ia, 0.995) if len(ia) else 1.0, 300)
    ax.plot(xs, (1.0 / mean_ia) * np.exp(-xs / mean_ia), "r-", lw=2,
            label=f"Exponential fit (mean = {mean_ia:.4f} s)")
    ax.set_xlabel("Inter-arrival time (s)")
    ax.set_ylabel("Probability density")
    ax.set_title("Inter-arrival time distribution (all flows pooled)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return _save(fig, out, cfg["dpi"])


def _ecdf(ax, samples, label, color):
    xs = np.sort(samples)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.step(xs, ys, where="post", label=label, color=color, lw=1.6)


def fig_ecdf_cpu(res, out, cfg):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, 10))
    for color, (vm, iv) in zip(colors, res["cpu_intensity"].items()):
        _ecdf(ax, iv, vm, color)
    pooled = np.concatenate(list(res["cpu_intensity"].values()))
    _ecdf(ax, pooled, "All VMs (pooled)", "black")
    ax.axvline(cfg["overload_threshold"], color="red", ls="--", lw=1.2,
               label="Overload threshold")
    ax.set_xlabel("CPU utilization (x VM capacity)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("CDF of CPU utilization per endpoint VM")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    return _save(fig, out, cfg["dpi"])


def fig_ecdf_bw(res, out, cfg):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, 10))
    for color, (fname, iv) in zip(colors, res["bw_intensity"].items()):
        _ecdf(ax, iv, fname, color)
    pooled = np.concatenate(list(res["bw_intensity"].values()))
    _ecdf(ax, pooled, "All flows (pooled)", "black")
    ax.axvline(cfg["overload_threshold"], color="red", ls="--", lw=1.2,
               label="Overload threshold")
    ax.set_xlabel("Bandwidth utilization (x flow capacity)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("CDF of end-to-end bandwidth utilization per flow")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    return _save(fig, out, cfg["dpi"])


def _plot_heatmap(ax, matrix, ylabels, title, threshold):
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0.0,
                   vmax=max(float(np.max(matrix)), threshold * 1.05, 1e-9))
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlabel("Time bin (window)")
    ax.set_ylabel("Resource")
    ax.set_title(title)
    return im


def fig_heatmap_cpu(res, out, cfg):
    vms = list(res["cpu_intensity"].keys())
    matrix = np.vstack([res["cpu_intensity"][vm] for vm in vms])
    fig, ax = plt.subplots(figsize=(12, max(3, 0.4 * len(vms) + 2)),
                           constrained_layout=True)
    im = _plot_heatmap(ax, matrix, vms, "CPU utilization heatmap (VM x time bin)",
                       cfg["overload_threshold"])
    fig.colorbar(im, ax=ax, label="CPU utilization (x capacity)")
    return _save(fig, out, cfg["dpi"])


def fig_heatmap_bw(res, out, cfg):
    flows = list(res["bw_intensity"].keys())
    matrix = np.vstack([res["bw_intensity"][f] for f in flows])
    fig, ax = plt.subplots(figsize=(12, max(3, 0.5 * len(flows) + 2)),
                           constrained_layout=True)
    im = _plot_heatmap(ax, matrix, flows,
                       "Bandwidth utilization heatmap (flow x time bin)",
                       cfg["overload_threshold"])
    fig.colorbar(im, ax=ax, label="BW utilization (x flow capacity)")
    return _save(fig, out, cfg["dpi"])


def fig_heatmap_vnf(res, out, cfg):
    """Tải đi qua từng VNF (dẫn xuất từ SFC khai báo trong policies)."""
    vnfs = list(res["vnf_util"].keys())
    if not vnfs:
        return None
    matrix = np.vstack([res["vnf_util"][v] for v in vnfs])
    fig, ax = plt.subplots(figsize=(12, max(3, 0.4 * len(vnfs) + 2)),
                           constrained_layout=True)
    im = _plot_heatmap(ax, matrix, vnfs,
                       "SFC traversal load per VNF (derived from policies)",
                       cfg["overload_threshold"])
    fig.colorbar(im, ax=ax, label="Traversal load (x node bandwidth)")
    return _save(fig, out, cfg["dpi"])


def fig_mean_peak_summary(res, out, cfg):
    cpu_stats = [(s.key, s.mean, s.max) for s in res["stats"] if s.kind == "cpu"]
    bw_stats = [(s.key, s.mean, s.max) for s in res["stats"] if s.kind == "bw"]
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, 0.35 * len(cpu_stats) + 2)),
                             constrained_layout=True)
    for ax, stats, title, xlabel, thr in (
        (axes[0], cpu_stats, "Mean vs peak CPU utilization per VM",
         "CPU utilization (x capacity)", cfg["overload_threshold"]),
        (axes[1], bw_stats, "Mean vs peak BW utilization per flow",
         "BW utilization (x flow capacity)", cfg["overload_threshold"]),
    ):
        keys = [k for k, _, _ in stats][::-1]
        means = [m for _, m, _ in stats][::-1]
        maxs = [x for _, _, x in stats][::-1]
        y = np.arange(len(keys))
        ax.barh(y - 0.2, means, height=0.38, label="Mean", color="#4C72B0")
        ax.barh(y + 0.2, maxs, height=0.38, label="Peak", color="#DD8452")
        ax.axvline(thr, color="red", ls="--", lw=1.2, label="Overload threshold")
        ax.set_yticks(y)
        ax.set_yticklabels(keys, fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, axis="x", alpha=0.3)
    return _save(fig, out, cfg["dpi"])


# ===========================================================================
# 7. BÁO CÁO PHÂN TÍCH (Markdown + JSON)
# ===========================================================================
def write_analysis_report(res, cfg, policies, vm_mips, paths, out_path):
    thr = cfg["overload_threshold"]
    n_ep = sum(len(s.episodes) for s in res["stats"])
    lines = [
        f"# Workload analysis report — scenario `{cfg['scenario']}`",
        "",
        f"- Topology: `{cfg['topology_json']}` "
        f"({len(policies)} policies, link section ignored by design)",
        f"- Horizon: {cfg['horizon']:.0f} s | window: {cfg['window']:.1f} s | "
        f"seed: {cfg['seed']} (fully reproducible)",
        f"- Total requests: {res['n_requests']}",
        f"- Overload threshold: {thr:.0%} of capacity | overload episodes: {n_ep}",
        "",
        "## CPU utilization per endpoint VM",
        "",
        "| VM | capacity (MIPS) | mean | peak | overload time |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in res["stats"]:
        if s.kind == "cpu":
            lines.append(f"| {s.key} | {s.capacity:,.0f} | {s.mean:.3f} | "
                         f"{s.max:.3f} | {s.overload_frac:.1%} |")
    lines += [
        "",
        "## Bandwidth utilization per end-to-end flow",
        "",
        "| Flow | capacity | mean | peak | overload time |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in res["stats"]:
        if s.kind == "bw":
            lines.append(f"| {s.key} | {s.capacity:,.0f} | {s.mean:.3f} | "
                         f"{s.max:.3f} | {s.overload_frac:.1%} |")
    lines += [
        "",
        "## SFC traversal load per VNF (derived from policies)",
        "",
        "| VNF | mean (x node BW) | peak (x node BW) |",
        "|---|---:|---:|",
    ]
    for v, iv in res["vnf_util"].items():
        lines.append(f"| {v} | {float(np.mean(iv)):.3f} | {float(np.max(iv)):.3f} |")

    if n_ep:
        lines += ["", f"## Overload episodes (top 30 longest of {n_ep})", ""]
        all_eps = [(s, e) for s in res["stats"] for e in s.episodes]
        all_eps.sort(key=lambda se: se[1].duration, reverse=True)
        for s, ep in all_eps[:30]:
            lines.append(f"- **{s.kind}** `{s.key}`: {ep.start:.1f}s -> "
                         f"{ep.end:.1f}s (duration {ep.duration:.1f}s, "
                         f"peak {ep.peak:.3f})")

    lines += ["", "## Generated figures", ""]
    for p in paths:
        if p and p.endswith(".png"):
            lines.append(f"- `{os.path.basename(p)}`")
    lines += [
        "",
        "## Interpretation notes",
        "",
        "- CPU utilization is measured at flow endpoints (source/destination VMs);",
        "  intermediate VNF processing is decided by the SDN/NFV runtime, so the",
        "  workload carries end-to-end traffic only (the `link` field names the flow).",
        "- Bandwidth utilization is measured against each policy's declared",
        "  `bandwidth` capacity (the end-to-end pipe), not against any physical link.",
        "- VNF traversal load is an *offered* load derived by mapping each flow",
        "  onto the VNFs listed in its SFC policy; it bounds what the placer",
        "  must handle at runtime. Traversal above 1x node bandwidth signals",
        "  that the runtime must scale out / replicate those VNF instances.",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


def write_stats_json(res, cfg, out_path):
    payload = {
        "scenario": cfg["scenario"],
        "topology": cfg["topology_json"],
        "horizon": cfg["horizon"],
        "window": cfg["window"],
        "seed": cfg["seed"],
        "overload_threshold": cfg["overload_threshold"],
        "n_requests": res["n_requests"],
        "stats": [{
            "kind": s.kind, "resource": s.key, "capacity": s.capacity,
            "mean": round(s.mean, 4), "max": round(s.max, 4),
            "overload_frac": round(s.overload_frac, 4),
            "episodes": [{"start": round(e.start, 2), "end": round(e.end, 2),
                          "duration": round(e.duration, 2),
                          "peak": round(e.peak, 4)} for e in s.episodes],
        } for s in res["stats"]],
        "vnf_traversal": {v: {"mean": round(float(np.mean(iv)), 4),
                              "max": round(float(np.max(iv)), 4)}
                          for v, iv in res["vnf_util"].items()},
        "interarrival": {
            "n": int(len(res["interarrival"])),
            "mean": float(np.mean(res["interarrival"])) if len(res["interarrival"]) else None,
            "p50": float(np.quantile(res["interarrival"], 0.5)) if len(res["interarrival"]) else None,
            "p99": float(np.quantile(res["interarrival"], 0.99)) if len(res["interarrival"]) else None,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


# ===========================================================================
# 8. MAIN — SINH WORKLOAD + PHÂN TÍCH + BIỂU ĐỒ, MỘT LẦN CHẠY
# ===========================================================================
def main():
    cfg = CONFIG
    base = cfg["out_dir"]
    fig_dir = os.path.join(base, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print(f"[1/5] Loading topology (links ignored): {cfg['topology_json']}")
    vm_mips, node_bw, vnfs, policies = load_topology(cfg["topology_json"])
    print(f"      {len(vm_mips)} nodes, {len(vnfs)} VNFs, {len(policies)} policies")

    print("[2/5] Building Fourier traffic spec ...")
    spec = build_spec(cfg, vm_mips, policies)

    print("[3/5] Generating workload requests ...")
    requests = generate_requests(spec, policies, vm_mips)
    csv_path = os.path.join(base, f"workload_{cfg['scenario']}.csv")
    write_workload_csv(csv_path, requests)
    print(f"      {len(requests)} requests -> {csv_path}")

    print("[4/5] Analyzing workload ...")
    res = analyze_workload(requests, policies, vm_mips, node_bw,
                           cfg["window"], cfg["overload_threshold"], cfg["horizon"])

    print("[5/5] Rendering figures ...")
    paths = [
        fig_cpu_intensity(res, os.path.join(fig_dir, "01_cpu_intensity.png"), cfg),
        fig_bw_intensity(res, os.path.join(fig_dir, "02_bw_intensity.png"), cfg),
        fig_arrival_rate(res, os.path.join(fig_dir, "03_arrival_rate.png"), cfg),
        fig_interarrival_hist(res, os.path.join(fig_dir, "04_interarrival_hist.png"), cfg),
        fig_ecdf_cpu(res, os.path.join(fig_dir, "05_ecdf_cpu.png"), cfg),
        fig_ecdf_bw(res, os.path.join(fig_dir, "06_ecdf_bw.png"), cfg),
        fig_heatmap_cpu(res, os.path.join(fig_dir, "07_heatmap_cpu.png"), cfg),
        fig_heatmap_bw(res, os.path.join(fig_dir, "08_heatmap_bw.png"), cfg),
        fig_heatmap_vnf(res, os.path.join(fig_dir, "09_heatmap_vnf_traversal.png"), cfg),
        fig_mean_peak_summary(res, os.path.join(fig_dir, "10_mean_peak_summary.png"), cfg),
    ]
    for p in paths:
        if p:
            print(f"      figure -> {p}")

    md_path = write_analysis_report(res, cfg, policies, vm_mips, paths,
                                    os.path.join(base, "analysis_report.md"))
    json_path = write_stats_json(res, cfg, os.path.join(base, "analysis_stats.json"))
    print(f"      report -> {md_path}")
    print(f"      stats  -> {json_path}")
    print("\nDone. All outputs in:", os.path.abspath(base))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
