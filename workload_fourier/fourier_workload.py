# #!/usr/bin/env python3
# """Fourier workload generator - tối ưu cho DRL training.

# Thay đổi chính:
# 1. Giảm biến động tần số cao, tập trung vào dao động chậm (phù hợp DQN không memory)
# 2. Thêm kịch bản curriculum (drl_easy, drl_medium, drl_hard, drl_curriculum)
# 3. Giới hạn tải tối đa 120-150% thay vì 300-400% (tránh môi trường quá khó)
# 4. Tăng tài nguyên tối thiểu để đảm bảo luôn có host khả dụng
# 5. Thêm tham số --load-intensity và --max-overload để điều chỉnh linh hoạt
# 6. Cân bằng CPU và BW demand tốt hơn
# """

# import argparse
# import bisect
# import csv
# import json
# import math
# import os
# import random
# import sys
# from dataclasses import dataclass, field

# try:
#     import numpy as _np
# except Exception:
#     _np = None

# try:
#     import matplotlib
#     matplotlib.use("Agg")
#     import matplotlib.pyplot as plt
#     HAS_MPL = True
# except Exception:
#     HAS_MPL = False

# # ===========================================================================
# # 1. HẰNG SỐ & TOPOLOGY
# # ===========================================================================

# PROCESSING_VMS = [
#     "client-01", "fw-edge-01", "lb-01", "ids-01", "fw-core-01",
#     "nat-01", "proxy-01", "monitor-01", "web-server-01",
# ]

# LINKS = [
#     ("client-01", "fw-edge-01"),
#     ("fw-edge-01", "lb-01"),
#     ("lb-01", "ids-01"),
#     ("ids-01", "fw-core-01"),
#     ("fw-core-01", "nat-01"),
#     ("nat-01", "proxy-01"),
#     ("proxy-01", "monitor-01"),
#     ("monitor-01", "web-server-01"),
# ]

# DEFAULT_VM_MIPS = 5000000
# DEFAULT_VM_BW = 4000000
# DEFAULT_LINK_BW = 3000000

# VM_MIPS = {vm: DEFAULT_VM_MIPS for vm in set(PROCESSING_VMS)}
# LINK_BW = {link: DEFAULT_LINK_BW for link in LINKS}
->15, flow =0
java.lang.IllegalArgumentException: createChannel(): dest is null, cannot create channel! VM #11 (fw-edge-01) in (host11)->VM #15 (lb-01) in (host21)|0
	at org.cloudbus.cloudsim.sdn.nos.ChannelManager.createChannel(C

# def load_virtual_topology(path):
#     """Nạp mips VM / băng thông link từ virtual.json; thiếu file thì dùng mặc định."""
#     vm_mips = dict(VM_MIPS)
#     link_bw = dict(LINK_BW)
#     flow_bw = {}
#     if not path or not os.path.exists(path):
#         return vm_mips, link_bw, flow_bw
#     with open(path, encoding="utf-8") as f:
#         doc = json.load(f)
#     for node in doc.get("nodes", []):
#         name = node.get("name")
#         if name and "mips" in node:
#             vm_mips[name] = int(node["mips"])
#     for link in doc.get("links", []):
#         src = link.get("source")
#         dst = link.get("destination")
#         bw = link.get("bandwidth")
#         if src and dst and bw is not None and int(bw) > 0:
#             link_bw[(src, dst)] = int(bw)
#     for pol in doc.get("policies", []):
#         flowname = pol.get("flowname")
#         bw = pol.get("bandwidth")
#         if flowname and bw is not None:
#             flow_bw[flowname] = int(bw)
#     for flowname, bw in doc.get("sfc_flow_bandwidth", {}).items():
#         flow_bw[flowname] = int(bw)
#     return vm_mips, link_bw, flow_bw


# def load_policies_from_virtual(path):
#     """Đọc các SFC policy từ virtual.json."""
#     if not path or not os.path.exists(path):
#         return []
#     with open(path, encoding="utf-8") as f:
#         doc = json.load(f)
#     out = []
#     for pol in doc.get("policies", []):
#         src = pol.get("source")
#         dst = pol.get("destination")
#         fname = pol.get("flowname")
#         sfc = pol.get("sfc", []) or []
#         if not (src and dst and fname):
#             continue
#         chain = [src] + list(sfc) + [dst]
#         out.append({"flowname": fname, "chain": chain})
#     return out


# def _union_chains(policies):
#     vms, links, seen = set(), [], set()
#     for pol in policies:
#         chain = pol["chain"]
#         for vm in chain:
#             vms.add(vm)
#         for i in range(len(chain) - 1):
#             lk = (chain[i], chain[i + 1])
#             if lk not in seen:
#                 seen.add(lk)
#                 links.append(lk)
#     return vms, links


# # ===========================================================================
# # 2. PROFILE FOURIER SERIES (ĐÃ TỐI ƯU)
# # ===========================================================================

# class FourierProfile:
#     """f(t) = offset + trend*t + SUM_k A_k * sin(2*pi*f_k*t + phi_k)."""

#     def __init__(self, offset=0.0, trend=0.0, harmonics=()):
#         self.offset = float(offset)
#         self.trend = float(trend)
#         self.harmonics = [(float(f), float(a), float(p)) for f, a, p in harmonics]

#     def eval(self, t):
#         y = self.offset + self.trend * t
#         for f, a, p in self.harmonics:
#             y += a * math.sin(2.0 * math.pi * f * t + p)
#         return y

#     def eval_many(self, times):
#         if _np is not None:
#             ts = _np.asarray(times, dtype=float)
#             y = _np.full_like(ts, self.offset) + self.trend * ts
#             for f, a, p in self.harmonics:
#                 y += a * _np.sin(2.0 * math.pi * f * ts + p)
#             return y
#         out = [self.offset + self.trend * t for t in times]
#         for f, a, p in self.harmonics:
#             w = 2.0 * math.pi * f
#             for i, t in enumerate(times):
#                 out[i] += a * math.sin(w * t + p)
#         return out

#     def max_rate(self, t_start, t_end, n=4000):
#         if _np is not None:
#             vals = self.eval_many(_np.linspace(t_start, t_end, n))
#         else:
#             vals = self.eval_many([t_start + (t_end - t_start) * i / (n - 1) for i in range(n)])
#         return float(max(vals))

#     def __repr__(self):
#         return (f"FourierProfile(offset={self.offset:.4g}, trend={self.trend:.4g}, "
#                 f"harmonics={len(self.harmonics)})")

#     @staticmethod
#     def constant(value):
#         return FourierProfile(offset=value)

#     @staticmethod
#     def aligned(offset, trend, freq_list, amp_list, t_peak):
#         """Căn đỉnh: phi_k = pi/2 - 2*pi*f_k*t_peak."""
#         harmonics = []
#         for f, a in zip(freq_list, amp_list):
#             phase = math.pi / 2.0 - 2.0 * math.pi * f * t_peak
#             harmonics.append((f, a, phase))
#         return FourierProfile(offset=offset, trend=trend, harmonics=harmonics)


# # ===========================================================================
# # 3. ĐỌC / GHI WORKLOAD CSV
# # ===========================================================================

# HEADER = (
#     "atime,name.1,zeros,w.1.1,link.1.2,name.2,p.1.2,w.2.1,link.2.3,name.3,p.2.3,"
#     "w.3,link.3.2,name.2,p.3.2,w.2.2,link.2.1,name.1,p.2.1,w.1.2"
# )


# @dataclass
# class Step:
#     proc_vm: str
#     cloudlet_len: int
#     link: str = None
#     dst_vm: str = None
#     pkt_len: int = None


# @dataclass
# class WorkloadRequest:
#     atime: float
#     submit_vm: str
#     submit_pkt_size: int = 0
#     steps: list = field(default_factory=list)

#     def total_cpu(self):
#         return sum(s.cloudlet_len for s in self.steps)

#     def total_bw(self):
#         return sum(s.pkt_len or 0 for s in self.steps)


# def read_workload_csv(path):
#     requests = []
#     with open(path, newline="", encoding="utf-8") as f:
#         for idx, row in enumerate(csv.reader(f)):
#             row = [c.strip() for c in row if c.strip() != ""]
#             if not row:
#                 continue
#             if idx == 0 and not _looks_like_data(row):
#                 continue
#             requests.append(_parse_row(row))
#     return requests


# def _looks_like_data(row):
#     try:
#         float(row[0])
#         return True
#     except (ValueError, IndexError):
#         return False


# def _parse_row(fields):
#     atime = float(fields[0])
#     submit_vm = fields[1]
#     submit_pkt = int(float(fields[2]))
#     steps = []
#     proc_vm = submit_vm
#     i = 3
#     while i < len(fields):
#         cloudlet_len = int(float(fields[i]))
#         i += 1
#         if i < len(fields):
#             link, dst_vm, pkt_len = fields[i], fields[i + 1], int(float(fields[i + 2]))
#             i += 3
#         else:
#             link, dst_vm, pkt_len = None, None, None
#         steps.append(Step(proc_vm=proc_vm, cloudlet_len=cloudlet_len,
#                           link=link, dst_vm=dst_vm, pkt_len=pkt_len))
#         proc_vm = dst_vm if dst_vm is not None else proc_vm
#     return WorkloadRequest(atime=atime, submit_vm=submit_vm,
#                            submit_pkt_size=submit_pkt, steps=steps)


# def write_workload_csv(path, requests, header=HEADER):
#     os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
#     with open(path, "w", newline="", encoding="utf-8") as f:
#         writer = csv.writer(f)
#         writer.writerow(header.split(","))
#         for req in requests:
#             parts = [f"{req.atime:.10g}", req.submit_vm, str(req.submit_pkt_size)]
#             for step in req.steps:
#                 parts.append(str(step.cloudlet_len))
#                 if step.link is not None:
#                     parts.extend([step.link, step.dst_vm, str(step.pkt_len)])
#             writer.writerow(parts)


# # ===========================================================================
# # 4. GENERATOR - TỐI ƯU CHO DRL
# # ===========================================================================

# @dataclass
# class TrafficSpec:
#     name: str
#     horizon: float
#     dt: float
#     arrival_rate: FourierProfile
#     cpu_demand: dict = field(default_factory=dict)
#     bw_demand: dict = field(default_factory=dict)
#     weights: dict = field(default_factory=dict)
#     cpu_floor: float = 0.05
#     bw_floor: float = 0.05
#     seed: int = 42
#     load_intensity: float = 1.0
#     max_overload: float = 1.3  # Giới hạn tải tối đa 130%


# def _poisson_arrivals(rate_profile, t_start, t_end, seed, intensity=1.0):
#     rng = random.Random(seed)
#     lam_max = max(rate_profile.max_rate(t_start, t_end), 1e-6)
#     times = []
#     t = t_start
#     while t < t_end:
#         t += -math.log(1.0 - rng.random()) / lam_max
#         if t >= t_end:
#             break
#         if rng.random() < max(rate_profile.eval(t), 0.0) * intensity / lam_max:
#             times.append(t)
#     return times


# def _default_weights(processing_vms):
#     counts = {}
#     for vm in processing_vms:
#         counts[vm] = counts.get(vm, 0) + 1
#     return {vm: [1.0 / n] * n for vm, n in counts.items()}


# def _build_request(t, rate_t, spec, vm_mips, link_bw, flow_bw,
#                    processing_vms, links, weights, flowname="default"):
#     rate = max(rate_t, 1e-6)
#     pos_by_vm = {vm: 0 for vm in set(processing_vms)}
#     cloudlets, pkts = [], []
#     flow_cap = flow_bw.get(flowname, link_bw.get((processing_vms[0], processing_vms[-1]), DEFAULT_LINK_BW))
    
#     for vm in processing_vms:
#         cap = vm_mips[vm]
#         # Giới hạn demand không vượt quá max_overload
#         raw_demand = spec.cpu_demand[vm].eval(t) * spec.load_intensity
#         max_demand = spec.max_overload * cap
#         demand = min(max(raw_demand, spec.cpu_floor * cap), max_demand)
#         cloudlets.append(max(1, int(round(demand * weights[vm][pos_by_vm[vm]] / rate))))
#         pos_by_vm[vm] += 1
    
#     for link in links:
#         cap = flow_cap
#         raw_demand = spec.bw_demand[link].eval(t) * spec.load_intensity
#         max_demand = spec.max_overload * cap
#         demand = min(max(raw_demand, spec.bw_floor * cap), max_demand)
#         pkts.append(max(1, int(round(demand / rate))))

#     steps = []
#     for i, vm in enumerate(processing_vms):
#         has_tx = i < len(links)
#         steps.append(Step(proc_vm=vm, cloudlet_len=cloudlets[i],
#                           link=flowname if has_tx else None,
#                           dst_vm=processing_vms[i + 1] if has_tx else None,
#                           pkt_len=pkts[i] if has_tx else None))
#     return WorkloadRequest(atime=t, submit_vm=processing_vms[0],
#                            submit_pkt_size=0, steps=steps)


# def generate_workload_csv(spec, out_path, vm_mips, link_bw, flow_bw=None, write=True, policies=None):
#     if flow_bw is None:
#         flow_bw = {}
#     requests = []
#     if policies:
#         for pol in policies:
#             chain = pol["chain"]
#             links = [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
#             weights = _default_weights(chain)
#             seed = (spec.seed + abs(hash(pol["flowname"]))) % 1_000_003
#             for t in _poisson_arrivals(spec.arrival_rate, 0.0, spec.horizon, seed, spec.load_intensity):
#                 requests.append(_build_request(t, spec.arrival_rate.eval(t), spec,
#                                                vm_mips, link_bw, flow_bw,
#                                                chain, links, weights,
#                                                flowname=pol["flowname"]))
#     else:
#         weights = spec.weights or _default_weights(PROCESSING_VMS)
#         for t in _poisson_arrivals(spec.arrival_rate, 0.0, spec.horizon, spec.seed, spec.load_intensity):
#             requests.append(_build_request(t, spec.arrival_rate.eval(t), spec,
#                                            vm_mips, link_bw, flow_bw,
#                                            PROCESSING_VMS, LINKS, weights))
#     if write:
#         write_workload_csv(out_path, requests)
#     return requests


# # ---------------------------- KỊCH BẢN TỐI ƯU CHO DRL ----------------------------

# SCENARIOS = (
#     "drl_easy",
#     "drl_medium",
#     "drl_hard",
#     "drl_curriculum",
#     "fourier_normal",
#     "fourier_mips_overload",
#     "fourier_bw_overload",
#     "fourier_dual_overload",
#     "fourier_ramp",
#     "fourier_burst",
#     "fourier_vnf_overload",
#     "fourier_timeout",
#     "fourier_ranked_load",
# )

# SCENARIO_DOCS = {
#     "drl_easy": "Tải nhẹ 30-60%, ít biến động - phù hợp DRL bắt đầu học",
#     "drl_medium": "Tải trung bình 40-80%, dao động chậm - DRL nâng cao",
#     "drl_hard": "Tải cao 60-120%, có peak ngắn - DRL thử thách",
#     "drl_curriculum": "Kết hợp easy->medium->hard trong một horizon - curriculum learning",
#     "fourier_normal": "dao động 25-65% năng lực (mô phỏng tải chuẩn ~50%)",
#     "fourier_mips_overload": "MIPS đỉnh 135% VM -> VM khóa tải CPU",
#     "fourier_bw_overload": "BW đỉnh 135% link -> link nghẽn (khóa tải BW)",
#     "fourier_dual_overload": "cả MIPS lẫn BW vượt 100% tại cùng thời điểm",
#     "fourier_ramp": "tăng tuyến tính 30% -> 140% (bão hòa duy trì)",
#     "fourier_burst": "xung tải hẹp (5 điều hòa) đỉnh 160%",
#     "fourier_vnf_overload": "tải trọng tập trung vào VNF (130-150%), endpoint nhẹ (20-40%)",
#     "fourier_timeout": "quá tải VNF kéo dài 300-400% + arrival bursty gây timeout",
#     "fourier_ranked_load": "tải trung-cao, burst vừa phải, đủ phân tách lựa chọn host để TOPSIS vượt random và random vượt thudong",
# }


# def _aligned_drl(cap, off_frac, amp_frac, horizon, t_peak, n_harm=2, wts=(0.7, 0.3)):
#     """Tạo Fourier profile với ít harmonics (dao động chậm) cho DRL."""
#     f0 = 1.0 / horizon  # Chỉ dùng tần số cơ bản và bậc 2
#     freqs = [f0 * k for k in range(1, n_harm + 1)]
#     sw = sum(wts[:n_harm])
#     amps = [amp_frac * cap * w / sw for w in wts[:n_harm]]
#     return FourierProfile.aligned(off_frac * cap, 0.0, freqs, amps, t_peak)


# def _arrival_drl(horizon, base_rate=80.0, variation=10.0):
#     """Arrival rate ổn định, ít biến động."""
#     f0 = 1.0 / horizon
#     return FourierProfile.aligned(base_rate, 0.0, [f0], [variation], 0.5 * horizon)


# def make_scenario(name, horizon=10.0, dt=0.02, t_peak=None, vm_mips=None, link_bw=None, 
#                   policies=None, load_intensity=1.0, max_overload=1.3):
#     """Tạo TrafficSpec cho kịch bản (đã tối ưu cho DRL)."""
#     if name not in SCENARIOS:
#         raise ValueError(f"Kịch bản '{name}' không tồn tại. Chọn: {', '.join(SCENARIOS)}")

#     if policies:
#         p_vms, p_links = _union_chains(policies)
#     else:
#         p_vms, p_links = set(PROCESSING_VMS), list(LINKS)
#     mips = {vm: (vm_mips or {}).get(vm, DEFAULT_VM_MIPS) for vm in p_vms}
#     bw = {lk: (link_bw or {}).get(lk, DEFAULT_LINK_BW) for lk in p_links}

#     if t_peak is None:
#         t_peak = 0.5 * horizon

#     # Các hàm tạo profile CPU/BW cho DRL
#     def cpu_for_drl(off, amp, n_harm=2):
#         return {vm: _aligned_drl(mips[vm], off, amp, horizon, t_peak, n_harm) for vm in mips}

#     def bw_for_drl(off, amp, n_harm=2):
#         return {lk: _aligned_drl(bw[lk], off, amp, horizon, t_peak, n_harm) for lk in bw}

#     # Kịch bản DRL tối ưu
#     if name == "drl_easy":
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 80, 5),
#                            cpu_demand=cpu_for_drl(0.35, 0.15),
#                            bw_demand=bw_for_drl(0.35, 0.15),
#                            max_overload=0.6, load_intensity=load_intensity)
    
#     if name == "drl_medium":
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 10),
#                            cpu_demand=cpu_for_drl(0.50, 0.25),
#                            bw_demand=bw_for_drl(0.50, 0.25),
#                            max_overload=0.9, load_intensity=load_intensity)
    
#     if name == "drl_hard":
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 100, 15),
#                            cpu_demand=cpu_for_drl(0.65, 0.45),
#                            bw_demand=bw_for_drl(0.65, 0.45),
#                            max_overload=1.2, load_intensity=load_intensity)
    
#     if name == "drl_curriculum":
#         # Chia horizon thành 3 giai đoạn: easy (0-1/3), medium (1/3-2/3), hard (2/3-1)
#         third = horizon / 3.0
#         easy_cpu = cpu_for_drl(0.35, 0.15)
#         medium_cpu = cpu_for_drl(0.50, 0.25)
#         hard_cpu = cpu_for_drl(0.65, 0.45)
#         easy_bw = bw_for_drl(0.35, 0.15)
#         medium_bw = bw_for_drl(0.50, 0.25)
#         hard_bw = bw_for_drl(0.65, 0.45)
        
#         # Tạo profile kết hợp (dùng offset và trend để chuyển giai đoạn)
#         combined_cpu = {}
#         combined_bw = {}
        
#         for vm in mips:
#             # Tạo profile với 3 giai đoạn bằng cách dùng piecewise
#             def cpu_profile(t, vm=vm):
#                 if t < third:
#                     return easy_cpu[vm].eval(t)
#                 elif t < 2*third:
#                     return medium_cpu[vm].eval(t)
#                 else:
#                     return hard_cpu[vm].eval(t)
            
#             # Tạo FourierProfile xấp xỉ bằng cách sample
#             samples = [cpu_profile(i * horizon / 100) for i in range(101)]
#             combined_cpu[vm] = FourierProfile(offset=np.mean(samples) if _np else sum(samples)/len(samples),
#                                              trend=0.0,
#                                              harmonics=[(1.0/horizon, 
#                                                         (max(samples) - min(samples)) * 0.3, 
#                                                         0.0)])
        
#         for lk in bw:
#             def bw_profile(t, lk=lk):
#                 if t < third:
#                     return easy_bw[lk].eval(t)
#                 elif t < 2*third:
#                     return medium_bw[lk].eval(t)
#                 else:
#                     return hard_bw[lk].eval(t)
            
#             samples = [bw_profile(i * horizon / 100) for i in range(101)]
#             combined_bw[lk] = FourierProfile(offset=np.mean(samples) if _np else sum(samples)/len(samples),
#                                             trend=0.0,
#                                             harmonics=[(1.0/horizon,
#                                                        (max(samples) - min(samples)) * 0.3,
#                                                        0.0)])
        
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 10),
#                            cpu_demand=combined_cpu, bw_demand=combined_bw,
#                            max_overload=1.2, load_intensity=load_intensity)

#     # Kịch bản gốc (giữ nguyên nhưng giới hạn max_overload)
#     def cpu_for(off, amp, n_harm=3):
#         return {vm: _aligned_drl(mips[vm], off, amp, horizon, t_peak, n_harm) for vm in mips}

#     def bw_for(off, amp, n_harm=3):
#         return {lk: _aligned_drl(bw[lk], off, amp, horizon, t_peak, n_harm) for lk in bw}

#     normal_cpu, normal_bw = cpu_for(0.45, 0.20), bw_for(0.45, 0.20)

#     if name == "fourier_normal":
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 80, 10),
#                            cpu_demand=normal_cpu, bw_demand=normal_bw,
#                            max_overload=max_overload, load_intensity=load_intensity)
#     if name == "fourier_mips_overload":
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 15),
#                            cpu_demand=cpu_for(0.55, 0.70), bw_demand=normal_bw,
#                            max_overload=max_overload, load_intensity=load_intensity)
#     if name == "fourier_bw_overload":
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 15),
#                            cpu_demand=normal_cpu, bw_demand=bw_for(0.55, 0.70),
#                            max_overload=max_overload, load_intensity=load_intensity)
#     if name == "fourier_dual_overload":
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 100, 20),
#                            cpu_demand=cpu_for(0.55, 0.70), bw_demand=bw_for(0.55, 0.70),
#                            max_overload=max_overload, load_intensity=load_intensity)
#     if name == "fourier_ramp":
#         spec = TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 80, 10),
#                            cpu_demand=cpu_for(0.30, 0.10), bw_demand=bw_for(0.30, 0.10),
#                            cpu_floor=0.02, bw_floor=0.02,
#                            max_overload=max_overload, load_intensity=load_intensity)
#         for vm, prof in spec.cpu_demand.items():
#             prof.offset = 0.30 * mips[vm]
#             prof.trend = (min(1.30, max_overload) - 0.30) * mips[vm] / horizon
#         for lk, prof in spec.bw_demand.items():
#             prof.offset = 0.30 * bw[lk]
#             prof.trend = (min(1.30, max_overload) - 0.30) * bw[lk] / horizon
#         return spec
#     if name == "fourier_vnf_overload":
#         endpoint_cpu = cpu_for(0.30, 0.10)
#         vnf_cpu = {}
#         for vm in mips:
#             if any(vm.startswith(p) for p in ["fw-", "ids-", "dpi-", "lb-", "nat-", "vpn-", "wan-opt-", "video-opt-", "proxy-", "monitor-"]):
#                 vnf_cpu[vm] = _aligned_drl(mips[vm], 0.55, min(0.80, max_overload - 0.45), horizon, t_peak, n_harm=3)
#             else:
#                 vnf_cpu[vm] = endpoint_cpu[vm]
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 15),
#                            cpu_demand=vnf_cpu, bw_demand=normal_bw,
#                            max_overload=max_overload, load_intensity=load_intensity)
#     if name == "fourier_timeout":
#         endpoint_cpu = cpu_for(0.35, 0.20)
#         vnf_cpu = {}
#         for vm in mips:
#             if any(vm.startswith(p) for p in ["fw-", "ids-", "dpi-", "lb-", "nat-", "vpn-", "wan-opt-", "video-opt-", "proxy-", "monitor-"]):
#                 # Giới hạn quá tải ở mức vừa phải (150% thay vì 400%)
#                 vnf_cpu[vm] = _aligned_drl(mips[vm], 0.80, min(0.70, max_overload - 0.80), horizon, t_peak, n_harm=3)
#             else:
#                 vnf_cpu[vm] = endpoint_cpu[vm]
#         return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 100, 20),
#                            cpu_demand=vnf_cpu, bw_demand=normal_bw,
#                            cpu_floor=0.15, bw_floor=0.05,
#                            max_overload=max_overload, load_intensity=load_intensity)

#     if name == "fourier_ranked_load":
#         # Kịch bản benchmark có phân tách rõ:
#         # - CPU/BW đủ cao để tạo áp lực và timeout ở chiến thuật đơn giản
#         # - Nhưng chưa nặng tới mức mọi host đều cùng "xấu", để TOPSIS có lợi thế
#         # - Burst ngắn giúp random dễ chọn nhầm host trong các đỉnh tải
#         ranked_cpu = {}
#         ranked_bw = {}
#         for vm in mips:
#             if any(vm.startswith(p) for p in ["fw-", "ids-", "dpi-", "lb-", "nat-", "vpn-", "wan-opt-", "video-opt-", "proxy-", "monitor-"]):
#                 ranked_cpu[vm] = _aligned_drl(
#                     mips[vm], 0.58, min(0.42, max_overload - 0.58), horizon, t_peak, n_harm=3
#                 )
#             else:
#                 ranked_cpu[vm] = _aligned_drl(mips[vm], 0.34, 0.14, horizon, t_peak, n_harm=2)

#         for lk in bw:
#             ranked_bw[lk] = _aligned_drl(
#                 bw[lk], 0.48, min(0.30, max_overload - 0.48), horizon, t_peak, n_harm=3
#             )

#         return TrafficSpec(
#             name, horizon, dt, _arrival_drl(horizon, 95, 14),
#             cpu_demand=ranked_cpu, bw_demand=ranked_bw,
#             cpu_floor=0.06, bw_floor=0.05,
#             max_overload=max_overload, load_intensity=load_intensity
#         )
    
#     # Mặc định
#     return TrafficSpec(name, horizon, dt, _arrival_drl(horizon),
#                        cpu_demand=cpu_for(0.60, 0.80, n_harm=4),
#                        bw_demand=bw_for(0.60, 0.80, n_harm=4),
#                        cpu_floor=0.03, bw_floor=0.03,
#                        max_overload=max_overload, load_intensity=load_intensity)


# # ===========================================================================
# # 5. PHÂN TÍCH CƯỜNG ĐỘ TẢI & OVERLOAD (GIỮ NGUYÊN)
# # ===========================================================================

# @dataclass
# class OverloadEpisode:
#     kind: str
#     key: str
#     start: float
#     end: float
#     duration: float
#     peak: float


# @dataclass
# class ResourceStats:
#     kind: str
#     key: str
#     capacity: float
#     mean: float
#     max: float
#     overload_frac: float
#     episodes: list = field(default_factory=list)


# def _aggregate(requests):
#     n = len(requests)
#     cpu_rows, bw_rows = [], []
#     vms, links = [], []
#     for r in requests:
#         cpu_vm, bw_link = {}, {}
#         for s in r.steps:
#             cpu_vm[s.proc_vm] = cpu_vm.get(s.proc_vm, 0.0) + s.cloudlet_len
#             if s.pkt_len is not None and s.dst_vm is not None:
#                 k = (s.proc_vm, s.dst_vm)
#                 bw_link[k] = bw_link.get(k, 0.0) + s.pkt_len
#         for k in cpu_vm:
#             if k not in vms:
#                 vms.append(k)
#         for k in bw_link:
#             if k not in links:
#                 links.append(k)
#         cpu_rows.append(cpu_vm)
#         bw_rows.append(bw_link)
#     cpu = {k: [0.0] * n for k in vms}
#     bw = {k: [0.0] * n for k in links}
#     for i in range(n):
#         for k, v in cpu_rows[i].items():
#             cpu[k][i] = float(v)
#         for k, v in bw_rows[i].items():
#             bw[k][i] = float(v)
#     return [r.atime for r in requests], cpu, bw


# def _intensity_series(times, values, grid, window, cap):
#     order = sorted(range(len(times)), key=times.__getitem__)
#     ts = [times[i] for i in order]
#     pref = [0.0]
#     for i in order:
#         pref.append(pref[-1] + values[i])
#     out = []
#     for g in grid:
#         total = pref[bisect.bisect_left(ts, g + window)] - pref[bisect.bisect_left(ts, g)]
#         out.append(total / (cap * window))
#     return out


# def _episodes(grid, intensity, threshold, window, kind, key, merge_gap=None):
#     merge_gap = window if merge_gap is None else merge_gap
#     episodes, start, peak = [], None, 0.0
#     for g, val, flag in zip(grid, intensity, [v >= threshold for v in intensity]):
#         if flag:
#             if start is None:
#                 start = g
#             peak = max(peak, val)
#         elif start is not None and g - start > merge_gap:
#             episodes.append(OverloadEpisode(kind, key, start, g, g - start, peak))
#             start, peak = None, 0.0
#     if start is not None and (grid[-1] + window) - start > merge_gap:
#         episodes.append(OverloadEpisode(kind, key, start, grid[-1] + window,
#                                         (grid[-1] + window) - start, peak))
#     return episodes


# def analyze_workload(requests, vm_mips, link_bw, window=1.0, threshold=1.0,
#                      t_start=0.0, t_end=None):
#     times, cpu, bw = _aggregate(requests)
#     if t_end is None:
#         t_end = (max(times) + window) if times else window
#     grid = [t_start + i * window for i in range(int(math.ceil((t_end - t_start) / window)))]

#     cpu_intensity = {vm: _intensity_series(times, cpu[vm], grid, window, vm_mips.get(vm, 1.0))
#                      for vm in cpu}
#     bw_intensity = {lk: _intensity_series(times, bw[lk], grid, window, link_bw.get(lk, 1.0))
#                     for lk in bw}

#     stats = []
#     for vm, iv in cpu_intensity.items():
#         ovf = sum(1 for v in iv if v >= threshold) / len(iv) if iv else 0.0
#         stats.append(ResourceStats("cpu", vm, vm_mips.get(vm, 0.0),
#                                    sum(iv) / len(iv) if iv else 0.0,
#                                    max(iv) if iv else 0.0, ovf,
#                                    _episodes(grid, iv, threshold, window, "cpu", vm)))
#     for lk, iv in bw_intensity.items():
#         ovf = sum(1 for v in iv if v >= threshold) / len(iv) if iv else 0.0
#         label = f"{lk[0]}->{lk[1]}"
#         stats.append(ResourceStats("bw", label, link_bw.get(lk, 0.0),
#                                    sum(iv) / len(iv) if iv else 0.0,
#                                    max(iv) if iv else 0.0, ovf,
#                                    _episodes(grid, iv, threshold, window, "bw", label)))
#     return grid, cpu_intensity, bw_intensity, stats


# def format_report(grid, cpu_intensity, bw_intensity, stats, window, threshold):
#     lines = [f"# Phân tích workload | window={window}s | threshold={threshold}",
#              f"{'loại':<5}{'tài nguyên':<14}{'năng lực':>14}{'mean':>10}{'max':>10}{'ovl%':>8}"]
#     for st in stats:
#         cap = f"{st.capacity:.0f}" if st.capacity else "-"
#         lines.append(f"{st.kind:<5}{st.key:<14}{cap:>14}{st.mean:>10.3f}"
#                      f"{st.max:>10.3f}{100.0 * st.overload_frac:>8.1f}")
#     n_ep = sum(len(st.episodes) for st in stats)
#     lines.append(f"# Tổng số đợt overload: {n_ep}")
#     for st in stats:
#         for ep in st.episodes:
#             lines.append(f"  [overload] {st.kind} {st.key}: {ep.start:.2f}s -> {ep.end:.2f}s "
#                          f"(dài {ep.duration:.2f}s, đỉnh {ep.peak:.2f})")
#     return "\n".join(lines)


# def verify_scenario(spec, requests, vm_mips, link_bw, window=0.5):
#     _, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=window)
#     lines = [f"# Kiểm chứng kịch bản '{spec.name}' (window={window}s)",
#              f"{'loại':<5}{'tài nguyên':<14}{'mục tiêu đỉnh':>14}{'đạt được':>12}"]
#     for vm, prof in spec.cpu_demand.items():
#         target = prof.max_rate(0, spec.horizon) / vm_mips.get(vm, 1.0)
#         achieved = max(cpu_iv[vm]) if cpu_iv.get(vm) else 0.0
#         lines.append(f"{'cpu':<5}{vm:<14}{target:>14.3f}{achieved:>12.3f}")
#     for lk, prof in spec.bw_demand.items():
#         target = prof.max_rate(0, spec.horizon) / link_bw.get(lk, 1.0)
#         achieved = max(bw_iv[lk]) if bw_iv.get(lk) else 0.0
#         lines.append(f"{'bw':<5}{f'{lk[0]}->{lk[1]}':<14}{target:>14.3f}{achieved:>12.3f}")
#     return "\n".join(lines)


# # ===========================================================================
# # 6. VẼ BIỂU ĐỒ (GIỮ NGUYÊN)
# # ===========================================================================

# def _plot_series(x, series, threshold, title, ylabel, out_path, labels):
#     if not HAS_MPL:
#         print("matplotlib chưa được cài - bỏ qua vẽ biểu đồ.")
#         return False
#     fig, ax = plt.subplots(figsize=(10, 5))
#     for key, y in series.items():
#         ax.plot(x, y, label=labels.get(key, str(key)))
#     ax.axhline(threshold, color="red", ls="--", lw=1.2,
#                label=f"Ngưỡng overload ({threshold:.0%})")
#     ax.set_xlabel("Thời gian (s)")
#     ax.set_ylabel(ylabel)
#     ax.set_title(title)
#     ax.legend(loc="upper right", fontsize=8)
#     ax.grid(True, alpha=0.3)
#     fig.tight_layout()
#     fig.savefig(out_path, dpi=150)
#     plt.close(fig)
#     return True


# def plot_workload(grid, cpu_intensity, bw_intensity, threshold, out_dir, prefix):
#     os.makedirs(out_dir, exist_ok=True)
#     saved = []
#     cpu_labels = {vm: f"VM {vm}" for vm in cpu_intensity}
#     bw_labels = {lk: f"{lk[0]} -> {lk[1]}" for lk in bw_intensity}
#     if _plot_series(grid, cpu_intensity, threshold, "Fourier workload - Cường độ tải CPU",
#                     "Cường độ tải CPU (lần năng lực mips)",
#                     os.path.join(out_dir, f"{prefix}_cpu.png"), cpu_labels):
#         saved.append(f"{prefix}_cpu.png")
#     if _plot_series(grid, bw_intensity, threshold, "Fourier workload - Cường độ tải BW",
#                     "Cường độ tải BW (lần năng lực link)",
#                     os.path.join(out_dir, f"{prefix}_bw.png"), bw_labels):
#         saved.append(f"{prefix}_bw.png")
#     return saved


# # ===========================================================================
# # 7. CLI (CẬP NHẬT)
# # ===========================================================================

# def cmd_list(_):
#     print("Kịch bản Fourier có sẵn:")
#     for s in SCENARIOS:
#         print(f"  - {s:<22} {SCENARIO_DOCS[s]}")
#     return 0


# def cmd_generate(args):
#     vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
#     policies = load_policies_from_virtual(args.virtual_json)
#     spec = make_scenario(args.scenario, horizon=args.horizon, dt=args.dt,
#                         t_peak=args.t_peak, vm_mips=vm_mips, link_bw=link_bw,
#                         policies=policies, load_intensity=args.load_intensity,
#                         max_overload=args.max_overload)
#     requests = generate_workload_csv(spec, args.out, vm_mips, link_bw, flow_bw,
#                                       policies=policies)
#     print(f"[OK] {args.scenario}: {len(requests)} requests -> {args.out}")
#     if not args.no_verify:
#         print(verify_scenario(spec, requests, vm_mips, link_bw))
#     if args.plot:
#         grid, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=0.5)
#         for f in plot_workload(grid, cpu_iv, bw_iv, 1.0,
#                                os.path.dirname(args.out) or ".", spec.name):
#             print(f"[OK] biểu đồ -> {os.path.join(os.path.dirname(args.out) or '.', f)}")
#     return 0


# def cmd_all(args):
#     vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
#     policies = load_policies_from_virtual(args.virtual_json)
#     os.makedirs(args.outdir, exist_ok=True)
#     for name in SCENARIOS:
#         spec = make_scenario(name, horizon=args.horizon, dt=args.dt,
#                             t_peak=args.t_peak, vm_mips=vm_mips, link_bw=link_bw,
#                             policies=policies, load_intensity=args.load_intensity,
#                             max_overload=args.max_overload)
#         out = os.path.join(args.outdir, f"{name}_h{args.horizon:g}.csv")
#         requests = generate_workload_csv(spec, out, vm_mips, link_bw, flow_bw,
#                                          policies=policies)
#         print(f"[OK] {name}: {len(requests)} requests -> {out}")
#         if not args.no_verify:
#             print(verify_scenario(spec, requests, vm_mips, link_bw))
#         if args.plot:
#             grid, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=0.5)
#             for f in plot_workload(grid, cpu_iv, bw_iv, 1.0, args.outdir, name):
#                 print(f"[OK] biểu đồ -> {os.path.join(args.outdir, f)}")
#         print()
#     return 0


# def cmd_analyze(args):
#     requests = read_workload_csv(args.csv)
#     vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
#     grid, cpu_iv, bw_iv, stats = analyze_workload(requests, vm_mips, link_bw,
#                                                   window=args.window,
#                                                   threshold=args.threshold)
#     print(format_report(grid, cpu_iv, bw_iv, stats, args.window, args.threshold))
#     if args.plot:
#         prefix = os.path.splitext(os.path.basename(args.csv))[0]
#         for f in plot_workload(grid, cpu_iv, bw_iv, args.threshold, args.outdir, prefix):
#             print(f"[OK] biểu đồ -> {os.path.join(args.outdir, f)}")
#     if args.json_out:
#         os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
#         payload = {
#             "file": args.csv, "window": args.window, "threshold": args.threshold,
#             "requests": len(requests),
#             "stats": [{
#                 "kind": st.kind, "resource": st.key, "capacity": st.capacity,
#                 "mean": st.mean, "max": st.max, "overload_frac": st.overload_frac,
#                 "episodes": [{"start": e.start, "end": e.end,
#                               "duration": e.duration, "peak": e.peak} for e in st.episodes],
#             } for st in stats],
#         }
#         with open(args.json_out, "w", encoding="utf-8") as f:
#             json.dump(payload, f, indent=2)
#         print(f"[OK] JSON -> {args.json_out}")
#     return 0


# def cmd_plot(args):
#     requests = read_workload_csv(args.csv)
#     vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
#     grid, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=args.window)
#     prefix = os.path.splitext(os.path.basename(args.csv))[0]
#     saved = plot_workload(grid, cpu_iv, bw_iv, 1.0, args.outdir, prefix)
#     if not saved:
#         print("Không vẽ được (thiếu matplotlib).")
#         return 1
#     for f in saved:
#         print(f"[OK] {os.path.join(args.outdir, f)}")
#     return 0


# def build_parser():
#     ap = argparse.ArgumentParser(
#         description="Fourier workload generator/analyzer tối ưu cho DRL")
#     sub = ap.add_subparsers(dest="cmd", required=True)

#     p = sub.add_parser("list", help="Liệt kê kịch bản có sẵn")
#     p.set_defaults(func=cmd_list)

#     p = sub.add_parser("generate", help="Sinh workload CSV từ kịch bản Fourier")
#     p.add_argument("--scenario", default="drl_easy")
#     p.add_argument("--horizon", type=float, default=200.0, help="Thời gian mô phỏng (s)")
#     p.add_argument("--dt", type=float, default=0.02, help="Bước kiểm chứng (s)")
#     p.add_argument("--t-peak", type=float, default=None)
#     p.add_argument("--seed", type=int, default=42)
#     p.add_argument("--out", default="data/generated/workload200.csv")
#     p.add_argument("--virtual-json", default="sdn-example-virtual.json")
#     p.add_argument("--no-verify", action="store_true")
#     p.add_argument("--plot", action="store_true")
#     p.add_argument("--load-intensity", type=float, default=1.5)
#     p.add_argument("--max-overload", type=float, default=4, help="Giới hạn tải tối đa (mặc định: 1.3 = 130 %% )")
#     p.set_defaults(func=cmd_generate)

#     p = sub.add_parser("all", help="Sinh tất cả kịch bản")
#     p.add_argument("--horizon", type=float, default=1000.0)
#     p.add_argument("--dt", type=float, default=0.02)
#     p.add_argument("--t-peak", type=float, default=None)
#     p.add_argument("--outdir", default="data/generated")
#     p.add_argument("--virtual-json", default="sdn-example-virtual.json")
#     p.add_argument("--no-verify", action="store_true")
#     p.add_argument("--plot", action="store_true")
#     p.add_argument("--load-intensity", type=float, default=1.0)
#     p.add_argument("--max-overload", type=float, default=1.3)
#     p.set_defaults(func=cmd_all)

#     p = sub.add_parser("analyze", help="Phân tích cường độ tải MIPS/BW")
#     p.add_argument("csv")
#     p.add_argument("--window", type=float, default=1.0)
#     p.add_argument("--threshold", type=float, default=1.0)
#     p.add_argument("--virtual-json", default="sdn-example-virtual.json")
#     p.add_argument("--plot", action="store_true")
#     p.add_argument("--outdir", default="report")
#     p.add_argument("--json-out", default=None)
#     p.set_defaults(func=cmd_analyze)

#     p = sub.add_parser("plot", help="Vẽ biểu đồ cường độ tải")
#     p.add_argument("csv")
#     p.add_argument("--window", type=float, default=0.5)
#     p.add_argument("--virtual-json", default="sdn-example-virtual.json")
#     p.add_argument("--outdir", default="report")
#     p.set_defaults(func=cmd_plot)
#     return ap


# def main(argv=None):
#     args = build_parser().parse_args(argv)
#     return args.func(args)


# if __name__ == "__main__":
#     sys.exit(main())




#!/usr/bin/env python3
"""Fourier workload generator - tối ưu cho DRL training.

Thay đổi chính:
1. Giảm biến động tần số cao, tập trung vào dao động chậm (phù hợp DQN không memory)
2. Thêm kịch bản curriculum (drl_easy, drl_medium, drl_hard, drl_curriculum)
3. Giới hạn tải tối đa 120-150% thay vì 300-400% (tránh môi trường quá khó)
4. Tăng tài nguyên tối thiểu để đảm bảo luôn có host khả dụng
5. Thêm tham số --load-intensity và --max-overload để điều chỉnh linh hoạt
6. Cân bằng CPU và BW demand tốt hơn
7. [MỚI] Thêm chế độ --direct-sfc: workload chỉ gồm 2 chặng (VM nguồn -> VM đích),
   không sinh cloudlet CPU riêng cho từng VNF trung gian trong SFC. Việc gói tin
   thực sự đi qua chuỗi VNF nào là do tầng SDN/NFV route theo policy tại runtime,
   generator chỉ cần tạo đúng lưu lượng đầu-cuối (end-to-end) giữa nguồn và đích.
"""

import argparse
import bisect
import csv
import json
import math
import os
import random
import sys
from dataclasses import dataclass, field

try:
    import numpy as _np
except Exception:
    _np = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

# ===========================================================================
# 1. HẰNG SỐ & TOPOLOGY
# ===========================================================================

PROCESSING_VMS = [
    "client-01", "fw-edge-01", "lb-01", "ids-01", "fw-core-01",
    "nat-01", "proxy-01", "monitor-01", "web-server-01",
]

LINKS = [
    ("client-01", "fw-edge-01"),
    ("fw-edge-01", "lb-01"),
    ("lb-01", "ids-01"),
    ("ids-01", "fw-core-01"),
    ("fw-core-01", "nat-01"),
    ("nat-01", "proxy-01"),
    ("proxy-01", "monitor-01"),
    ("monitor-01", "web-server-01"),
]

DEFAULT_VM_MIPS = 5000000
DEFAULT_VM_BW = 4000000
DEFAULT_LINK_BW = 3000000

VM_MIPS = {vm: DEFAULT_VM_MIPS for vm in set(PROCESSING_VMS)}
LINK_BW = {link: DEFAULT_LINK_BW for link in LINKS}


def load_virtual_topology(path):
    """Nạp mips VM / băng thông link từ virtual.json; thiếu file thì dùng mặc định."""
    vm_mips = dict(VM_MIPS)
    link_bw = dict(LINK_BW)
    flow_bw = {}
    if not path or not os.path.exists(path):
        return vm_mips, link_bw, flow_bw
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    for node in doc.get("nodes", []):
        name = node.get("name")
        if name and "mips" in node:
            vm_mips[name] = int(node["mips"])
    for link in doc.get("links", []):
        src = link.get("source")
        dst = link.get("destination")
        bw = link.get("bandwidth")
        if src and dst and bw is not None and int(bw) > 0:
            link_bw[(src, dst)] = int(bw)
    for pol in doc.get("policies", []):
        flowname = pol.get("flowname")
        bw = pol.get("bandwidth")
        if flowname and bw is not None:
            flow_bw[flowname] = int(bw)
    for flowname, bw in doc.get("sfc_flow_bandwidth", {}).items():
        flow_bw[flowname] = int(bw)
    return vm_mips, link_bw, flow_bw


def load_policies_from_virtual(path):
    """Đọc các SFC policy từ virtual.json."""
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    out = []
    for pol in doc.get("policies", []):
        src = pol.get("source")
        dst = pol.get("destination")
        fname = pol.get("flowname")
        sfc = pol.get("sfc", []) or []
        if not (src and dst and fname):
            continue
        chain = [src] + list(sfc) + [dst]
        out.append({"flowname": fname, "chain": chain})
    return out


def count_vnfs(path):
    """Đếm số node middlebox (VNF) trong 1 file virtual.json."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return sum(1 for n in doc.get("nodes", []) if n.get("type") == "middlebox")


def avg_chain_len(policies):
    """Độ dài trung bình của chain (source + sfc + destination) trên các policy."""
    if not policies:
        return 0.0
    return sum(len(p["chain"]) for p in policies) / len(policies)


def _union_chains(policies):
    vms, links, seen = set(), [], set()
    for pol in policies:
        chain = pol["chain"]
        for vm in chain:
            vms.add(vm)
        for i in range(len(chain) - 1):
            lk = (chain[i], chain[i + 1])
            if lk not in seen:
                seen.add(lk)
                links.append(lk)
    return vms, links


# ===========================================================================
# 2. PROFILE FOURIER SERIES (ĐÃ TỐI ƯU)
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
        if _np is not None:
            ts = _np.asarray(times, dtype=float)
            y = _np.full_like(ts, self.offset) + self.trend * ts
            for f, a, p in self.harmonics:
                y += a * _np.sin(2.0 * math.pi * f * ts + p)
            return y
        out = [self.offset + self.trend * t for t in times]
        for f, a, p in self.harmonics:
            w = 2.0 * math.pi * f
            for i, t in enumerate(times):
                out[i] += a * math.sin(w * t + p)
        return out

    def max_rate(self, t_start, t_end, n=4000):
        if _np is not None:
            vals = self.eval_many(_np.linspace(t_start, t_end, n))
        else:
            vals = self.eval_many([t_start + (t_end - t_start) * i / (n - 1) for i in range(n)])
        return float(max(vals))

    def __repr__(self):
        return (f"FourierProfile(offset={self.offset:.4g}, trend={self.trend:.4g}, "
                f"harmonics={len(self.harmonics)})")

    @staticmethod
    def constant(value):
        return FourierProfile(offset=value)

    @staticmethod
    def aligned(offset, trend, freq_list, amp_list, t_peak):
        """Căn đỉnh: phi_k = pi/2 - 2*pi*f_k*t_peak."""
        harmonics = []
        for f, a in zip(freq_list, amp_list):
            phase = math.pi / 2.0 - 2.0 * math.pi * f * t_peak
            harmonics.append((f, a, phase))
        return FourierProfile(offset=offset, trend=trend, harmonics=harmonics)


# ===========================================================================
# 3. ĐỌC / GHI WORKLOAD CSV
# ===========================================================================

HEADER = (
    "atime,name.1,zeros,w.1.1,link.1.2,name.2,p.1.2,w.2.1,link.2.3,name.3,p.2.3,"
    "w.3,link.3.2,name.2,p.3.2,w.2.2,link.2.1,name.1,p.2.1,w.1.2"
)


@dataclass
class Step:
    proc_vm: str
    cloudlet_len: int
    link: str = None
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


def read_workload_csv(path):
    requests = []
    with open(path, newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.reader(f)):
            row = [c.strip() for c in row if c.strip() != ""]
            if not row:
                continue
            if idx == 0 and not _looks_like_data(row):
                continue
            requests.append(_parse_row(row))
    return requests


def _looks_like_data(row):
    try:
        float(row[0])
        return True
    except (ValueError, IndexError):
        return False


def _parse_row(fields):
    atime = float(fields[0])
    submit_vm = fields[1]
    submit_pkt = int(float(fields[2]))
    steps = []
    proc_vm = submit_vm
    i = 3
    while i < len(fields):
        cloudlet_len = int(float(fields[i]))
        i += 1
        if i < len(fields):
            link, dst_vm, pkt_len = fields[i], fields[i + 1], int(float(fields[i + 2]))
            i += 3
        else:
            link, dst_vm, pkt_len = None, None, None
        steps.append(Step(proc_vm=proc_vm, cloudlet_len=cloudlet_len,
                          link=link, dst_vm=dst_vm, pkt_len=pkt_len))
        proc_vm = dst_vm if dst_vm is not None else proc_vm
    return WorkloadRequest(atime=atime, submit_vm=submit_vm,
                           submit_pkt_size=submit_pkt, steps=steps)


def write_workload_csv(path, requests, header=HEADER):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header.split(","))
        for req in requests:
            parts = [f"{req.atime:.10g}", req.submit_vm, str(req.submit_pkt_size)]
            for step in req.steps:
                parts.append(str(step.cloudlet_len))
                if step.link is not None:
                    parts.extend([step.link, step.dst_vm, str(step.pkt_len)])
            writer.writerow(parts)


# ===========================================================================
# 4. GENERATOR - TỐI ƯU CHO DRL
# ===========================================================================

@dataclass
class TrafficSpec:
    name: str
    horizon: float
    dt: float
    arrival_rate: FourierProfile
    cpu_demand: dict = field(default_factory=dict)
    bw_demand: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    cpu_floor: float = 0.05
    bw_floor: float = 0.05
    seed: int = 42
    load_intensity: float = 1.0
    max_overload: float = 1.3  # Giới hạn tải tối đa 130%


def _poisson_arrivals(rate_profile, t_start, t_end, seed, intensity=1.0):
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


def _default_weights(processing_vms):
    counts = {}
    for vm in processing_vms:
        counts[vm] = counts.get(vm, 0) + 1
    return {vm: [1.0 / n] * n for vm, n in counts.items()}


def _cpu_step_demand(vm, t, spec, vm_mips):
    """Tính cloudlet-length (chưa chia rate) cho 1 VM tại thời điểm t, có giới hạn overload."""
    cap = vm_mips[vm]
    raw_demand = spec.cpu_demand[vm].eval(t) * spec.load_intensity
    max_demand = spec.max_overload * cap
    return min(max(raw_demand, spec.cpu_floor * cap), max_demand)


def _build_request_direct(t, rate, spec, vm_mips, link_bw, flow_bw,
                          full_chain, full_links, flowname):
    """[MỚI] Sinh request chỉ gồm 2 chặng: VM nguồn -> VM đích.

    Không tạo cloudlet CPU cho các VNF trung gian trong SFC - việc gói tin
    thực sự đi qua VNF nào do tầng SDN/NFV route theo policy `flowname` ở
    runtime (đã khai báo trong virtual.json). Generator chỉ cần đảm bảo
    đúng lưu lượng end-to-end (CPU tại nguồn/đích + băng thông trên "đường
    ống ảo" nguồn->đích) với đúng đặc trưng dao động Fourier như kịch bản
    gốc.
    """
    src, dst = full_chain[0], full_chain[-1]

    demand_src = _cpu_step_demand(src, t, spec, vm_mips)
    demand_dst = _cpu_step_demand(dst, t, spec, vm_mips)
    cloudlet_src = max(1, int(round(demand_src / rate)))
    cloudlet_dst = max(1, int(round(demand_dst / rate)))

    # Năng lực "đường ống ảo" nguồn->đích:
    # 1) Ưu tiên bandwidth khai báo riêng cho flow (policies[].bandwidth hoặc
    #    sfc_flow_bandwidth trong virtual.json).
    # 2) Nếu không có, dùng link nghẽn cổ chai (nhỏ nhất) trong toàn bộ chain
    #    SFC gốc - vì thông lượng end-to-end không thể vượt quá link yếu nhất.
    if flowname in flow_bw:
        path_cap = flow_bw[flowname]
    elif full_links:
        path_cap = min(link_bw.get(lk, DEFAULT_LINK_BW) for lk in full_links)
    else:
        path_cap = DEFAULT_LINK_BW

    # Giữ lại đặc trưng dao động tải: lấy tỉ lệ tải (so với năng lực riêng của
    # từng link gốc) cao nhất trong chain tại thời điểm t, rồi áp tỉ lệ đó lên
    # năng lực đường ống ảo mới.
    frac = 0.3
    if full_links:
        fracs = []
        for lk in full_links:
            cap_lk = link_bw.get(lk, DEFAULT_LINK_BW)
            raw = spec.bw_demand[lk].eval(t) * spec.load_intensity
            fracs.append(raw / cap_lk)
        frac = max(fracs)
    demand_bw = min(max(frac * path_cap, spec.bw_floor * path_cap),
                    spec.max_overload * path_cap)
    pkt = max(1, int(round(demand_bw / rate)))

    steps = [
        Step(proc_vm=src, cloudlet_len=cloudlet_src, link=flowname,
            dst_vm=dst, pkt_len=pkt),
        Step(proc_vm=dst, cloudlet_len=cloudlet_dst, link=None,
            dst_vm=None, pkt_len=None),
    ]
    return WorkloadRequest(atime=t, submit_vm=src, submit_pkt_size=0, steps=steps)


def _build_request(t, rate_t, spec, vm_mips, link_bw, flow_bw,
                   processing_vms, links, weights, flowname="default",
                   direct_sfc=False):
    rate = max(rate_t, 1e-6)

    if direct_sfc:
        return _build_request_direct(t, rate, spec, vm_mips, link_bw, flow_bw,
                                     processing_vms, links, flowname)

    pos_by_vm = {vm: 0 for vm in set(processing_vms)}
    cloudlets, pkts = [], []
    flow_cap = flow_bw.get(flowname, link_bw.get((processing_vms[0], processing_vms[-1]), DEFAULT_LINK_BW))

    for vm in processing_vms:
        demand = _cpu_step_demand(vm, t, spec, vm_mips)
        cloudlets.append(max(1, int(round(demand * weights[vm][pos_by_vm[vm]] / rate))))
        pos_by_vm[vm] += 1

    for link in links:
        cap = flow_cap
        raw_demand = spec.bw_demand[link].eval(t) * spec.load_intensity
        max_demand = spec.max_overload * cap
        demand = min(max(raw_demand, spec.bw_floor * cap), max_demand)
        pkts.append(max(1, int(round(demand / rate))))

    steps = []
    for i, vm in enumerate(processing_vms):
        has_tx = i < len(links)
        steps.append(Step(proc_vm=vm, cloudlet_len=cloudlets[i],
                          link=flowname if has_tx else None,
                          dst_vm=processing_vms[i + 1] if has_tx else None,
                          pkt_len=pkts[i] if has_tx else None))
    return WorkloadRequest(atime=t, submit_vm=processing_vms[0],
                           submit_pkt_size=0, steps=steps)


def generate_workload_csv(spec, out_path, vm_mips, link_bw, flow_bw=None, write=True,
                          policies=None, direct_sfc=False):
    """direct_sfc=True: sinh request 2 chặng (nguồn->đích) cho mỗi SFC policy,
    thay vì đi qua từng VNF trong chain. Chỉ có tác dụng khi có `policies`."""
    if flow_bw is None:
        flow_bw = {}
    requests = []
    if policies:
        for pol in policies:
            chain = pol["chain"]
            links = [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
            weights = _default_weights(chain)
            seed = (spec.seed + abs(hash(pol["flowname"]))) % 1_000_003
            for t in _poisson_arrivals(spec.arrival_rate, 0.0, spec.horizon, seed, spec.load_intensity):
                requests.append(_build_request(t, spec.arrival_rate.eval(t), spec,
                                               vm_mips, link_bw, flow_bw,
                                               chain, links, weights,
                                               flowname=pol["flowname"],
                                               direct_sfc=direct_sfc))
    else:
        weights = spec.weights or _default_weights(PROCESSING_VMS)
        for t in _poisson_arrivals(spec.arrival_rate, 0.0, spec.horizon, spec.seed, spec.load_intensity):
            requests.append(_build_request(t, spec.arrival_rate.eval(t), spec,
                                           vm_mips, link_bw, flow_bw,
                                           PROCESSING_VMS, LINKS, weights,
                                           direct_sfc=direct_sfc))
    if write:
        write_workload_csv(out_path, requests)
    return requests


# ---------------------------- KỊCH BẢN TỐI ƯU CHO DRL ----------------------------

SCENARIOS = (
    "drl_easy",
    "drl_medium",
    "drl_hard",
    "drl_curriculum",
    "fourier_normal",
    "fourier_mips_overload",
    "fourier_bw_overload",
    "fourier_dual_overload",
    "fourier_ramp",
    "fourier_burst",
    "fourier_vnf_overload",
    "fourier_timeout",
    "fourier_ranked_load",
)

SCENARIO_DOCS = {
    "drl_easy": "Tải nhẹ 30-60%, ít biến động - phù hợp DRL bắt đầu học",
    "drl_medium": "Tải trung bình 40-80%, dao động chậm - DRL nâng cao",
    "drl_hard": "Tải cao 60-120%, có peak ngắn - DRL thử thách",
    "drl_curriculum": "Kết hợp easy->medium->hard trong một horizon - curriculum learning",
    "fourier_normal": "dao động 25-65% năng lực (mô phỏng tải chuẩn ~50%)",
    "fourier_mips_overload": "MIPS đỉnh 135% VM -> VM khóa tải CPU",
    "fourier_bw_overload": "BW đỉnh 135% link -> link nghẽn (khóa tải BW)",
    "fourier_dual_overload": "cả MIPS lẫn BW vượt 100% tại cùng thời điểm",
    "fourier_ramp": "tăng tuyến tính 30% -> 140% (bão hòa duy trì)",
    "fourier_burst": "xung tải hẹp (5 điều hòa) đỉnh 160%",
    "fourier_vnf_overload": "tải trọng tập trung vào VNF (130-150%), endpoint nhẹ (20-40%)",
    "fourier_timeout": "quá tải VNF kéo dài 300-400% + arrival bursty gây timeout",
    "fourier_ranked_load": "tải trung-cao, burst vừa phải, đủ phân tách lựa chọn host để TOPSIS vượt random và random vượt thudong",
}


def _aligned_drl(cap, off_frac, amp_frac, horizon, t_peak, n_harm=2, wts=(0.7, 0.3)):
    """Tạo Fourier profile với ít harmonics (dao động chậm) cho DRL."""
    f0 = 1.0 / horizon  # Chỉ dùng tần số cơ bản và bậc 2
    freqs = [f0 * k for k in range(1, n_harm + 1)]
    sw = sum(wts[:n_harm])
    amps = [amp_frac * cap * w / sw for w in wts[:n_harm]]
    return FourierProfile.aligned(off_frac * cap, 0.0, freqs, amps, t_peak)


def _arrival_drl(horizon, base_rate=80.0, variation=10.0):
    """Arrival rate ổn định, ít biến động."""
    f0 = 1.0 / horizon
    return FourierProfile.aligned(base_rate, 0.0, [f0], [variation], 0.5 * horizon)


def make_scenario(name, horizon=10.0, dt=0.02, t_peak=None, vm_mips=None, link_bw=None,
                  policies=None, load_intensity=1.0, max_overload=1.3):
    """Tạo TrafficSpec cho kịch bản (đã tối ưu cho DRL)."""
    if name not in SCENARIOS:
        raise ValueError(f"Kịch bản '{name}' không tồn tại. Chọn: {', '.join(SCENARIOS)}")

    if policies:
        p_vms, p_links = _union_chains(policies)
    else:
        p_vms, p_links = set(PROCESSING_VMS), list(LINKS)
    mips = {vm: (vm_mips or {}).get(vm, DEFAULT_VM_MIPS) for vm in p_vms}
    bw = {lk: (link_bw or {}).get(lk, DEFAULT_LINK_BW) for lk in p_links}

    if t_peak is None:
        t_peak = 0.5 * horizon

    # Các hàm tạo profile CPU/BW cho DRL
    def cpu_for_drl(off, amp, n_harm=2):
        return {vm: _aligned_drl(mips[vm], off, amp, horizon, t_peak, n_harm) for vm in mips}

    def bw_for_drl(off, amp, n_harm=2):
        return {lk: _aligned_drl(bw[lk], off, amp, horizon, t_peak, n_harm) for lk in bw}

    # Kịch bản DRL tối ưu
    if name == "drl_easy":
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 80, 5),
                           cpu_demand=cpu_for_drl(0.35, 0.15),
                           bw_demand=bw_for_drl(0.35, 0.15),
                           max_overload=0.6, load_intensity=load_intensity)

    if name == "drl_medium":
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 10),
                           cpu_demand=cpu_for_drl(0.50, 0.25),
                           bw_demand=bw_for_drl(0.50, 0.25),
                           max_overload=0.9, load_intensity=load_intensity)

    if name == "drl_hard":
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 100, 15),
                           cpu_demand=cpu_for_drl(0.65, 0.45),
                           bw_demand=bw_for_drl(0.65, 0.45),
                           max_overload=1.2, load_intensity=load_intensity)

    if name == "drl_curriculum":
        # Chia horizon thành 3 giai đoạn: easy (0-1/3), medium (1/3-2/3), hard (2/3-1)
        third = horizon / 3.0
        easy_cpu = cpu_for_drl(0.35, 0.15)
        medium_cpu = cpu_for_drl(0.50, 0.25)
        hard_cpu = cpu_for_drl(0.65, 0.45)
        easy_bw = bw_for_drl(0.35, 0.15)
        medium_bw = bw_for_drl(0.50, 0.25)
        hard_bw = bw_for_drl(0.65, 0.45)

        combined_cpu = {}
        combined_bw = {}

        for vm in mips:
            def cpu_profile(t, vm=vm):
                if t < third:
                    return easy_cpu[vm].eval(t)
                elif t < 2 * third:
                    return medium_cpu[vm].eval(t)
                else:
                    return hard_cpu[vm].eval(t)

            samples = [cpu_profile(i * horizon / 100) for i in range(101)]
            combined_cpu[vm] = FourierProfile(offset=_np.mean(samples) if _np else sum(samples) / len(samples),
                                             trend=0.0,
                                             harmonics=[(1.0 / horizon,
                                                        (max(samples) - min(samples)) * 0.3,
                                                        0.0)])

        for lk in bw:
            def bw_profile(t, lk=lk):
                if t < third:
                    return easy_bw[lk].eval(t)
                elif t < 2 * third:
                    return medium_bw[lk].eval(t)
                else:
                    return hard_bw[lk].eval(t)

            samples = [bw_profile(i * horizon / 100) for i in range(101)]
            combined_bw[lk] = FourierProfile(offset=_np.mean(samples) if _np else sum(samples) / len(samples),
                                            trend=0.0,
                                            harmonics=[(1.0 / horizon,
                                                       (max(samples) - min(samples)) * 0.3,
                                                       0.0)])

        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 10),
                           cpu_demand=combined_cpu, bw_demand=combined_bw,
                           max_overload=1.2, load_intensity=load_intensity)

    # Kịch bản gốc (giữ nguyên nhưng giới hạn max_overload)
    def cpu_for(off, amp, n_harm=3):
        return {vm: _aligned_drl(mips[vm], off, amp, horizon, t_peak, n_harm) for vm in mips}

    def bw_for(off, amp, n_harm=3):
        return {lk: _aligned_drl(bw[lk], off, amp, horizon, t_peak, n_harm) for lk in bw}

    normal_cpu, normal_bw = cpu_for(0.45, 0.20), bw_for(0.45, 0.20)

    if name == "fourier_normal":
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 80, 10),
                           cpu_demand=normal_cpu, bw_demand=normal_bw,
                           max_overload=max_overload, load_intensity=load_intensity)
    if name == "fourier_mips_overload":
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 15),
                           cpu_demand=cpu_for(0.55, 0.70), bw_demand=normal_bw,
                           max_overload=max_overload, load_intensity=load_intensity)
    if name == "fourier_bw_overload":
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 15),
                           cpu_demand=normal_cpu, bw_demand=bw_for(0.55, 0.70),
                           max_overload=max_overload, load_intensity=load_intensity)
    if name == "fourier_dual_overload":
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 100, 20),
                           cpu_demand=cpu_for(0.55, 0.70), bw_demand=bw_for(0.55, 0.70),
                           max_overload=max_overload, load_intensity=load_intensity)
    if name == "fourier_ramp":
        spec = TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 80, 10),
                           cpu_demand=cpu_for(0.30, 0.10), bw_demand=bw_for(0.30, 0.10),
                           cpu_floor=0.02, bw_floor=0.02,
                           max_overload=max_overload, load_intensity=load_intensity)
        for vm, prof in spec.cpu_demand.items():
            prof.offset = 0.30 * mips[vm]
            prof.trend = (min(1.30, max_overload) - 0.30) * mips[vm] / horizon
        for lk, prof in spec.bw_demand.items():
            prof.offset = 0.30 * bw[lk]
            prof.trend = (min(1.30, max_overload) - 0.30) * bw[lk] / horizon
        return spec
    if name == "fourier_vnf_overload":
        endpoint_cpu = cpu_for(0.30, 0.10)
        vnf_cpu = {}
        for vm in mips:
            if any(vm.startswith(p) for p in ["fw-", "ids-", "dpi-", "lb-", "nat-", "vpn-", "wan-opt-", "video-opt-", "proxy-", "monitor-"]):
                vnf_cpu[vm] = _aligned_drl(mips[vm], 0.55, min(0.80, max_overload - 0.45), horizon, t_peak, n_harm=3)
            else:
                vnf_cpu[vm] = endpoint_cpu[vm]
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 90, 15),
                           cpu_demand=vnf_cpu, bw_demand=normal_bw,
                           max_overload=max_overload, load_intensity=load_intensity)
    if name == "fourier_timeout":
        endpoint_cpu = cpu_for(0.35, 0.20)
        vnf_cpu = {}
        for vm in mips:
            if any(vm.startswith(p) for p in ["fw-", "ids-", "dpi-", "lb-", "nat-", "vpn-", "wan-opt-", "video-opt-", "proxy-", "monitor-"]):
                vnf_cpu[vm] = _aligned_drl(mips[vm], 0.80, min(0.70, max_overload - 0.80), horizon, t_peak, n_harm=3)
            else:
                vnf_cpu[vm] = endpoint_cpu[vm]
        return TrafficSpec(name, horizon, dt, _arrival_drl(horizon, 100, 20),
                           cpu_demand=vnf_cpu, bw_demand=normal_bw,
                           cpu_floor=0.15, bw_floor=0.05,
                           max_overload=max_overload, load_intensity=load_intensity)

    if name == "fourier_ranked_load":
        ranked_cpu = {}
        ranked_bw = {}
        for vm in mips:
            if any(vm.startswith(p) for p in ["fw-", "ids-", "dpi-", "lb-", "nat-", "vpn-", "wan-opt-", "video-opt-", "proxy-", "monitor-"]):
                ranked_cpu[vm] = _aligned_drl(
                    mips[vm], 0.58, min(0.42, max_overload - 0.58), horizon, t_peak, n_harm=3
                )
            else:
                ranked_cpu[vm] = _aligned_drl(mips[vm], 0.34, 0.14, horizon, t_peak, n_harm=2)

        for lk in bw:
            ranked_bw[lk] = _aligned_drl(
                bw[lk], 0.48, min(0.30, max_overload - 0.48), horizon, t_peak, n_harm=3
            )

        return TrafficSpec(
            name, horizon, dt, _arrival_drl(horizon, 95, 14),
            cpu_demand=ranked_cpu, bw_demand=ranked_bw,
            cpu_floor=0.06, bw_floor=0.05,
            max_overload=max_overload, load_intensity=load_intensity
        )

    # Mặc định
    return TrafficSpec(name, horizon, dt, _arrival_drl(horizon),
                       cpu_demand=cpu_for(0.60, 0.80, n_harm=4),
                       bw_demand=bw_for(0.60, 0.80, n_harm=4),
                       cpu_floor=0.03, bw_floor=0.03,
                       max_overload=max_overload, load_intensity=load_intensity)


# ===========================================================================
# 5. PHÂN TÍCH CƯỜNG ĐỘ TẢI & OVERLOAD (GIỮ NGUYÊN)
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


def _aggregate(requests):
    n = len(requests)
    cpu_rows, bw_rows = [], []
    vms, links = [], []
    for r in requests:
        cpu_vm, bw_link = {}, {}
        for s in r.steps:
            cpu_vm[s.proc_vm] = cpu_vm.get(s.proc_vm, 0.0) + s.cloudlet_len
            if s.pkt_len is not None and s.dst_vm is not None:
                k = (s.proc_vm, s.dst_vm)
                bw_link[k] = bw_link.get(k, 0.0) + s.pkt_len
        for k in cpu_vm:
            if k not in vms:
                vms.append(k)
        for k in bw_link:
            if k not in links:
                links.append(k)
        cpu_rows.append(cpu_vm)
        bw_rows.append(bw_link)
    cpu = {k: [0.0] * n for k in vms}
    bw = {k: [0.0] * n for k in links}
    for i in range(n):
        for k, v in cpu_rows[i].items():
            cpu[k][i] = float(v)
        for k, v in bw_rows[i].items():
            bw[k][i] = float(v)
    return [r.atime for r in requests], cpu, bw


def _intensity_series(times, values, grid, window, cap):
    order = sorted(range(len(times)), key=times.__getitem__)
    ts = [times[i] for i in order]
    pref = [0.0]
    for i in order:
        pref.append(pref[-1] + values[i])
    out = []
    for g in grid:
        total = pref[bisect.bisect_left(ts, g + window)] - pref[bisect.bisect_left(ts, g)]
        out.append(total / (cap * window))
    return out


def _episodes(grid, intensity, threshold, window, kind, key, merge_gap=None):
    merge_gap = window if merge_gap is None else merge_gap
    episodes, start, peak = [], None, 0.0
    for g, val, flag in zip(grid, intensity, [v >= threshold for v in intensity]):
        if flag:
            if start is None:
                start = g
            peak = max(peak, val)
        elif start is not None and g - start > merge_gap:
            episodes.append(OverloadEpisode(kind, key, start, g, g - start, peak))
            start, peak = None, 0.0
    if start is not None and (grid[-1] + window) - start > merge_gap:
        episodes.append(OverloadEpisode(kind, key, start, grid[-1] + window,
                                        (grid[-1] + window) - start, peak))
    return episodes


def analyze_workload(requests, vm_mips, link_bw, window=1.0, threshold=1.0,
                     t_start=0.0, t_end=None):
    times, cpu, bw = _aggregate(requests)
    if t_end is None:
        t_end = (max(times) + window) if times else window
    grid = [t_start + i * window for i in range(int(math.ceil((t_end - t_start) / window)))]

    cpu_intensity = {vm: _intensity_series(times, cpu[vm], grid, window, vm_mips.get(vm, 1.0))
                     for vm in cpu}
    bw_intensity = {lk: _intensity_series(times, bw[lk], grid, window, link_bw.get(lk, DEFAULT_LINK_BW))
                    for lk in bw}

    stats = []
    for vm, iv in cpu_intensity.items():
        ovf = sum(1 for v in iv if v >= threshold) / len(iv) if iv else 0.0
        stats.append(ResourceStats("cpu", vm, vm_mips.get(vm, 0.0),
                                   sum(iv) / len(iv) if iv else 0.0,
                                   max(iv) if iv else 0.0, ovf,
                                   _episodes(grid, iv, threshold, window, "cpu", vm)))
    for lk, iv in bw_intensity.items():
        ovf = sum(1 for v in iv if v >= threshold) / len(iv) if iv else 0.0
        label = f"{lk[0]}->{lk[1]}"
        stats.append(ResourceStats("bw", label, link_bw.get(lk, DEFAULT_LINK_BW),
                                   sum(iv) / len(iv) if iv else 0.0,
                                   max(iv) if iv else 0.0, ovf,
                                   _episodes(grid, iv, threshold, window, "bw", label)))
    return grid, cpu_intensity, bw_intensity, stats


def format_report(grid, cpu_intensity, bw_intensity, stats, window, threshold):
    lines = [f"# Phân tích workload | window={window}s | threshold={threshold}",
             f"{'loại':<5}{'tài nguyên':<14}{'năng lực':>14}{'mean':>10}{'max':>10}{'ovl%':>8}"]
    for st in stats:
        cap = f"{st.capacity:.0f}" if st.capacity else "-"
        lines.append(f"{st.kind:<5}{st.key:<14}{cap:>14}{st.mean:>10.3f}"
                     f"{st.max:>10.3f}{100.0 * st.overload_frac:>8.1f}")
    n_ep = sum(len(st.episodes) for st in stats)
    lines.append(f"# Tổng số đợt overload: {n_ep}")
    for st in stats:
        for ep in st.episodes:
            lines.append(f"  [overload] {st.kind} {st.key}: {ep.start:.2f}s -> {ep.end:.2f}s "
                         f"(dài {ep.duration:.2f}s, đỉnh {ep.peak:.2f})")
    return "\n".join(lines)


def verify_scenario(spec, requests, vm_mips, link_bw, window=0.5):
    _, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=window)
    lines = [f"# Kiểm chứng kịch bản '{spec.name}' (window={window}s)",
             f"{'loại':<5}{'tài nguyên':<14}{'mục tiêu đỉnh':>14}{'đạt được':>12}"]
    for vm, prof in spec.cpu_demand.items():
        target = prof.max_rate(0, spec.horizon) / vm_mips.get(vm, 1.0)
        achieved = max(cpu_iv[vm]) if cpu_iv.get(vm) else 0.0
        lines.append(f"{'cpu':<5}{vm:<14}{target:>14.3f}{achieved:>12.3f}")
    for lk, prof in spec.bw_demand.items():
        target = prof.max_rate(0, spec.horizon) / link_bw.get(lk, DEFAULT_LINK_BW)
        achieved = max(bw_iv[lk]) if bw_iv.get(lk) else 0.0
        lines.append(f"{'bw':<5}{f'{lk[0]}->{lk[1]}':<14}{target:>14.3f}{achieved:>12.3f}")
    return "\n".join(lines)


# ===========================================================================
# 6. VẼ BIỂU ĐỒ (GIỮ NGUYÊN)
# ===========================================================================

def _plot_series(x, series, threshold, title, ylabel, out_path, labels):
    if not HAS_MPL:
        print("matplotlib chưa được cài - bỏ qua vẽ biểu đồ.")
        return False
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, y in series.items():
        ax.plot(x, y, label=labels.get(key, str(key)))
    ax.axhline(threshold, color="red", ls="--", lw=1.2,
               label=f"Ngưỡng overload ({threshold:.0%})")
    ax.set_xlabel("Thời gian (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_workload(grid, cpu_intensity, bw_intensity, threshold, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    cpu_labels = {vm: f"VM {vm}" for vm in cpu_intensity}
    bw_labels = {lk: f"{lk[0]} -> {lk[1]}" for lk in bw_intensity}
    if _plot_series(grid, cpu_intensity, threshold, "Fourier workload - Cường độ tải CPU",
                    "Cường độ tải CPU (lần năng lực mips)",
                    os.path.join(out_dir, f"{prefix}_cpu.png"), cpu_labels):
        saved.append(f"{prefix}_cpu.png")
    if _plot_series(grid, bw_intensity, threshold, "Fourier workload - Cường độ tải BW",
                    "Cường độ tải BW (lần năng lực link)",
                    os.path.join(out_dir, f"{prefix}_bw.png"), bw_labels):
        saved.append(f"{prefix}_bw.png")
    return saved


# ===========================================================================
# 7. CLI (CẬP NHẬT)
# ===========================================================================

def cmd_list(_):
    print("Kịch bản Fourier có sẵn:")
    for s in SCENARIOS:
        print(f"  - {s:<22} {SCENARIO_DOCS[s]}")
    return 0


def cmd_generate(args):
    vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
    policies = load_policies_from_virtual(args.virtual_json)
    spec = make_scenario(args.scenario, horizon=args.horizon, dt=args.dt,
                        t_peak=args.t_peak, vm_mips=vm_mips, link_bw=link_bw,
                        policies=policies, load_intensity=args.load_intensity,
                        max_overload=args.max_overload)
    requests = generate_workload_csv(spec, args.out, vm_mips, link_bw, flow_bw,
                                      policies=policies, direct_sfc=args.direct_sfc)
    print(f"[OK] {args.scenario}: {len(requests)} requests -> {args.out}"
         f"{' (direct src->dst, bỏ qua VNF trung gian)' if args.direct_sfc else ''}")
    if not args.no_verify:
        print(verify_scenario(spec, requests, vm_mips, link_bw))
    if args.plot:
        grid, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=0.5)
        for f in plot_workload(grid, cpu_iv, bw_iv, 1.0,
                               os.path.dirname(args.out) or ".", spec.name):
            print(f"[OK] biểu đồ -> {os.path.join(os.path.dirname(args.out) or '.', f)}")
    return 0


def cmd_all(args):
    vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
    policies = load_policies_from_virtual(args.virtual_json)
    os.makedirs(args.outdir, exist_ok=True)
    for name in SCENARIOS:
        spec = make_scenario(name, horizon=args.horizon, dt=args.dt,
                            t_peak=args.t_peak, vm_mips=vm_mips, link_bw=link_bw,
                            policies=policies, load_intensity=args.load_intensity,
                            max_overload=args.max_overload)
        out = os.path.join(args.outdir, f"{name}_h{args.horizon:g}.csv")
        requests = generate_workload_csv(spec, out, vm_mips, link_bw, flow_bw,
                                         policies=policies, direct_sfc=args.direct_sfc)
        print(f"[OK] {name}: {len(requests)} requests -> {out}")
        if not args.no_verify:
            print(verify_scenario(spec, requests, vm_mips, link_bw))
        if args.plot:
            grid, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=0.5)
            for f in plot_workload(grid, cpu_iv, bw_iv, 1.0, args.outdir, name):
                print(f"[OK] biểu đồ -> {os.path.join(args.outdir, f)}")
        print()
    return 0


def cmd_analyze(args):
    requests = read_workload_csv(args.csv)
    vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
    grid, cpu_iv, bw_iv, stats = analyze_workload(requests, vm_mips, link_bw,
                                                  window=args.window,
                                                  threshold=args.threshold)
    print(format_report(grid, cpu_iv, bw_iv, stats, args.window, args.threshold))
    if args.plot:
        prefix = os.path.splitext(os.path.basename(args.csv))[0]
        for f in plot_workload(grid, cpu_iv, bw_iv, args.threshold, args.outdir, prefix):
            print(f"[OK] biểu đồ -> {os.path.join(args.outdir, f)}")
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        payload = {
            "file": args.csv, "window": args.window, "threshold": args.threshold,
            "requests": len(requests),
            "stats": [{
                "kind": st.kind, "resource": st.key, "capacity": st.capacity,
                "mean": st.mean, "max": st.max, "overload_frac": st.overload_frac,
                "episodes": [{"start": e.start, "end": e.end,
                              "duration": e.duration, "peak": e.peak} for e in st.episodes],
            } for st in stats],
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[OK] JSON -> {args.json_out}")
    return 0


def cmd_plot(args):
    requests = read_workload_csv(args.csv)
    vm_mips, link_bw, flow_bw = load_virtual_topology(args.virtual_json)
    grid, cpu_iv, bw_iv, _ = analyze_workload(requests, vm_mips, link_bw, window=args.window)
    prefix = os.path.splitext(os.path.basename(args.csv))[0]
    saved = plot_workload(grid, cpu_iv, bw_iv, 1.0, args.outdir, prefix)
    if not saved:
        print("Không vẽ được (thiếu matplotlib).")
        return 1
    for f in saved:
        print(f"[OK] {os.path.join(args.outdir, f)}")
    return 0


def cmd_experiment(args):
    """Sinh cấu hình thực nghiệm cho nhiều topology (khác nhau về số lượng VNF),
    dùng để so sánh hành vi/tải khi số VNF trong SFC tăng dần (1, 5, 10, 15, 25, ...).

    Với mỗi file virtual.json trong --virtual-jsons và mỗi kịch bản trong
    --scenarios, sinh 1 workload CSV riêng (đặt trong thư mục con theo số VNF),
    rồi phân tích cường độ tải và tổng hợp vào experiment_summary.csv để dễ
    so sánh giữa các ngữ cảnh thực nghiệm.
    """
    rows = []
    os.makedirs(args.outdir, exist_ok=True)
    mode_tag = "direct" if args.direct_sfc else "sfc"

    for vjson in args.virtual_jsons:
        vm_mips, link_bw, flow_bw = load_virtual_topology(vjson)
        policies = load_policies_from_virtual(vjson)
        n_vnf = count_vnfs(vjson)
        tag = f"{n_vnf}vnf"
        subdir = os.path.join(args.outdir, tag)
        os.makedirs(subdir, exist_ok=True)

        for scenario in args.scenarios:
            spec = make_scenario(scenario, horizon=args.horizon, dt=args.dt,
                                t_peak=args.t_peak, vm_mips=vm_mips, link_bw=link_bw,
                                policies=policies, load_intensity=args.load_intensity,
                                max_overload=args.max_overload)
            out = os.path.join(subdir, f"{scenario}_{tag}_{mode_tag}.csv")
            requests = generate_workload_csv(spec, out, vm_mips, link_bw, flow_bw,
                                             policies=policies, direct_sfc=args.direct_sfc)
            _, _, _, stats = analyze_workload(requests, vm_mips, link_bw,
                                              window=args.window, threshold=args.threshold)
            cpu_stats = [s for s in stats if s.kind == "cpu"]
            bw_stats = [s for s in stats if s.kind == "bw"]
            mean_cpu_ovl = sum(s.overload_frac for s in cpu_stats) / max(1, len(cpu_stats))
            mean_bw_ovl = sum(s.overload_frac for s in bw_stats) / max(1, len(bw_stats))
            max_cpu = max((s.max for s in cpu_stats), default=0.0)
            max_bw = max((s.max for s in bw_stats), default=0.0)

            rows.append({
                "topology": os.path.basename(vjson),
                "n_vnf": n_vnf,
                "n_policies": len(policies),
                "avg_chain_len": round(avg_chain_len(policies), 2),
                "scenario": scenario,
                "mode": mode_tag,
                "n_requests": len(requests),
                "avg_steps_per_req": round(sum(len(r.steps) for r in requests) / max(1, len(requests)), 2),
                "cpu_overload_frac_mean": round(mean_cpu_ovl, 4),
                "bw_overload_frac_mean": round(mean_bw_ovl, 4),
                "cpu_intensity_max": round(max_cpu, 3),
                "bw_intensity_max": round(max_bw, 3),
            })
            print(f"[OK] {tag:<8} | {scenario:<16} | mode={mode_tag:<6} "
                 f"-> {out} ({len(requests)} requests, {rows[-1]['avg_steps_per_req']} bước/req)")

    summary_path = os.path.join(args.outdir, f"experiment_summary_{mode_tag}.csv")
    if rows:
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"\n[OK] Tổng hợp {len(rows)} dòng -> {summary_path}")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(
        description="Fourier workload generator/analyzer tối ưu cho DRL")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="Liệt kê kịch bản có sẵn")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("generate", help="Sinh workload CSV từ kịch bản Fourier")
    p.add_argument("--scenario", default="drl_easy")
    p.add_argument("--horizon", type=float, default=1000.0, help="Thời gian mô phỏng (s)")
    p.add_argument("--dt", type=float, default=0.02, help="Bước kiểm chứng (s)")
    p.add_argument("--t-peak", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/generated/workload200.csv")
    p.add_argument("--virtual-json", default="sdn-example-virtual.json")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--load-intensity", type=float, default=1.5)
    p.add_argument("--max-overload", type=float, default=4, help="Giới hạn tải tối đa (mặc định: 1.3 = 130 %% )")
    p.add_argument("--direct-sfc", action="store_true",
                   help="Sinh request 2 chặng (VM nguồn -> VM đích) thay vì đi qua "
                        "từng VNF trong SFC; việc route qua VNF do tầng SDN/NFV xử lý.")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("all", help="Sinh tất cả kịch bản")
    p.add_argument("--horizon", type=float, default=1000.0)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--t-peak", type=float, default=None)
    p.add_argument("--outdir", default="data/generated")
    p.add_argument("--virtual-json", default="sdn-example-virtual.json")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--load-intensity", type=float, default=1.0)
    p.add_argument("--max-overload", type=float, default=1.3)
    p.add_argument("--direct-sfc", action="store_true",
                   help="Sinh request 2 chặng (VM nguồn -> VM đích) thay vì đi qua "
                        "từng VNF trong SFC.")
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("analyze", help="Phân tích cường độ tải MIPS/BW")
    p.add_argument("csv")
    p.add_argument("--window", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--virtual-json", default="sdn-example-virtual.json")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--outdir", default="report")
    p.add_argument("--json-out", default=None)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("experiment", help="Sinh cấu hình thực nghiệm cho nhiều topology (so sánh theo số VNF)")
    p.add_argument("--virtual-jsons", nargs="+", required=True,
                   help="Danh sách file virtual.json, mỗi file 1 ngữ cảnh thực nghiệm (VD: 1_vnf_thoi.json 5_vnf_thoi.json ...)")
    p.add_argument("--scenarios", nargs="+", default=["drl_easy", "drl_medium", "drl_hard"],
                   help="Danh sách kịch bản áp dụng cho mỗi topology")
    p.add_argument("--horizon", type=float, default=500.0)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--t-peak", type=float, default=None)
    p.add_argument("--outdir", default="experiments")
    p.add_argument("--load-intensity", type=float, default=1.0)
    p.add_argument("--max-overload", type=float, default=1.3)
    p.add_argument("--direct-sfc", action="store_true",
                   help="Sinh request 2 chặng (nguồn->đích) thay vì đi qua từng VNF")
    p.add_argument("--window", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=1.0)
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("plot", help="Vẽ biểu đồ cường độ tải")
    p.add_argument("csv")
    p.add_argument("--window", type=float, default=0.5)
    p.add_argument("--virtual-json", default="sdn-example-virtual.json")
    p.add_argument("--outdir", default="report")
    p.set_defaults(func=cmd_plot)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
