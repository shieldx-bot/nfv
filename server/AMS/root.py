#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
SFC Migration API  -  MỘT FILE DUY NHẤT (thuật toán + FastAPI)
Endpoint: POST /predict   (khớp callPredictApi trong Java)
Nguồn logic: Feng et al., "An Aggressive Migration Strategy for Service
Function Chaining in the Core Cloud", IEEE TNSM 20(2), 2023.

CHẠY:
    pip install fastapi uvicorn
    uvicorn sfc_all_in_one:app --host 127.0.0.1 --port 8000
    # hoặc:  python sfc_all_in_one.py
    # thử nhanh không cần server:  python sfc_all_in_one.py --demo [--strategy eq13]

BIẾN MÔI TRƯỜNG (tuỳ chọn):
    SFC_STRATEGY aggressive|eq13 (mặc định aggressive) | SFC_TOP_K (mặc định 3)
    SFC_STRICT_BW 1|0 (mặc định 1: Constraint (9) "RB < B")
    SFC_ENFORCE_RAM 1|0 (mặc định 1: ngoài bài báo)

CẤU TRÚC FILE:
    Phần A  Công thức lõi của bài báo: SFCRequest, path_links, Eq.10, Len, Eq.11
    Phần B  Adapter: hosts + vnf_request -> ứng viên -> xếp hạng -> response
    Phần C  FastAPI: schema vào/ra, /predict, /health

BẢNG ÁNH XẠ bài báo <-> input (phần có nhãn SUY DIỄN là do người điều chỉnh, không
phải của tác giả bài báo):
 Bài báo                              | Adapter dùng
 -------------------------------------|--------------------------------------
 N_V (VNF-enabled nodes)              | hosts[]                        (giữ)
 C_i  (CPU còn lại)                   | cpu_free                       (giữ)
 c_r  (CPU yêu cầu của VNF)           | vnf_request.cpu_req            (giữ)
 b_r  (băng thông yêu cầu)            | vnf_request.bw_req             (giữ)
 B_ij (băng thông còn lại của path)   | path_bottleneck_bw; nếu <=0 thì bw_free (SUY DIỄN)
 tau_r (yêu cầu độ trễ)               | vnf_request.latency_req        (giữ)
 sum tau_(i,j) trên P_r               | host.latency                   (SUY DIỄN)
 Len(P_r^o, P_r^m)                    | host.hops                      (SUY DIỄN)
 t'_r - t_r (cửa sổ di trú, Eq.11)    | vnf_request.deadline           (SUY DIỄN)
 h_i(pi) (Constraint 1)               | = 1 với mọi host (Sec. V-A)
 Constraint (3),(5), Step 1 (Y_r),    | KHÔNG áp dụng: request chỉ có 1 VNF
 Procedure RR, stable section         |
 ram_req / ram_free                   | ngoài bài báo (cờ ENFORCE_RAM)
 failure_rate, queue_length,          | KHÔNG dùng; vẫn nhận vào để không lỗi
 expected_wait_time, timeout_rate,    | format
 active_vnf_count, predicted_util,    |
 energy_efficiency, fragmentation     |
=============================================================================
"""

import argparse
import json
import math
import os
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator


# =============================================================================
# PHẦN A - CÔNG THỨC LÕI CỦA BÀI BÁO (Feng et al., 2023)
# =============================================================================

# =============================================================================
# [Sec. III-B] SFC REQUEST  r = (s_r, d_r, F_r, tau_r, c_r, b_r)
#   Ngoài ra lưu lời giải hiện hành: M_r^o (VNF placement), P_r^o (path)
# =============================================================================
class SFCRequest:
    def __init__(self, rid, s, d, F, tau_req, c, b, M_o, P_o, dur=1.0):
        self.rid = rid
        self.s_r = s                   # source
        self.d_r = d                   # destination
        self.F_r = list(F)             # F_r = [pi_1^r, ..., pi_{L_r}^r]  (thứ tự cố định)
        self.tau_r = tau_req           # yêu cầu độ trễ
        self.c_r = c                   # CPU cho MỖI VNF (Sec. III-C: các VNF cùng c_r)
        self.b_r = b                   # băng thông yêu cầu
        self.M_o = list(M_o)           # M_r^o : node đặt VNF thứ m (theo thứ tự F_r)
        self.P_o = list(P_o)           # P_r^o : đường truyền gốc (danh sách node, s_r ... d_r)
        self.M_m = []                  # M_r^m : sau di trú
        self.P_m = []                  # P_r^m : sau di trú
        # [Eq.11] cửa sổ di trú [t_r, t'_r], u_r(t) = b_r (Sec. III-C). Coi u_r(t)=b_r hằng số
        # => ∫ u_r(t) dt = b_r * (t'_r - t_r). Hardcode độ dài cửa sổ = dur.
        self.t_start = 0.0
        self.t_end = dur

    @property
    def L_r(self):
        return len(self.F_r)           # L_r = |F_r|


# =============================================================================
# Tiện ích: chuyển path (list node) <-> tập link có hướng
# =============================================================================
def path_links(path):
    """Các cung (i,j) dọc theo path = [n0, n1, ..., nk]."""
    return list(zip(path[:-1], path[1:]))


# =============================================================================
# [Eq.(10)]  sigma_G
# Bài báo (bản PDF):
#   sigma_G = sqrt( 1/NUM(N_V) * Σ_{i∈N_V} (RC(i) - mean_RC)^2
#                 + 1/NUM(E)   * Σ_{(i,j)∈E} (RB(i,j) - mean_RB)^2 )
# Lưu ý: cấu trúc công thức trong PDF là CĂN của TỔNG hai phương sai (node + link).
# Ở đây cài đúng như vậy. Có cờ separate=True nếu muốn tách 2 std riêng.
# =============================================================================
def sigma_G(RC, RB, N_V, E, separate=False):
    # \bar{RC}: trung bình tài nguyên đã dùng trên N_V
    mean_RC = sum(RC[i] for i in N_V) / len(N_V)
    # \bar{RB}: trung bình băng thông đã dùng trên E
    mean_RB = sum(RB[e] for e in E) / len(E)

    var_C = sum((RC[i] - mean_RC) ** 2 for i in N_V) / len(N_V)   # (1/NUM(N_V)) Σ (...)^2
    var_B = sum((RB[e] - mean_RB) ** 2 for e in E) / len(E)       # (1/NUM(E))   Σ (...)^2
    if separate:
        return math.sqrt(var_C), math.sqrt(var_B)
    return math.sqrt(var_C + var_B)                               # Eq.(10) như in trong PDF


# =============================================================================
# [Eq.(11)] o_r = ∫_{t_r}^{t'_r} Len(P_r^o, P_r^m) * b_r dt
#           (u_r(t) được thay bằng b_r theo Sec. III-C)
# [Eq.(12)] O_G = Σ_{r ∈ SQ} o_r
#
# Len(P_r^o, P_r^m): "how many NEW virtual links of unprocessed packets of r
# should be transmitted after migration". Ví dụ Fig.1:
#   P_2^o = (S1→V1→V2→V4→S5), P_2^m = (S1→V1→V3→S4→V4→S5) => Len = 4,
#   vì SAU node V1 (điểm rẽ nhánh cuối cùng chung tiền tố) các link bắt đầu đổi.
#   -> Len = số link của P^m tính từ node phân kỳ đầu tiên đến hết (=|P^m| - độ dài tiền tố chung).
#   Check: P^m có 5 link; tiền tố chung S1→V1 = 1 link  => 5 - 1 = 4  ✔
# =============================================================================
def Len(P_o, P_m):
    common = 0
    for a, b in zip(P_o, P_m):                # đếm số node chung ở đầu path
        if a == b:
            common += 1
        else:
            break
    common_links = max(common - 1, 0)          # số link chung = số node chung - 1
    return len(path_links(P_m)) - common_links  # số link mới cần truyền sau điểm phân kỳ


def migration_cost_r(r):
    """[Eq.11] o_r = ∫ Len(.) * b_r dt = Len * b_r * (t'_r - t_r)  (u_r(t)=b_r hằng)."""
    return Len(r.P_o, r.P_m) * r.b_r * (r.t_end - r.t_start)


def migration_cost_total(SQ):
    """[Eq.12] O_G = Σ_{r∈SQ} o_r."""
    return sum(migration_cost_r(r) for r in SQ)



# =============================================================================
# PHẦN B - ADAPTER: hosts + vnf_request -> response
# =============================================================================

# =============================================================================
# CẤU HÌNH
# =============================================================================
STRATEGY = "aggressive"   # "aggressive": xếp hạng theo Alg.2 line 6 (CPU còn nhiều nhất)
                          # "eq13"      : xếp hạng theo argmin  sigma_G + O_G   (Eq.13)
ENFORCE_RAM = True        # ngoài bài báo (bài coi RAM/storage là "sufficient", Sec. III-A)
STRICT_BW = True          # True: đúng Constraint (9) nguyên văn "RB < B"
                          #       (=> băng thông còn lại sau đặt phải > 0)
TOP_K = 3                 # Java đọc tối đa 3 node: bestNodeId, bestNodeId2, bestNodeId3


# =============================================================================
# Bước 0: chuẩn hoá 1 host (giống cách Java đã chuẩn hoá trước khi gửi)
# =============================================================================
def _num(d: Dict[str, Any], key: str, default: float = 0.0,
         nonfinite: float = 0.0) -> float:
    """Đọc số; giá trị không đọc được -> default; NaN/Inf -> `nonfinite`.
    (so sánh với NaN luôn False nên nếu để lọt sẽ làm ràng buộc bị bỏ qua âm thầm)"""
    v = d.get(key, default)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else nonfinite


def _normalize_host(h: Dict[str, Any]) -> Dict[str, Any]:
    hops = int(_num(h, "hops", 0))
    path_bw = _num(h, "path_bottleneck_bw", 0.0)
    bw_free = _num(h, "bw_free", 0.0)
    return {
        "node_id": int(_num(h, "node_id", -1)),
        "cpu_free": _num(h, "cpu_free"),                          # C_i (residual)
        "ram_free": _num(h, "ram_free"),
        # B_ij hiệu dụng: bottleneck của path; nếu thiếu thì dùng bw_free (SUY DIỄN)
        "bw_eff": path_bw if path_bw > 0 else bw_free,
        "latency": _num(h, "latency", nonfinite=float("inf")),                            # ~ sum tau_(i,j)
        "hops": max(hops, 0),                                     # Java đã ép <0 -> 0
    }


# =============================================================================
# Bước 1: LỌC ỨNG VIÊN theo các ràng buộc của bài báo
#   [Constraint 1]  h_i(pi)=1                     -> luôn đúng (xem bảng ánh xạ)
#   [Constraint 2]  đúng 1 node/VNF               -> ta chọn đúng 1 node
#   [Constraint 4]  tau_r >= sum tau_(i,j)        -> latency_req >= host.latency
#   [Constraint 8]  RC(i) <= C_i                  -> cpu_free >= cpu_req
#   [Constraint 9]  RB(i,j) < B_ij                -> bw_eff > bw_req (STRICT_BW)
#   [ngoài bài]     RAM                            -> ram_free >= ram_req
# =============================================================================
def _feasible(h: Dict[str, Any], req: Dict[str, float],
              strict_bw: bool, enforce_ram: bool) -> bool:
    if h["node_id"] < 0:
        return False
    if h["latency"] > req["latency_req"]:                # Constraint (4)
        return False
    if h["cpu_free"] < req["cpu_req"]:                   # Constraint (8)
        return False
    if strict_bw:                                        # Constraint (9): RB < B
        if not (h["bw_eff"] > req["bw_req"]):
            return False
    else:
        if h["bw_eff"] < req["bw_req"]:
            return False
    if enforce_ram and h["ram_free"] < req["ram_req"]:   # mở rộng ngoài bài
        return False
    return True


# =============================================================================
# Bước 2: mục tiêu Eq.(13) cho từng ứng viên   obj_i = sigma_G' + o_r(i)
#
# sigma_G' [Eq.10]: độ lệch chuẩn phân bố tài nguyên SAU khi đặt VNF lên node i.
#   Bài dùng tài nguyên ĐÃ DÙNG RC(i), RB(i,j). Input chỉ có tài nguyên CÒN LẠI.
#   Giả định bài (Sec. V-A): mọi C_i bằng nhau, mọi B_ij bằng nhau
#   => used = const - residual  => độ lệch chuẩn của used == của residual.
#   Ta đặt  RC[j] = Cref - cpu_free_j   với Cref = max cpu_free (hằng số bất kỳ,
#   không ảnh hưởng độ lệch chuẩn). Tương tự RB.
#   Mỗi host đóng góp 1 "link logic" (path tới nó) vào tập E của Eq.10.
#   LƯU Ý ĐƠN VỊ: Eq.10 cộng phương sai CPU với phương sai băng thông; nếu hai
#   đại lượng khác thang đo (bài đặt cả hai = 10000 đơn vị) thì một vế sẽ lấn át.
#
# o_r [Eq.11]: o_r = Len(P^o, P^m) * b_r * (t'_r - t_r)
#   Dùng lại đúng hàm Len() và migration_cost_r() của bài, dựng path ảo có đúng
#   `hops` link (Len = hops). Coi là di trú toàn bộ đường đi từ nguồn (đúng tinh
#   thần chiến lược aggressive, vì không có vị trí cũ để so sánh).
# =============================================================================
def _objective_for(idx: int, hosts: List[Dict[str, Any]], req: Dict[str, float]):
    N_V = [h["node_id"] for h in hosts]
    E = [("L", h["node_id"]) for h in hosts]              # 1 link logic / host

    cpu_ref = max(h["cpu_free"] for h in hosts)
    bw_ref = max(h["bw_eff"] for h in hosts)

    RC, RB = {}, {}
    for j, h in enumerate(hosts):
        cpu_res = h["cpu_free"] - (req["cpu_req"] if j == idx else 0.0)   # C_i - c_r
        bw_res = h["bw_eff"] - (req["bw_req"] if j == idx else 0.0)       # B_ij - b_r
        RC[h["node_id"]] = cpu_ref - cpu_res              # RC(i) [Eq.6] (đã dùng)
        RB[("L", h["node_id"])] = bw_ref - bw_res         # RB(i,j) [Eq.7] (đã dùng)

    sg = sigma_G(RC, RB, N_V, E)                          # [Eq.10]

    # ---- o_r [Eq.11] bằng chính SFCRequest / Len / migration_cost_r của bài ----
    hops = hosts[idx]["hops"]
    P_o = ["SRC"]                                         # chưa có vị trí cũ
    P_m = ["SRC"] + [f"x{k}" for k in range(max(hops - 1, 0))] + \
          ([f"h{hosts[idx]['node_id']}"] if hops >= 1 else [])   # đúng `hops` link
    r = SFCRequest(rid=0, s="SRC", d="DST", F=["VNF"], tau_req=req["latency_req"],
                   c=req["cpu_req"], b=req["bw_req"],
                   M_o=[], P_o=P_o, dur=req["deadline"])         # t'_r - t_r = deadline
    r.P_m = P_m
    assert Len(P_o, P_m) == hops                          # kiểm chứng Len == hops
    o_r = migration_cost_r(r)                             # [Eq.11]

    return sg, o_r, sg + o_r                              # [Eq.13] cho 1 request


# =============================================================================
# Bước 3: xếp hạng + điểm q_values
#   "aggressive" [Alg.2 line 6]: node có CPU còn lại nhiều nhất đứng đầu.
#        q = cpu_free ; hoà -> obj thấp hơn (Eq.13) -> node_id nhỏ hơn.
#   "eq13"       [Eq.13]      : argmin (sigma_G' + o_r).  q = -(obj).
# =============================================================================
def _rank(cands: List[Dict[str, Any]], strategy: str):
    if strategy == "eq13":
        key = lambda c: (c["obj"], c["node_id"])         # obj tăng dần
        ordered = sorted(cands, key=key)
        for c in cands:
            c["q"] = -c["obj"]
    else:  # "aggressive"
        ordered = sorted(cands, key=lambda c: (-c["cpu_free"], c["obj"], c["node_id"]))
        for c in cands:
            c["q"] = c["cpu_free"]
    return ordered


# =============================================================================
# "confidence": KHÔNG phải xác suất đã hiệu chuẩn (thuật toán bài báo là tất
# định, không có mô hình xác suất). Định nghĩa ở đây: softmax của q_values đã
# chuẩn hoá z-score, lấy phần của node được chọn. Chỉ có ý nghĩa xếp hạng tương
# đối. Chỉ 1 ứng viên -> 1.0 ; không có -> 0.0.
# =============================================================================
def _confidence(ordered: List[Dict[str, Any]]) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return 1.0
    qs = [c["q"] for c in ordered]
    mu = sum(qs) / len(qs)
    sd = math.sqrt(sum((q - mu) ** 2 for q in qs) / len(qs))
    if sd == 0:
        return 1.0 / len(qs)
    z = [(q - mu) / sd for q in qs]
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return e[0] / sum(e)                                  # ordered[0] là node được chọn


# =============================================================================
# HÀM CHÍNH:  payload(dict) -> response(dict)
# =============================================================================
def predict_core(payload: Dict[str, Any], strategy: str = None, strict_bw: bool = None,
            enforce_ram: bool = None, top_k: int = None) -> Dict[str, Any]:
    """Cấu hình theo từng lời gọi; None -> dùng mặc định module. KHÔNG ghi biến toàn cục."""
    strategy = STRATEGY if strategy is None else strategy
    strict_bw = STRICT_BW if strict_bw is None else strict_bw
    enforce_ram = ENFORCE_RAM if enforce_ram is None else enforce_ram
    top_k = TOP_K if top_k is None else top_k
    if strategy not in ("aggressive", "eq13"):
        raise ValueError(f"strategy không hợp lệ: {strategy!r}")
    empty = {"selected_node": -1, "confidence": 0.0, "q_values": {}, "best_nodes": []}

    hosts_raw = payload.get("hosts") or []
    v = payload.get("vnf_request") or {}
    req = {
        "cpu_req": _num(v, "cpu_req"),
        "ram_req": _num(v, "ram_req"),
        "bw_req": _num(v, "bw_req"),
        "latency_req": _num(v, "latency_req", float("inf")),
        "deadline": _num(v, "deadline", 1.0),
    }

    hosts = [_normalize_host(h) for h in hosts_raw]
    if not hosts:
        return empty
    ids = [h["node_id"] for h in hosts]
    if len(set(ids)) != len(ids):        # RC/RB được khoá theo node_id -> trùng sẽ sai âm thầm
        raise ValueError("node_id bị trùng trong hosts")

    # Bước 1: lọc ràng buộc
    feasible_idx = [i for i, h in enumerate(hosts) if _feasible(h, req, strict_bw, enforce_ram)]
    if not feasible_idx:
        return empty

    # Bước 2: tính mục tiêu Eq.(13) cho từng ứng viên (trên TOÀN BỘ hosts để
    #         sigma_G phản ánh phân bố toàn mạng, như Eq.10)
    cands = []
    for i in feasible_idx:
        sg, o_r, obj = _objective_for(i, hosts, req)
        cands.append({**hosts[i], "sigma": sg, "o_r": o_r, "obj": obj})

    # Bước 3: xếp hạng
    ordered = _rank(cands, strategy)
    best = [c["node_id"] for c in ordered[:top_k]]

    return {
        "selected_node": best[0],
        "confidence": round(_confidence(ordered), 6),
        "q_values": {str(c["node_id"]): round(float(c["q"]), 6) for c in ordered},
        "best_nodes": best,
    }



# =============================================================================
# PHẦN C - FASTAPI
# =============================================================================

# =============================================================================
# Cấu hình từ biến môi trường (ghi đè mặc định của Phần B)
# =============================================================================
def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


DEFAULT_STRATEGY = os.getenv("SFC_STRATEGY", STRATEGY)
if DEFAULT_STRATEGY not in ("aggressive", "eq13"):
    raise RuntimeError(f"SFC_STRATEGY không hợp lệ: {DEFAULT_STRATEGY!r}")
DEFAULT_STRICT_BW = _env_bool("SFC_STRICT_BW", STRICT_BW)
DEFAULT_ENFORCE_RAM = _env_bool("SFC_ENFORCE_RAM", ENFORCE_RAM)
DEFAULT_TOP_K = int(os.getenv("SFC_TOP_K", str(TOP_K)))
if DEFAULT_TOP_K < 1:
    raise RuntimeError("SFC_TOP_K phải >= 1")


# =============================================================================
# SCHEMA VÀO  (đúng 15 trường host + 7 trường vnf_request như Java gửi)
#   - node_id bắt buộc; các số đo còn lại có mặc định 0.0 để không vỡ nếu client
#     bỏ sót trường (Java luôn gửi đủ).
#   - Trường lạ được chấp nhận và bỏ qua (extra="allow") để client mở rộng được.
#   - Jackson ghi NaN/Infinity thành CHUỖI "NaN"/"Infinity"; pydantic ở chế độ lax
#     sẽ đọc lại thành float. Lõi tính toán xử lý tiếp (xem _num trong core).
# =============================================================================
class HostMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    node_id: int
    cpu_free: float = 0.0
    ram_free: float = 0.0
    bw_free: float = 0.0
    failure_rate: float = 0.0
    latency: float = 0.0
    hops: float = 0.0
    queue_length: float = 0.0
    expected_wait_time: float = 0.0
    timeout_rate: float = 0.0
    active_vnf_count: float = 0.0
    predicted_util: float = 0.0
    energy_efficiency: float = 0.0
    fragmentation: float = 0.0
    path_bottleneck_bw: float = 0.0


class VnfRequest(BaseModel):
    """Các yêu cầu tài nguyên là BẮT BUỘC: nếu thiếu mà mặc định = 0 thì mọi node
    đều "khả thi" và kết quả sẽ sai một cách im lặng."""
    model_config = ConfigDict(extra="allow")

    source: int = 0
    destination: int = 0
    cpu_req: float = Field(ge=0)
    ram_req: float = Field(ge=0)
    bw_req: float = Field(ge=0)
    latency_req: float = Field(ge=0)
    deadline: float = Field(ge=0)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    hosts: List[HostMetrics]
    vnf_request: VnfRequest

    @model_validator(mode="after")
    def _unique_node_ids(self):
        ids = [h.node_id for h in self.hosts]
        if len(set(ids)) != len(ids):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"node_id bị trùng trong hosts: {dup}")
        return self


# =============================================================================
# SCHEMA RA  (đúng các khóa mà Java đọc)
#   selected_node : int   (-1 nếu không có node khả thi)
#   confidence    : float (xếp hạng tương đối, KHÔNG phải xác suất hiệu chuẩn)
#   q_values      : {"<node_id>": điểm}   cao hơn = tốt hơn
#   best_nodes    : tối đa top_k node_id, tốt nhất đứng đầu
# =============================================================================
class PredictResponse(BaseModel):
    selected_node: int
    confidence: float
    q_values: Dict[str, float]
    best_nodes: List[int]


# =============================================================================
# APP
# =============================================================================
app = FastAPI(
    title="SFC Migration /predict",
    version="1.0.0",
    description=(
        "Chọn node đặt VNF dựa trên logic di trú SFC của Feng et al. "
        "(IEEE TNSM 20(2), 2023), đã điều chỉnh cho input danh sách host."
    ),
)


@app.get("/health")
def health():
    """Kiểm tra sống + cấu hình mặc định đang dùng."""
    return {
        "status": "ok",
        "strategy": DEFAULT_STRATEGY,
        "strict_bw": DEFAULT_STRICT_BW,
        "enforce_ram": DEFAULT_ENFORCE_RAM,
        "top_k": DEFAULT_TOP_K,
    }


# `def` (không phải `async def`): hàm tính toán chạy đồng bộ, FastAPI sẽ đẩy sang
# thread pool nên không chặn event loop. An toàn đa luồng vì predict() không ghi
# biến toàn cục (cấu hình được truyền theo từng lời gọi).
@app.post("/predict", response_model=PredictResponse)
def predict(
    body: PredictRequest,
    strategy: Optional[Literal["aggressive", "eq13"]] = Query(
        None, description="Ghi đè chiến lược xếp hạng cho riêng request này."),
    top_k: Optional[int] = Query(
        None, ge=1, le=50, description="Số node trả về trong best_nodes."),
):
    try:
        return predict_core(
            body.model_dump(),
            strategy=strategy or DEFAULT_STRATEGY,
            strict_bw=DEFAULT_STRICT_BW,
            enforce_ram=DEFAULT_ENFORCE_RAM,
            top_k=top_k or DEFAULT_TOP_K,
        )
    except ValueError as e:                     # lỗi dữ liệu -> 422, không phải 500
        raise HTTPException(status_code=422, detail=str(e))




# =============================================================================
# DEMO / ENTRYPOINT
# =============================================================================
DEMO_PAYLOAD = {
    "hosts": [
        {"node_id": 0, "cpu_free": 40.0, "ram_free": 30.0, "bw_free": 100.0, "failure_rate": 0.01,
         "latency": 0.010, "hops": 2, "queue_length": 1, "expected_wait_time": 0.1, "timeout_rate": 0.0,
         "active_vnf_count": 3, "predicted_util": 0.4, "energy_efficiency": 0.8, "fragmentation": 0.1,
         "path_bottleneck_bw": 90.0},
        {"node_id": 1, "cpu_free": 80.0, "ram_free": 50.0, "bw_free": 100.0, "failure_rate": 0.02,
         "latency": 0.030, "hops": 4, "queue_length": 0, "expected_wait_time": 0.0, "timeout_rate": 0.0,
         "active_vnf_count": 1, "predicted_util": 0.2, "energy_efficiency": 0.7, "fragmentation": 0.2,
         "path_bottleneck_bw": 60.0},
        {"node_id": 2, "cpu_free": 10.0, "ram_free": 5.0, "bw_free": 50.0, "failure_rate": 0.05,
         "latency": 0.020, "hops": 1, "queue_length": 5, "expected_wait_time": 0.5, "timeout_rate": 0.1,
         "active_vnf_count": 9, "predicted_util": 0.9, "energy_efficiency": 0.5, "fragmentation": 0.4,
         "path_bottleneck_bw": 40.0},
        {"node_id": 3, "cpu_free": 60.0, "ram_free": 40.0, "bw_free": 100.0, "failure_rate": 0.01,
         "latency": 0.200, "hops": 6, "queue_length": 0, "expected_wait_time": 0.0, "timeout_rate": 0.0,
         "active_vnf_count": 2, "predicted_util": 0.3, "energy_efficiency": 0.9, "fragmentation": 0.1,
         "path_bottleneck_bw": 80.0},
    ],
    "vnf_request": {"source": 0, "destination": 0, "cpu_req": 15.0, "ram_req": 10.0,
                    "bw_req": 10.0, "latency_req": 0.05, "deadline": 1.5},
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="chạy payload mẫu, không cần server")
    ap.add_argument("--file", help="đọc payload JSON từ file thay vì payload mẫu")
    ap.add_argument("--strategy", choices=["aggressive", "eq13"], default=None)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.demo or a.file:
        payload = json.load(open(a.file, encoding="utf-8")) if a.file else DEMO_PAYLOAD
        print(json.dumps(predict_core(payload, strategy=a.strategy or DEFAULT_STRATEGY),
                         indent=2, ensure_ascii=False))
    else:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=a.port)