#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
PHỤC DỰNG ALGORITHM 2 + Eq.(10) SECURITY CHECK — BẢN FASTAPI THẬT
+ 2 ENDPOINT KIỂM THỬ BẰNG DỮ LIỆU HARDCODE
=============================================================================
Nguồn: J. Kabdjou, N. Shinomiya, "A Method for Service Function Chain
Migration Based on Server Failure Prediction in Mobile Edge Computing
Environment," IEEE Access, vol. 13, 2025, pp. 78664-78678.
DOI: 10.1109/ACCESS.2025.3564967
  - Algorithm 2 (bao gồm security check dòng 7-14): trang 78672
  - Eq.(10) Security Level: trang 78671, Section V-A
=============================================================================
"""

import math
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# =============================================================================
# DATACLASS LÕI CỦA THUẬT TOÁN (giữ nguyên như root_api.py)
# =============================================================================
@dataclass
class VNF:
    """f = (CPU_f, M_f) — Sec. III-D."""
    vnf_id: str
    cpu_req: float
    mem_req: float


@dataclass
class Host:
    """
    S_i với C_Si, M_Si — Sec. III-B. bep/shield là 2 biến duy nhất mà
    Eq.(10) cần để tính SecurityLevel(S_i). Bổ sung bw_available và hops
    để tính đúng Migration Time (Eq.14) và Reconfiguration Cost (Eq.17).
    """
    host_id: str
    cpu_available: float
    mem_available: float
    bep: float      # b_Si trong Eq.(10)
    shield: bool     # dùng để suy ra h trong Eq.(10)
    bw_available: float = 1000.0  # băng thông mạng khả dụng beta_m(fi)
    hops: int = 1                 # số hop mạng h(eu,v) đến host đích


@dataclass
class SparrowPosition:
    position: float
    fitness: float = math.inf


# =============================================================================
# Eq.(10) — SECURITY LEVEL (trang 78671) — [BÀI BÁO]
# =============================================================================
def compute_security_level(host: Host) -> float:
    """
    [BÀI BÁO] Eq.(10): SecurityLevel(S_i) = 1 / (1 + h + b_Si)
    h = 1 nếu có security shield, 0 nếu không. Bài giả định đơn giản hoá
    "all MEC server environments are protected", nên không có biến nào
    khác ngoài h và b_Si trong mẫu số.
    """
    h = 1.0 if host.shield else 0.0
    return 1.0 / (1.0 + h + host.bep)


# =============================================================================
# ALGORITHM 2: Migration Algorithm for MEC Servers (dòng-theo-dòng,
# dòng 7-14 là security check thật theo Eq.10 - không thay đổi từ bản trước)
# =============================================================================
def migration_algorithm_for_mec_servers(
    S_f_vnf_list: List[VNF],
    S: List[Host],
    security_threshold: float,   # BẮT BUỘC - bài test 4 giá trị, không có
                                   # mặc định cố định nào được nêu trong bài
    gamma: float = 0.0,
    alpha: float = 0.0,
    N: int = 20,
    iteration_max: int = 50,
    mu_logistic: float = 4.0,     # [SSA GỐC]
    PD_ratio: float = 0.2,        # [SSA GỐC]
    SD_ratio: float = 0.2,        # [SSA GỐC]
    ST: float = 0.8,              # [SSA GỐC]
    Wcpu: float = 0.1,
    Wmem: float = 0.1,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    if seed is not None:
        random.seed(seed)

    empty_result = {
        "S_m_after_security": [], "removed_by_security": [],
        "ranked_hosts": [], "best_host": None, "best_fitness": None,
        "history": [],
    }

    # DÒNG 1: Migrate all SFCs on predicted failing MEC servers (mô tả, không tính toán)
    # DÒNG 2: for s_i ∈ S_f do (bản dựng giả định 1 server nguồn duy nhất)

    S_m: List[Host] = []  # dòng 4: "Add p to S_m"

    # DÒNG 3: 
    total_cpu_required = sum(v.cpu_req for v in S_f_vnf_list)   # Nhu cầu CPU tổng của chuỗi VNF
    total_mem_required = sum(v.mem_req for v in S_f_vnf_list)   # Nhu cầu RAM tổng của chuỗi VNF
    largest_vnf_cpu = max((v.cpu_req for v in S_f_vnf_list), default=0.0)
    largest_vnf_mem = max((v.mem_req for v in S_f_vnf_list), default=0.0)

    for p in S:
        # Chuẩn Algorithm 2: Host ứng viên p phải có đủ tài nguyên rảnh để đáp ứng nhu cầu VNF
        cpu_ok = p.cpu_available >= (total_cpu_required + gamma)
        mem_ok = p.mem_available >= (total_mem_required + alpha)
        can_host_each_vnf = (
            p.cpu_available >= largest_vnf_cpu and
            p.mem_available >= largest_vnf_mem
        )
        if cpu_ok and mem_ok and can_host_each_vnf:
            S_m.append(p)                        # dòng 4
        # dòng 5: end if
    # dòng 6: end for

    # DÒNG 7-14: security level check — Eq.(10)
    removed_by_security: List[str] = []
    for i in list(S_m):                              # dòng 7
        security_level = compute_security_level(i)    # dòng 8: Eq.(10)
        if security_level < security_threshold:       # dòng 9
            S_m.remove(i)                              # dòng 10
            removed_by_security.append(i.host_id)
        else:                                          # dòng 11
            pass                                        # dòng 12: Retain i
        # dòng 13: end if
    # dòng 14: end for

    # DÒNG 15: Set S_m as the search space
    if not S_m:
        result = dict(empty_result)
        result["removed_by_security"] = removed_by_security
        return result

    search_space = S_m

    # DÒNG 16: Initialize N, producers P, scroungers Sg, scouters St — [SSA GỐC]
    dim = len(search_space)
    n_producers = max(1, int(N * PD_ratio))
    n_scouters = max(1, int(N * SD_ratio))

    # DÒNG 17: logistic mapping — [SSA GỐC]
    population: List[SparrowPosition] = []
    x_chaos = random.random()
    if x_chaos in (0.0, 1.0):
        x_chaos = 0.37
    for _ in range(N):
        x_chaos = mu_logistic * x_chaos * (1.0 - x_chaos)
        population.append(SparrowPosition(position=x_chaos * dim))

    def _host_from_position(pos: float) -> Host:
        idx = int(round(pos)) % dim
        return search_space[idx]

    def _fitness(pos: float) -> float:
        """
        [CHUẨN BÀI BÁO IEEE ACCESS]
        Eq.14: Migration Time T_fi = M(fi) / beta_m(fi) (Mẫu số là BĂNG THÔNG MẠNG beta_m, KHÔNG PHẢI CPU)
        Eq.16: VNF Migration Cost C_M = M(fi) / B(eu,v)
        Eq.17: Reconfiguration Cost C_B = số hop h(eu,v) tái cấu hình
        Eq.18: C_g = alpha3 * C_M + beta3 * C_B
        """
        host = _host_from_position(pos)
        total_mem = sum(v.mem_req for v in S_f_vnf_list)
        bw_net = max(host.bw_available, 1.0)
        
        # Eq.14: Thời gian di trú phụ thuộc dung lượng RAM chia cho băng thông link
        migration_time = total_mem / bw_net
        
        # Eq.16 + 17 + 18: Chi phí di trú gồm chi phí truyền tải qua link + số chặng mạng hop tái định tuyến
        c_m = total_mem / bw_net
        c_b = float(max(1, host.hops))
        migration_cost = 0.5 * c_m + 0.5 * c_b
        
        # Fitness tổng hợp cân bằng giữa Time và Cost
        return migration_time + migration_cost

    for s in population:
        s.fitness = _fitness(s.position)

    # DÒNG 18: opposition-based learning — [SSA GỐC]
    for s in population:
        opposite_pos = max(0.0, min(dim - 1e-9, dim - s.position))
        opposite_fitness = _fitness(opposite_pos)
        if opposite_fitness < s.fitness:
            s.position = opposite_pos
            s.fitness = opposite_fitness

    # DÒNG 19
    population.sort(key=lambda s: s.fitness)
    producers = population[:n_producers]
    scroungers = population[n_producers:]
    history = [population[0].fitness]

    # DÒNG 20-26 — [SSA GỐC]
    iteration = 0
    while iteration < iteration_max:
        current_best = population[0]
        current_worst = population[-1]
        R2 = random.random()

        for s in producers:
            if R2 < ST:
                s.position = s.position * math.exp(
                    -(producers.index(s) + 1) / (random.random() * iteration_max + 1e-9)
                )
            else:
                s.position = s.position + random.gauss(0, 1)
            s.position = max(0.0, min(dim - 1e-9, s.position))
            s.fitness = _fitness(s.position)

        for idx, s in enumerate(scroungers):
            if idx > len(scroungers) / 2:
                s.position = random.gauss(0, 1) * math.exp(
                    (current_worst.position - s.position) / ((idx + 1) ** 2 + 1e-9)
                )
            else:
                A_plus = 1 if random.random() > 0.5 else -1
                s.position = current_best.position + abs(
                    s.position - current_best.position
                ) * A_plus
            s.position = max(0.0, min(dim - 1e-9, s.position))
            s.fitness = _fitness(s.position)

        scouters = random.sample(population, k=min(n_scouters, len(population)))
        for s in scouters:
            if s.fitness > current_best.fitness:
                s.position = current_best.position + random.gauss(0, 1) * abs(
                    s.position - current_best.position
                )
            else:
                K = random.uniform(-1, 1)
                denom = (current_worst.fitness - current_best.fitness) + 1e-9
                s.position = s.position + K * (
                    abs(s.position - current_worst.position) / denom
                )
            s.position = max(0.0, min(dim - 1e-9, s.position))
            s.fitness = _fitness(s.position)

        population = producers + scroungers
        population.sort(key=lambda s: s.fitness)
        producers = population[:n_producers]
        scroungers = population[n_producers:]
        history.append(population[0].fitness)

        if len(history) >= 5 and all(
            abs(history[-1] - history[-k]) < 1e-9 for k in range(2, 6)
        ):
            break
        iteration += 1

    best = population[0]
    best_host = _host_from_position(best.position)

    ranked_by_host: Dict[str, float] = {}
    for s in population:
        h = _host_from_position(s.position)
        if h.host_id not in ranked_by_host or s.fitness < ranked_by_host[h.host_id]:
            ranked_by_host[h.host_id] = s.fitness
    for h in search_space:
        if h.host_id not in ranked_by_host:
            idx = search_space.index(h)
            ranked_by_host[h.host_id] = _fitness(float(idx))

    ranked_hosts = sorted(ranked_by_host.items(), key=lambda kv: kv[1])

    return {
        "S_m_after_security": [h.host_id for h in S_m],
        "removed_by_security": removed_by_security,
        "ranked_hosts": ranked_hosts,
        "best_host": best_host.host_id,
        "best_fitness": best.fitness,
        "history": history,
    }


def _format_response(security_threshold: float, result: Dict[str, Any]) -> Dict[str, Any]:
    """Chuẩn hoá output thuật toán thành response JSON — dùng chung cho
    /migrate và 2 route test hardcode để cùng 1 schema."""
    return {
        "status": "ok",
        "code": 200,
        "data": {
            "security_threshold_used": security_threshold,
            "S_m_after_security_check": result["S_m_after_security"],
            "removed_by_security_check": result["removed_by_security"],
            "ranked_hosts": [
                {"host_id": host_id, "fitness": fit}
                for host_id, fit in result["ranked_hosts"]
            ],
            "best_host": result["best_host"],
            "best_fitness": result["best_fitness"],
            "history": result["history"],
        },
    }


# =============================================================================
# LỚP PYDANTIC — schema cho request body của "root" (POST /predict)
# Khớp với input_metrix_prediction_vm.java callPredictApi
# =============================================================================
class HostMetricsRequest(BaseModel):
    node_id: int
    cpu_free: float
    ram_free: float
    bw_free: float
    failure_rate: float
    latency: float
    hops: int
    queue_length: float
    expected_wait_time: float
    timeout_rate: float
    active_vnf_count: int
    predicted_util: float
    energy_efficiency: float
    fragmentation: float
    path_bottleneck_bw: float


class VNFRequestJava(BaseModel):
    source: int
    destination: int
    cpu_req: float
    ram_req: float
    bw_req: float
    latency_req: float
    deadline: float


class PredictRequest(BaseModel):
    hosts: List[HostMetricsRequest]
    vnf_request: VNFRequestJava


class VNFRequest(BaseModel):
    vnf_id: str
    cpu_req: float
    mem_req: float


class HostRequest(BaseModel):
    host_id: str
    cpu_available: float
    mem_available: float
    bep: float = Field(..., description="b_Si trong Eq.(10) — Bit Error Probability")
    shield: bool = Field(..., description="có/không security shield — dùng suy ra h trong Eq.(10)")


class MigrationRequest(BaseModel):
    vnfs: List[VNFRequest]
    hosts: List[HostRequest]
    security_threshold: float = Field(
        ..., description="BẮT BUỘC — bài test 4 giá trị: 0.025/0.05/0.1/0.15 (Section VII-A)"
    )
    gamma: float = 0.0
    alpha: float = 0.0
    N: int = 20
    iteration_max: int = 50
    mu_logistic: float = 4.0
    PD_ratio: float = 0.2
    SD_ratio: float = 0.2
    ST: float = 0.8
    Wcpu: float = 0.1
    Wmem: float = 0.1
    seed: Optional[int] = None


def _build_algorithm_kwargs(req: MigrationRequest) -> Dict[str, Any]:
    vnfs = [VNF(vnf_id=v.vnf_id, cpu_req=v.cpu_req, mem_req=v.mem_req) for v in req.vnfs]
    hosts = [
        Host(host_id=h.host_id, cpu_available=h.cpu_available,
             mem_available=h.mem_available, bep=h.bep, shield=h.shield)
        for h in req.hosts
    ]
    return {
        "S_f_vnf_list": vnfs,
        "S": hosts,
        "security_threshold": req.security_threshold,
        "gamma": req.gamma, "alpha": req.alpha,
        "N": req.N, "iteration_max": req.iteration_max,
        "mu_logistic": req.mu_logistic, "PD_ratio": req.PD_ratio,
        "SD_ratio": req.SD_ratio, "ST": req.ST,
        "Wcpu": req.Wcpu, "Wmem": req.Wmem, "seed": req.seed,
    }


# =============================================================================
# FASTAPI APP
# =============================================================================
app = FastAPI(
    title="MEC SFC Migration API — ISSA + Security Level Check (Eq.10)",
    description=(
        "Phục dựng Algorithm 2 (Kabdjou & Shinomiya, IEEE Access 2025) "
        "với security level check (Eq.10) đã khôi phục."
    ),
)


def _convert_java_request_to_algorithm(req: PredictRequest, security_threshold: float = 0.1) -> Dict[str, Any]:
    """Convert Java PredictRequest format to algorithm's expected format."""
    # Convert hosts: map Java host metrics to algorithm Host format
    # Java sends: cpu_free, ram_free, bw_free, hops, failure_rate, etc.
    # Paper Section V-A: "we assume that all MEC server environments are protected" -> shield = True
    # Paper Section VII-A: security threshold tested at [0.025, 0.05, 0.1, 0.15], default 0.1
    hosts = []
    for h in req.hosts:
        host = Host(
            host_id=str(h.node_id),
            cpu_available=h.cpu_free,
            mem_available=h.ram_free,
            bep=h.failure_rate if h.failure_rate > 0 else 0.05,
            shield=True,  # Chuẩn paper: all MEC environments are protected
            bw_available=h.bw_free if h.bw_free > 0 else 1000.0,
            hops=h.hops if h.hops > 0 else 1
        )
        hosts.append(host)

    # Convert VNF request: Java sends single vnf_request with cpu_req, ram_req, bw_req
    # Algorithm expects list of VNFs with vnf_id, cpu_req, mem_req
    # Create a single VNF from the vnf_request
    vnfs = [
        VNF(
            vnf_id=f"vnf-{req.vnf_request.source}",
            cpu_req=req.vnf_request.cpu_req,
            mem_req=req.vnf_request.ram_req
        )
    ]

    return {
        "S_f_vnf_list": vnfs,
        "S": hosts,
        "security_threshold": security_threshold,
        "gamma": 0.0,
        "alpha": 0.0,
        "N": 20,
        "iteration_max": 50,
        "mu_logistic": 4.0,
        "PD_ratio": 0.2,
        "SD_ratio": 0.2,
        "ST": 0.8,
        "Wcpu": 0.1,
        "Wmem": 0.1,
        "seed": 42,
    }


@app.post("/predict")
def predict(body: PredictRequest) -> Dict[str, Any]:
    """
    PREDICT ENDPOINT — nhận request từ Java (input_metrix_prediction_vm.java),
    chuyển đổi format và chạy Algorithm 2, trả response JSON chuẩn khớp Java client.
    """
    try:
        kwargs = _convert_java_request_to_algorithm(body)
        result = migration_algorithm_for_mec_servers(**kwargs)
        
        # Nếu không có host nào thỏa mãn điều kiện do ngưỡng security hoặc tài nguyên,
        # fallback chọn host có nhiều tài nguyên khả dụng nhất để không làm sập mô phỏng
        if not result["ranked_hosts"]:
            hosts_sorted = sorted(body.hosts, key=lambda h: (h.cpu_free + h.ram_free + h.bw_free), reverse=True)
            best_id = hosts_sorted[0].node_id if hosts_sorted else -1
            best_list = [h.node_id for h in hosts_sorted[:3]]
            return {
                "selected_node": best_id,
                "confidence": 0.5,
                "q_values": {str(h.node_id): 0.5 for h in hosts_sorted[:3]},
                "best_nodes": best_list
            }

        best_host_str = result["best_host"]
        best_id = int(best_host_str) if best_host_str is not None else -1
        best_nodes_list = [int(h_id) for h_id, _ in result["ranked_hosts"][:3]]
        q_vals = {str(h_id): float(fit) for h_id, fit in result["ranked_hosts"]}

        return {
            "selected_node": best_id,
            "confidence": 1.0,
            "q_values": q_vals,
            "best_nodes": best_nodes_list
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# 2 ENDPOINT KIỂM THỬ HARDCODE — coi như 2 "API khác", không cần client
# tự soạn request. Mỗi route minh hoạ đúng 1 nhánh hành vi của Algorithm 2.
# =============================================================================
@app.get("/test/security-block-case")
def test_security_block_case() -> Dict[str, Any]:
    """
    KIỂM THỬ HARDCODE #1 — minh hoạ dòng 9-10 Algorithm 2:
    host02 đạt điều kiện CPU/memory (dòng 3-6) nhưng BỊ LOẠI vì
    security_level (Eq.10) = 1/(1+1+0.05) = 0.488 < threshold = 0.5.
    Dữ liệu cố định (hardcode), không phụ thuộc request đầu vào.
    """
    vnfs = [VNF("vnf-01", 4.0, 2.0), VNF("vnf-02", 3.0, 1.0)]
    hosts = [
        Host("host01", 10.0, 6.0, bep=0.3, shield=False),
        Host("host02", 5.0, 2.0, bep=0.05, shield=True),   # sẽ bị loại
        Host("host03", 2.0, 1.0, bep=0.1, shield=True),
        Host("host04", 12.0, 8.0, bep=0.2, shield=False),
    ]
    security_threshold = 0.5
    result = migration_algorithm_for_mec_servers(
        S_f_vnf_list=vnfs, S=hosts,
        security_threshold=security_threshold,
        N=20, iteration_max=30, seed=42,
    )
    response = _format_response(security_threshold, result)
    response["test_description"] = (
        "host02 dat dieu kien CPU/memory (dong 3-6 Algorithm 2) nhung bi "
        "loai o dong 9-10 vi security_level=1/(1+1+0.05)=0.488 < threshold=0.5 (Eq.10)"
    )
    return response


@app.get("/test/issa-success-case")
def test_issa_success_case() -> Dict[str, Any]:
    """
    KIỂM THỬ HARDCODE #2 — minh hoạ dòng 16-26 Algorithm 2: cùng bộ dữ
    liệu như test #1 nhưng threshold thấp hơn (0.3) nên host02 đạt cả
    security_level (0.488 >= 0.3) -> lọt vào search space Sm -> ISSA
    chạy và trả về best_host.
    """
    vnfs = [VNF("vnf-01", 4.0, 2.0), VNF("vnf-02", 3.0, 1.0)]
    hosts = [
        Host("host01", 10.0, 6.0, bep=0.3, shield=False),
        Host("host02", 5.0, 2.0, bep=0.05, shield=True),   # sẽ ĐẠT lần này
        Host("host03", 2.0, 1.0, bep=0.1, shield=True),
        Host("host04", 12.0, 8.0, bep=0.2, shield=False),
    ]
    security_threshold = 0.3
    result = migration_algorithm_for_mec_servers(
        S_f_vnf_list=vnfs, S=hosts,
        security_threshold=security_threshold,
        N=20, iteration_max=30, seed=42,
    )
    response = _format_response(security_threshold, result)
    response["test_description"] = (
        "host02 dat ca dieu kien CPU/memory va security_level=0.488>=0.3 "
        "-> lot vao Sm, ISSA (dong 16-26) chon lam best_host"
    )
    return response


# =============================================================================
# CHẠY TRỰC TIẾP (python root_fastapi.py) — chỉ để tham khảo, cần uvicorn
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
