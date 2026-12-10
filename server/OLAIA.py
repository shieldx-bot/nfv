# router_olaia.py - Khôi phục OLAIA (Online Lazy-migration Adaptive
# Interference-aware Algorithm) làm bộ óc ra quyết định đặt VNF, thay thế
# Entropy-TOPSIS trong bản trước đó.
#
# QUAN TRỌNG: TOÀN BỘ Pydantic models (HostMetricsRequest, VNFRequestData,
# PlacementRequest, PlacementResponse) và toàn bộ route /predict, /health,
# /criteria, /weights được GIỮ NGUYÊN 100% so với router gốc (Entropy-TOPSIS
# version). Chỉ thay thế "bộ não" ra quyết định (class EntropyTOPSIS ->
# class OLAIADecisionMaker). Nhờ vậy client hiện tại (đang gọi /predict với
# đúng payload cũ) không cần đổi bất cứ dòng code nào.
#
# CƠ SỞ LÝ THUYẾT (bám sát bài báo IEEE/ACM ToN "Online Adaptive
# Interference-aware VNF Deployment and Migration for 5G Network Slice"):
#
#   1. Demand-Supply Model (Eq. 2, Section III-B):
#        alpha_n,f,t = k0 + k1*(D_cpu/c_cpu) + k2*(D_mem/c_mem)
#      alpha đại diện mức suy giảm throughput do VNF interference khi
#      nhiều VNF bị consolidate trên cùng 1 server. Vì bài báo chỉ nói
#      k0,k1,k2 được hiệu chỉnh thực nghiệm (không công bố số cụ thể), ở
#      đây dùng bộ hệ số tuyến tính bảo toàn đúng ngữ nghĩa: alpha giảm khi
#      tỷ lệ demand/supply (CPU, memory) tăng - đúng xu hướng suy giảm
#      throughput quan sát ở Fig. 3 của bài báo.
#
#   2. AIA - Adaptive Interference-aware Algorithm (Algorithm 1, Section
#      IV-A), 4 bước, áp dụng cho việc chọn 1 host cho 1 VNF request tại
#      một time-slot (đúng những gì API /predict nhận vào):
#        Step 1: ưu tiên request/host "high-yield" - Psi = throughput / resource
#        Step 2: đảm bảo response-latency constraint (Tr) được thoả
#        Step 3: thích ứng QoS bằng cách phân bổ Edge vs Core cloud dựa
#                trên trọng số lg(Tr)/W (request nhạy latency -> ưu tiên
#                Edge; request "khoẻ" hơn -> ưu tiên Core)
#        Step 4: giảm thiểu VNF interference bằng cách tránh consolidation
#                khi có thể (dùng active_vnf_count, fragmentation,
#                predicted_util làm proxy)
#
#   3. OLAIA - Online Lazy-migration (Algorithm 2, Section IV-B): duy trì
#      trạng thái online xuyên suốt nhiều time-slot (accumulated reward,
#      accumulated non-migration cost Mnon, tần suất di trú eta) để về sau
#      quyết định có nên di trú VNF đã đặt hay không. Vì endpoint /predict
#      hiện tại chỉ có nhiệm vụ ĐẶT một VNF request mới (không có endpoint
#      /migrate riêng), phần OLAIA được tích hợp dưới dạng: (a) trạng thái
#      xuyên-request được giữ trong instance của OLAIADecisionMaker, và
#      (b) một khuyến nghị "migration_recommended_for_future_slot" được trả
#      về trong decision_metrics (Dict[str, Any] - không phá vỡ schema) để
#      hệ thống bên ngoài có thể tự quyết định kích hoạt di trú.
#
# Định dạng input/output (PlacementRequest / PlacementResponse) không đổi.

import numpy as np
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
import logging
from datetime import datetime
import os

# ============================================================
# 1. Cấu hình logging
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================
# 2. Pydantic models - GIỮ NGUYÊN 100% so với router gốc
# ============================================================
class HostMetricsRequest(BaseModel):
    node_id: int
    cpu_free: float = Field(..., ge=0, le=100)
    ram_free: float = Field(..., ge=0, le=100)
    bw_free: float = Field(..., ge=0, le=100)
    failure_rate: float = Field(..., ge=0, le=1)
    latency: float = Field(..., ge=0)
    hops: int = Field(..., ge=1)
    queue_length: int = Field(..., ge=0)
    expected_wait_time: float = Field(..., ge=0)
    timeout_rate: float = Field(..., ge=0, le=0.2)
    active_vnf_count: int = Field(..., ge=0)
    predicted_util: float = Field(..., ge=0, le=1)
    energy_efficiency: float = Field(..., ge=0, le=1)
    fragmentation: float = Field(..., ge=0, le=1)
    path_bottleneck_bw: float = Field(..., ge=0)

class VNFRequestData(BaseModel):
    request_id: Optional[int] = None
    source: int
    destination: int
    cpu_req: float = Field(..., ge=0)
    ram_req: float = Field(..., ge=0)
    bw_req: float = Field(..., ge=0)
    latency_req: float = Field(..., ge=0)
    vnf_type: str = "Firewall"
    deadline: float = Field(..., ge=0)
    user_id: Optional[str] = None

class PlacementRequest(BaseModel):
    hosts: List[HostMetricsRequest]
    vnf_request: VNFRequestData
    topology: Optional[Dict[str, List[int]]] = None
    timestamp: Optional[str] = None

class PlacementResponse(BaseModel):
    selected_node: int
    confidence: float
    entropy_weights: Dict[str, float]
    effective_weights: Dict[str, float]
    topsis_scores: Dict[str, float]
    ranking: List[int]
    best_nodes: List[int]
    timestamp_processed: str
    model_version: str
    decision_metrics: Dict[str, Any]

# ============================================================
# 3. OLAIA Decision Maker (thay thế EntropyTOPSIS)
# ============================================================
class OLAIADecisionMaker:
    """Adaptive Interference-aware Algorithm (AIA) làm core function, chạy
    online qua nhiều time-slot theo tinh thần OLAIA (lazy-migration).

    Interface `decide(hosts, vnf_request) -> Dict[str, Any]` được giữ y hệt
    EntropyTOPSIS.decide() để route /predict không cần sửa gì.
    """

    # ---- Hệ số demand-supply model (Eq. 2) ----
    K0 = 1.0
    K1 = -0.5   # phạt theo tỷ lệ CPU demand/supply (nhiều consolidation hơn)
    K2 = -0.3   # phạt theo tỷ lệ memory demand/supply

    # W: latency bound để chuẩn hoá trọng số lg(Tr)/W (Step 3 - AIA)
    LATENCY_BOUND_W = 10.0

    # beta: cân bằng throughput vs "chi phí di trú tiềm ẩn" (Eq. 14)
    BETA_MIGRATION = 0.35

    # eta: điều khiển tần suất lazy-migration (Section IV-B, OLAIA)
    ETA_MIGRATION_FREQ = 1.3

    def __init__(self):
        # Trọng số hiển thị (giữ format Dict[str,float] cho entropy_weights/
        # effective_weights) - đại diện đóng góp của từng thành phần AIA.
        self.criteria = {
            "yield_throughput_per_resource": {"type": "benefit", "weight": None},
            "edge_core_qos_alignment": {"type": "benefit", "weight": None},
            "vnf_interference_alpha": {"type": "benefit", "weight": None},
            "lazy_migration_risk": {"type": "cost", "weight": None},
        }
        self.weight_bias = {
            "yield_throughput_per_resource": 0.45,
            "edge_core_qos_alignment": 0.35,
            "vnf_interference_alpha": 0.00,  # đã gộp trực tiếp vào yield
            "lazy_migration_risk": 0.20,
        }

        # ---- Trạng thái online xuyên time-slot (tinh thần OLAIA) ----
        self.time_slot = 0
        self.total_reward = 0.0
        self.total_non_migration_cost = 0.0
        self.total_migration_cost = 0.0
        self.last_migration_slot = 0

    # ---------- Eq. (2): Demand-Supply interference ratio ----------
    def _demand_supply_ratio(self, host: HostMetricsRequest,
                              vnf: VNFRequestData) -> float:
        used_cpu_pct = max(0.0, 100.0 - host.cpu_free)
        used_ram_pct = max(0.0, 100.0 - host.ram_free)
        d_cpu = used_cpu_pct + vnf.cpu_req
        d_mem = used_ram_pct + vnf.ram_req
        c_cpu, c_mem = 100.0, 100.0
        alpha = self.K0 + self.K1 * (d_cpu / c_cpu) + self.K2 * (d_mem / c_mem)
        return float(np.clip(alpha, 1e-3, 1.0))

    # ---------- AIA Step 1: yield Psi_r (Eq. 16) ----------
    def _yield_score(self, host: HostMetricsRequest,
                      vnf: VNFRequestData, alpha: float):
        target_bw = vnf.bw_req if vnf.bw_req > 0 else host.bw_free
        achievable_bw = min(host.bw_free, target_bw)
        projected_throughput = achievable_bw * alpha
        resource_cost = max(vnf.cpu_req + vnf.ram_req, 1e-6)
        return projected_throughput / resource_cost, projected_throughput

    # ---------- Suy luận Edge (Ne) / Core (Nc) từ hops & latency ----------
    def _classify_tier(self, host: HostMetricsRequest,
                        hosts: List[HostMetricsRequest]) -> str:
        med_hops = float(np.median([h.hops for h in hosts]))
        med_latency = float(np.median([h.latency for h in hosts]))
        if host.hops <= med_hops and host.latency <= med_latency:
            return "edge"
        return "core"

    # ---------- AIA Step 3: adaptive Edge/Core weighting ----------
    def _edge_core_alignment(self, vnf: VNFRequestData, tier: str) -> float:
        Tr = max(vnf.deadline, vnf.latency_req, 1e-3)
        w_core = float(np.clip(np.log10(Tr + 1.0) / self.LATENCY_BOUND_W, 0.0, 1.0))
        w_edge = 1.0 - w_core
        return w_edge if tier == "edge" else w_core

    # ---------- AIA Step 4 / OLAIA proxy: nguy cơ consolidation & di trú ----------
    def _migration_risk(self, host: HostMetricsRequest) -> float:
        active_vnf_norm = min(host.active_vnf_count / 15.0, 1.0)
        risk = (
            0.35 * host.predicted_util +
            0.25 * host.fragmentation +
            0.25 * active_vnf_norm +
            0.15 * (host.timeout_rate / 0.2)
        )
        return float(np.clip(risk, 0.0, 1.0))

    # ---------- AIA Step 2: lọc host thoả resource + response latency ----------
    def get_valid_hosts(self, hosts: List[HostMetricsRequest],
                         vnf_request: VNFRequestData) -> List[int]:
        valid_indices = []
        for i, host in enumerate(hosts):
            resource_ok = (
                host.cpu_free >= vnf_request.cpu_req and
                host.ram_free >= vnf_request.ram_req and
                host.bw_free >= vnf_request.bw_req
            )
            # Eq. (11)/(12): response latency không được vượt Tr
            latency_ok = host.latency <= max(vnf_request.latency_req, vnf_request.deadline)
            if resource_ok and latency_ok:
                valid_indices.append(i)
        # Nếu ràng buộc latency loại hết host (mạng quá xa), nới về chỉ
        # xét ràng buộc resource để tránh reject toàn bộ (fallback thực dụng).
        if not valid_indices:
            valid_indices = [
                i for i, host in enumerate(hosts)
                if host.cpu_free >= vnf_request.cpu_req and
                   host.ram_free >= vnf_request.ram_req and
                   host.bw_free >= vnf_request.bw_req
            ]
        return valid_indices

    def decide(self, hosts: List[HostMetricsRequest],
               vnf_request: VNFRequestData) -> Dict[str, Any]:
        """Ra quyết định chọn host tối ưu bằng AIA (core function của OLAIA)."""
        self.time_slot += 1

        # Sort hosts theo node_id để đảm bảo thứ tự nhất quán
        hosts_sorted = sorted(hosts, key=lambda h: h.node_id)

        # Lọc valid hosts (AIA Step 2)
        valid_indices = self.get_valid_hosts(hosts_sorted, vnf_request)

        if len(valid_indices) == 0:
            logger.warning("OLAIA: khong host nao du tai nguyen -> request bi tu choi tam thoi (yr=0).")
            self.total_non_migration_cost += vnf_request.bw_req
            host_scores = [h.cpu_free + h.ram_free + h.bw_free for h in hosts_sorted]
            selected_idx = int(np.argmax(host_scores))
            return {
                "selected_node": hosts_sorted[selected_idx].node_id,
                "confidence": 0.0,
                "entropy_weights": {},
                "effective_weights": {},
                "topsis_scores": {},
                "ranking": [h.node_id for h in hosts_sorted],
                "best_nodes": [h.node_id for h in hosts_sorted][:3],
                "decision_metrics": {
                    "algorithm": "OLAIA(AIA-core)",
                    "time_slot": self.time_slot,
                    "valid_hosts_count": 0,
                    "total_hosts_count": len(hosts_sorted),
                    "request_rejected": True,
                    "accumulated_non_migration_cost": self.total_non_migration_cost
                }
            }

        valid_hosts = [hosts_sorted[i] for i in valid_indices]

        alphas, yields_raw, throughputs, tiers, alignments, risks = [], [], [], [], [], []
        for h in valid_hosts:
            alpha = self._demand_supply_ratio(h, vnf_request)
            psi, thr = self._yield_score(h, vnf_request, alpha)
            tier = self._classify_tier(h, hosts_sorted)
            align = self._edge_core_alignment(vnf_request, tier)
            risk = self._migration_risk(h)

            alphas.append(alpha)
            yields_raw.append(psi)
            throughputs.append(thr)
            tiers.append(tier)
            alignments.append(align)
            risks.append(risk)

        alphas = np.array(alphas)
        yields_raw = np.array(yields_raw)
        throughputs = np.array(throughputs)
        alignments = np.array(alignments)
        risks = np.array(risks)

        # Chuẩn hoá yield về [0,1] để tổ hợp cùng thang với alignment/risk
        y_max = yields_raw.max() if yields_raw.max() > 0 else 1.0
        yields_norm = yields_raw / y_max

        # Reward tổng hợp AIA/OLAIA: throughput_yield * QoS_alignment
        # * (1 - beta * migration_risk)  <=>  tinh thần Eq.14 (reward =
        # throughput - beta * cost), với migration_risk là proxy cho chi
        # phí/khả năng phải di trú trong tương lai do consolidation.
        composite_scores = (
            yields_norm * alignments * (1.0 - self.BETA_MIGRATION * risks)
        )

        best_local_idx = int(np.argmax(composite_scores))
        selected_global_idx = valid_indices[best_local_idx]
        selected_host = hosts_sorted[selected_global_idx]

        # Confidence: softmax có nhiệt độ, giữ đúng kiểu float [0,1]
        scores_shift = composite_scores - composite_scores.max()
        exp_scores = np.exp(scores_shift * 5.0)
        probs = exp_scores / exp_scores.sum()
        confidence = float(np.clip(probs[best_local_idx] * 1.5, 0.0, 1.0))

        # Ranking (host valid trước, sắp theo score giảm dần; host invalid sau)
        ranking_indices = np.argsort(composite_scores)[::-1]
        ranking = [valid_hosts[i].node_id for i in ranking_indices]
        invalid_indices = [i for i in range(len(hosts_sorted)) if i not in valid_indices]
        ranking.extend([hosts_sorted[i].node_id for i in invalid_indices])

        # entropy_weights / effective_weights: tái dùng đúng field cũ để giữ
        # nguyên format response, nội dung giờ là trọng số các thành phần AIA.
        entropy_weights_dict = {k: float(v) for k, v in self.weight_bias.items()}
        effective_weights_dict = dict(entropy_weights_dict)  # AIA không hiệu chỉnh online

        topsis_scores_dict = {}
        for i, idx in enumerate(valid_indices):
            node_id = hosts_sorted[idx].node_id
            topsis_scores_dict[f"node_{node_id}"] = float(composite_scores[i])
        for idx in invalid_indices:
            node_id = hosts_sorted[idx].node_id
            topsis_scores_dict[f"node_{node_id}"] = 0.0

        selected_alpha = float(alphas[best_local_idx])
        selected_tier = tiers[best_local_idx]
        selected_risk = float(risks[best_local_idx])
        selected_throughput = float(throughputs[best_local_idx])

        # Cập nhật reward tích luỹ (Eq. 14: throughput - beta * cost)
        reward = selected_throughput - self.BETA_MIGRATION * selected_risk * selected_throughput
        self.total_reward += reward

        # --- OLAIA lazy-migration judgment (Algorithm 2, Line 16) ---
        # M_f_n1,n2,t <= (1/eta) * sum(Mnon_t*) : chỉ khuyến nghị di trú khi
        # non-migration cost tích luỹ đủ lớn so với chi phí di trú ước tính,
        # và khi host được chọn có rủi ro consolidation cao.
        migration_recommended = False
        estimated_migration_cost = None
        if selected_risk > 0.6:
            non_mig_budget = self.total_non_migration_cost / max(self.ETA_MIGRATION_FREQ, 1e-6)
            estimated_migration_cost = selected_risk * vnf_request.bw_req
            migration_recommended = estimated_migration_cost <= non_mig_budget
            if migration_recommended:
                self.total_migration_cost += estimated_migration_cost
                self.last_migration_slot = self.time_slot

        decision_metrics = {
            "algorithm": "OLAIA(AIA-core)",
            "time_slot": self.time_slot,
            "valid_hosts_count": len(valid_indices),
            "total_hosts_count": len(hosts_sorted),
            "best_score": float(composite_scores[best_local_idx]),
            "selected_host_metrics": {
                "node_id": selected_host.node_id,
                "tier": selected_tier,
                "vnf_interference_alpha": selected_alpha,
                "projected_throughput": selected_throughput,
                "lazy_migration_risk": selected_risk,
                "cpu_free": selected_host.cpu_free,
                "ram_free": selected_host.ram_free,
                "bw_free": selected_host.bw_free,
                "utilization_after": (
                    (selected_host.cpu_free - vnf_request.cpu_req) +
                    (selected_host.ram_free - vnf_request.ram_req)
                ) / 200.0
            },
            "olaia_state": {
                "accumulated_reward": float(self.total_reward),
                "accumulated_non_migration_cost": float(self.total_non_migration_cost),
                "accumulated_migration_cost": float(self.total_migration_cost),
                "migration_frequency_eta": self.ETA_MIGRATION_FREQ,
                "last_migration_slot": self.last_migration_slot,
                "estimated_migration_cost_if_triggered": estimated_migration_cost,
                "migration_recommended_for_future_slot": migration_recommended
            }
        }

        logger.info(
            f"[OLAIA] slot={self.time_slot} selected_node={selected_host.node_id} "
            f"tier={selected_tier} alpha={selected_alpha:.3f} "
            f"score={composite_scores[best_local_idx]:.4f} confidence={confidence:.4f} "
            f"valid_hosts={len(valid_indices)}/{len(hosts_sorted)}"
        )

        return {
            "selected_node": selected_host.node_id,
            "confidence": confidence,
            "entropy_weights": entropy_weights_dict,
            "effective_weights": effective_weights_dict,
            "topsis_scores": topsis_scores_dict,
            "ranking": ranking,
            "best_nodes": ranking[:3],
            "decision_metrics": decision_metrics
        }

# ============================================================
# 4. FastAPI app - route giữ NGUYÊN so với bản Entropy-TOPSIS
# ============================================================
app = FastAPI(title="VNF Placement API - OLAIA (Online Lazy-migration Adaptive Interference-aware Algorithm)")
decision_maker = OLAIADecisionMaker()

@app.on_event("startup")
async def startup_event():
    logger.info("OLAIA Decision Maker initialized")
    logger.info(f"Criteria: {list(decision_maker.criteria.keys())}")
    logger.info(f"Weight bias: {decision_maker.weight_bias}")
    logger.info("API Server ready")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_type": "OLAIA(AIA-core)",
        "criteria": list(decision_maker.criteria.keys()),
        "num_criteria": len(decision_maker.criteria)
    }

@app.post("/predict", response_model=PlacementResponse)
async def predict(request: PlacementRequest):
    try:
        result = decision_maker.decide(request.hosts, request.vnf_request)

        print(result)

        return PlacementResponse(
            selected_node=result["selected_node"],
            confidence=result["confidence"],
            entropy_weights=result["entropy_weights"],
            effective_weights=result["effective_weights"],
            topsis_scores=result["topsis_scores"],
            ranking=result["ranking"],
            best_nodes=result.get("best_nodes", []),
            timestamp_processed=datetime.now().isoformat(),
            model_version="OLAIA_v1",
            decision_metrics=result["decision_metrics"]
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/criteria")
async def get_criteria():
    """Trả về thông tin về các tiêu chí đánh giá"""
    return {
        "criteria": decision_maker.criteria,
        "weight_bias": decision_maker.weight_bias,
        "explanation": {
            "benefit": "Giá trị cao hơn là tốt hơn",
            "cost": "Giá trị thấp hơn là tốt hơn"
        }
    }

@app.get("/weights")
async def get_weights():
    """Trả về bias trọng số hiện đang áp dụng."""
    return {
        "weight_bias": decision_maker.weight_bias,
        "criteria": list(decision_maker.criteria.keys())
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
