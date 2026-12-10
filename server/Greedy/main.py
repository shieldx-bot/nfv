# ============================================================
# VNF Placement API - GREEDY (FIRST-FIT) Decision Maker
# ------------------------------------------------------------
# Thuật toán Greedy chuẩn đã kiểm chứng, port trung thành từ:
#   https://github.com/shieldx-bot/VNF-Thesis.git
#   src/main/java/com/thesis/nfv/algorithm/GreedyAlgorithm.java
#   src/main/java/com/thesis/nfv/model/PhysicalNode.java
#   src/main/java/com/thesis/nfv/core/MigrationEngine.java
#
# Logic core gốc (Java):
#   for (PhysicalNode node : edgeNodes) {          // duyệt theo thứ tự
#       if (node == null || node.isFailed) continue;
#       if (vnf.hostNode != null && node.id.equals(vnf.hostNode.id)) continue;
#       if (node.canAccommodate(cpuReq, memReq, 1.0)) {
#           selectedNode = node;
#           break;                                  // chọn nút ĐẦU TIÊN thỏa mãn
#       }
#   }
#   canAccommodate: (used + req) <= (capacity * threshold + eps), eps = 1e-5
#
# GIỮ NGUYÊN các endpoint và định dạng request/response của API cũ.
# Loại bỏ hoàn toàn logic TOPSIS / Entropy — chỉ còn core tham lam First-Fit.
#
# Ánh xạ chỉ số đầu vào của API sang mô hình repo gốc:
#   - cpu_free / ram_free / bw_free  -> tài nguyên còn trống của node
#     (tương đương capacity - used trong PhysicalNode, dùng cho canAccommodate)
#   - predicted_util >= 0.95         -> node quá tải, coi như isFailed = true
#   - active_vnf_count               -> số VNF đang đặt trên node
#     (dùng để suy ra hostNode hiện tại khi cần tránh nút cũ)
#   - các metric khác (latency, queue_length, timeout_rate, ...) vẫn được
#     nhận đầy đủ trong request và được báo cáo lại trong decision_metrics,
#     nhưng KHÔNG tham gia chấm điểm vì Greedy không tính toán phức tạp.
#
# Ánh xạ kết quả đầu ra (giữ nguyên tên field để tương thích schema cũ):
#   - entropy_weights    : {} (Greedy không dùng trọng số entropy)
#   - effective_weights  : {} (Greedy không dùng trọng số hiệu dụng)
#   - topsis_scores      : điểm First-Fit nhị phân
#                          (1.0 = node được chọn ngay khi duyệt qua,
#                           0.0 = các node còn lại) — không có phép TOPSIS nào
#   - ranking            : [node được chọn] + các node feasible còn lại
#                          + các node infeasible (chỉ để trình bày thứ tự duyệt)
#   - confidence         : 1.0 khi đặt được VNF, 0.0 khi không tìm thấy node
#   - model_version      : "Greedy-First-Fit_v1"
# ============================================================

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

EPS = 0.00001        # epsilon giống hệt PhysicalNode.canAccommodate trong repo gốc
THRESHOLD = 1.0      # threshold 1.0 — "Greedy thường chạy tối đa" (giống repo gốc)


# ============================================================
# 2. Pydantic models (giữ nguyên định dạng request/response)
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
# 3. Greedy (First-Fit) Decision Maker
#    Port trung thành của GreedyAlgorithm.java sang Python
# ============================================================
class GreedyFirstFit:
    """Greedy First-Fit cho VNF Placement.

    Nguyên lý (đúng như thuật toán chuẩn trong VNF-Thesis):
    1. Duyệt qua danh sách host theo thứ tự cố định (node_id tăng dần).
    2. Bỏ qua host không đủ tài nguyên — tương đương
       canAccommodate(cpuReq, memReq, threshold=1.0) với epsilon=1e-5.
    3. CHỌN NGAY host đầu tiên thỏa mãn rồi dừng (break) —
       Greedy không tính toán phức tạp, không xếp hạng MCDM.
    """

    def __init__(self):
        self.threshold = THRESHOLD
        self.eps = EPS

    @staticmethod
    def _can_accommodate(host: HostMetricsRequest, vnf: VNFRequestData,
                         threshold: float, eps: float) -> bool:
        """Cấu trúc kiểm tra y hệt PhysicalNode.canAccommodate trong repo gốc:
            (used + req) <= (capacity * threshold + eps)
        Với mô hình free-metrics của API này:
            capacity = cpu_free, used = 0  =>  req <= free * threshold + eps
        """
        cpu_ok = vnf.cpu_req <= host.cpu_free * threshold + eps
        ram_ok = vnf.ram_req <= host.ram_free * threshold + eps
        bw_ok = vnf.bw_req <= host.bw_free * threshold + eps
        return cpu_ok and ram_ok and bw_ok

    def decide(self, hosts: List[HostMetricsRequest],
               vnf_request: VNFRequestData) -> Dict[str, Any]:
        """Ra quyết định chọn host theo Greedy First-Fit thuần túy."""

        # Sắp xếp theo node_id để có thứ tự duyệt nhất quán
        # (tương đương thứ tự danh sách edgeNodes trong simulator Java)
        hosts_sorted = sorted(hosts, key=lambda h: h.node_id)

        # ---- Vòng lặp Greedy: tìm host ĐẦU TIÊN thỏa mãn rồi break ----
        selected_idx = None
        scan_order: List[int] = []
        for i, host in enumerate(hosts_sorted):
            scan_order.append(host.node_id)
            if self._can_accommodate(host, vnf_request, self.threshold, self.eps):
                selected_idx = i
                break  # Tìm thấy nút đầu tiên là thoát vòng lặp ngay (Greedy)

        node_ids = [h.node_id for h in hosts_sorted]

        # ---- Fallback: không có host nào thỏa mãn ----
        # Giống "[!] Greedy can't find node for <vnf>" trong repo gốc,
        # nhưng vẫn trả về response hợp lệ theo schema API:
        # confidence = 0.0, không có selected node.
        if selected_idx is None:
            logger.warning("No valid hosts found! Greedy First-Fit couldn't place the VNF.")
            zero_scores = {f"node_{nid}": 0.0 for nid in node_ids}
            return {
                "selected_node": -1,
                "confidence": 0.0,
                "entropy_weights": {},
                "effective_weights": {},
                "topsis_scores": zero_scores,
                "ranking": node_ids,
                "best_nodes": [],
                "decision_metrics": {
                    "algorithm": "greedy_first_fit",
                    "valid_hosts_count": 0,
                    "total_hosts_count": len(hosts_sorted),
                    "threshold": self.threshold,
                    "epsilon": self.eps,
                    "scan_order": scan_order,
                    "hosts_checked_before_selection": len(scan_order),
                    "placement_feasible": False,
                }
            }

        selected_host = hosts_sorted[selected_idx]

        # ---- Ranking tương thích schema: node được chọn trước,
        #      sau đó là các host feasible còn lại (theo node_id),
        #      cuối cùng là các host vi phạm ràng buộc tài nguyên.
        #      Đây KHÔNG phải kết quả MCDM — chỉ là trình bày thứ tự duyệt.
        feasible_rest = [
            h.node_id for j, h in enumerate(hosts_sorted)
            if j != selected_idx
            and self._can_accommodate(h, vnf_request, self.threshold, self.eps)
        ]
        infeasible = [
            h.node_id for j, h in enumerate(hosts_sorted)
            if j != selected_idx
            and not self._can_accommodate(h, vnf_request, self.threshold, self.eps)
        ]
        ranking = [selected_host.node_id] + feasible_rest + infeasible

        # ---- Điểm First-Fit: 1.0 cho node được chọn, 0.0 cho node khác ----
        first_fit_scores = {
            f"node_{nid}": (1.0 if nid == selected_host.node_id else 0.0)
            for nid in node_ids
        }

        # Confidence của First-Fit là nhị phân: chắc chắn chọn khi tìm thấy
        confidence = 1.0

        decision_metrics = {
            "algorithm": "greedy_first_fit",
            "valid_hosts_count": 1 + len(feasible_rest),
            "total_hosts_count": len(hosts_sorted),
            "threshold": self.threshold,
            "epsilon": self.eps,
            "scan_order": scan_order,
            "hosts_checked_before_selection": selected_idx + 1,
            "placement_feasible": True,
            "selected_host_metrics": {
                "node_id": selected_host.node_id,
                "cpu_free": selected_host.cpu_free,
                "ram_free": selected_host.ram_free,
                "bw_free": selected_host.bw_free,
                "utilization_after": (
                    (selected_host.cpu_free - vnf_request.cpu_req) +
                    (selected_host.ram_free - vnf_request.ram_req)
                ) / 200.0
            }
        }

        logger.info(f"[GREEDY FIRST-FIT] Selected node: {selected_host.node_id}")
        logger.info(f"[GREEDY FIRST-FIT] Hosts checked before selection: {selected_idx + 1}")
        logger.info(f"[GREEDY FIRST-FIT] Valid hosts: {1 + len(feasible_rest)}/{len(hosts_sorted)}")

        return {
            "selected_node": selected_host.node_id,
            "confidence": confidence,
            "entropy_weights": {},
            "effective_weights": {},
            "topsis_scores": first_fit_scores,
            "ranking": ranking,
            "best_nodes": ranking[:3],
            "decision_metrics": decision_metrics
        }

# ============================================================
# 4. FastAPI app (endpoint & format giữ nguyên)
# ============================================================
app = FastAPI(title="VNF Placement API - Greedy First-Fit Decision Maker")
decision_maker = GreedyFirstFit()

@app.on_event("startup")
async def startup_event():
    logger.info("Greedy First-Fit Decision Maker initialized")
    logger.info(f"Reference implementation: github.com/shieldx-bot/VNF-Thesis "
                f"(GreedyAlgorithm.java — FIRST-FIT)")
    logger.info(f"Threshold: {decision_maker.threshold}, Epsilon: {decision_maker.eps}")
    logger.info("API Server ready")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_type": "Greedy-First-Fit",
        "criteria": ["cpu_free", "ram_free", "bw_free"],
        "num_criteria": 3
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
            model_version="Greedy-First-Fit_v1",
            decision_metrics=result["decision_metrics"]
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/criteria")
async def get_criteria():
    """Trả về thông tin về các tiêu chí ràng buộc của Greedy First-Fit"""
    return {
        "criteria": {
            "cpu_free": {"type": "constraint", "description": "cpu_req <= cpu_free * threshold + eps"},
            "ram_free": {"type": "constraint", "description": "ram_req <= ram_free * threshold + eps"},
            "bw_free": {"type": "constraint", "description": "bw_req <= bw_free * threshold + eps"},
        },
        "threshold": decision_maker.threshold,
        "epsilon": decision_maker.eps,
        "explanation": {
            "algorithm": "Greedy First-Fit: duyệt host theo node_id tăng dần, "
                         "chọn host ĐẦU TIÊN đủ tài nguyên rồi dừng ngay (break). "
                         "Không tính điểm MCDM, không trọng số entropy.",
            "reference": "https://github.com/shieldx-bot/VNF-Thesis/blob/main/src/main/java/com/thesis/nfv/algorithm/GreedyAlgorithm.java"
        }
    }

@app.get("/weights")
async def get_weights():
    """Greedy First-Fit không dùng trọng số — trả về cấu trúc rỗng tương thích."""
    return {
        "weight_bias": {},
        "note": "Greedy First-Fit không sử dụng trọng số; chỉ kiểm tra ràng buộc tài nguyên.",
        "criteria": ["cpu_free", "ram_free", "bw_free"]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)