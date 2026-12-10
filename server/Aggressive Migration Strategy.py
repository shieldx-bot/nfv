
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
import logging
from datetime import datetime

# ============================================================
# 1. Cấu hình logging
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================
# 2. Pydantic models — GIỮ NGUYÊN 100% so với bản gốc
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
# 3. Aggressive Migration Strategy Decision Maker
#    (khôi phục Algorithm 2 - Feng et al., IEEE TNSM 2023)
# ============================================================
class AggressiveMigrationStrategy:
    """Chiến lược di trú tích cực (Aggressive Migration Strategy) áp dụng
    cho bài toán đặt VNF (VNF placement).

    Nguyên lý (bám sát Algorithm 2 của bài báo):
      Bước 1 (dòng 4, "call RR procedure"): lọc các host còn đủ tài nguyên
              để nhận VNF (tương đương ràng buộc (8)-(9)).
      Bước 2 (dòng 5-8, "Select the node i_most with the most remaining
              resources from N"): tính điểm "tài nguyên còn lại" tổng hợp
              đa chiều cho từng host (mở rộng từ C_i đơn chiều trong bài
              báo) và ưu tiên node có điểm cao nhất — đây là thành phần
              GREEDY chính, chiếm trọng số lớn nhất trong điểm số cuối.
      Bước 3 (mục tiêu Eq.13, min sigma_G + O_G): với mỗi ứng viên, mô
              phỏng đặt VNF lên node đó rồi tính lại sigma_G (Eq.10) của
              toàn mạng; node nào khiến phân bố tài nguyên CÂN BẰNG hơn
              (sigma_G nhỏ hơn) được cộng thêm điểm thưởng cân bằng tải —
              đây chính là điểm khác biệt cốt lõi của chiến lược
              "aggressive" (di trú toàn bộ SFC, cân bằng triệt để) so với
              chiến lược "conservative" (chỉ dịch VNF cuối, cân bằng kém
              hơn — xem Fig.2(e) vs Fig.3(c) trong bài báo).
      Bước 4 (Eq.11, chi phí di trú o_r ~ br * Len(...)): ước lượng chi phí
              đặt chỗ tỉ lệ với băng thông yêu cầu và số hop, đưa vào
              decision_metrics để vận hành viên tham khảo (giống O_G được
              cộng vào hàm mục tiêu Eq.13).
    """

    # Trọng số tĩnh của Aggressive Migration Strategy: ưu tiên tuyệt đối
    # cho "tài nguyên còn lại" (cpu_free, ram_free, bw_free) đúng tinh thần
    # bài báo ("we prioritize computational resources due to their higher
    # profit"), các tiêu chí QoS còn lại chỉ đóng vai trò phân định phụ khi
    # các ứng viên có tài nguyên còn lại xấp xỉ nhau. Khác với Entropy-
    # TOPSIS, các trọng số này KHÔNG được suy ra từ độ phân tán dữ liệu mà
    # cố định theo đúng thứ tự ưu tiên "aggressive" của thuật toán gốc.
    RESOURCE_PRIORITY_WEIGHTS: Dict[str, float] = {
        'cpu_free': 0.24,
        'ram_free': 0.16,
        'bw_free': 0.24,
        'failure_rate': 0.05,
        'latency': 0.06,
        'queue_length': 0.06,
        'expected_wait_time': 0.05,
        'timeout_rate': 0.06,
        'energy_efficiency': 0.03,
        'fragmentation': 0.02,
        'path_bottleneck_bw': 0.03,
    }

    # Trọng số của số hạng cân bằng tải (balance term, xấp xỉ -Δsigma_G)
    # so với điểm "tài nguyên còn lại" (greedy term). Con số 0.15 phản ánh
    # việc Aggressive Migration ưu tiên chính là greedy theo tài nguyên còn
    # lại (Algorithm 2 dòng 6), còn sigma_G chỉ là mục tiêu thứ cấp được
    # dùng để phá vỡ thế cân bằng (tie-break) giữa các ứng viên tốt.
    BALANCE_TERM_WEIGHT: float = 0.15

    def __init__(self):
        # Giữ nguyên cấu trúc self.criteria để endpoint /criteria không
        # đổi format so với bản Entropy-TOPSIS trước đó.
        self.criteria = {
            'cpu_free': {'type': 'benefit', 'weight': None},
            'ram_free': {'type': 'benefit', 'weight': None},
            'bw_free': {'type': 'benefit', 'weight': None},
            'failure_rate': {'type': 'cost', 'weight': None},
            'latency': {'type': 'cost', 'weight': None},
            'queue_length': {'type': 'cost', 'weight': None},
            'expected_wait_time': {'type': 'cost', 'weight': None},
            'timeout_rate': {'type': 'cost', 'weight': None},
            'energy_efficiency': {'type': 'benefit', 'weight': None},
            'fragmentation': {'type': 'cost', 'weight': None},
            'path_bottleneck_bw': {'type': 'benefit', 'weight': None}
        }
        self.weight_bias = self._load_weight_bias()

    def _load_weight_bias(self) -> Dict[str, float]:
        """Bias nhân thêm vào trọng số ưu tiên tài nguyên (không đổi lõi
        thuật toán). Mặc định = 1.0 cho mọi tiêu chí, tức dùng đúng
        RESOURCE_PRIORITY_WEIGHTS như đã định nghĩa theo tinh thần bài báo.
        Giữ lại cơ chế này để tương thích với endpoint /weights.
        """
        return {k: 1.0 for k in self.RESOURCE_PRIORITY_WEIGHTS.keys()}

    def _apply_weight_bias(self, base_weights: np.ndarray) -> np.ndarray:
        """Nhân trọng số ưu tiên tài nguyên với bias rồi chuẩn hoá lại về
        tổng 1.0 — giữ nguyên cơ chế bias như bản trước để không đổi hành
        vi cấu hình bên ngoài (nếu có)."""
        biased = []
        for criterion_name, weight in zip(self.criteria.keys(), base_weights):
            biased.append(float(weight) * float(self.weight_bias.get(criterion_name, 1.0)))
        biased = np.asarray(biased, dtype=np.float64)
        total = float(np.sum(biased))
        if total <= 0:
            return np.ones_like(biased) / len(biased)
        return biased / total

    def _build_decision_matrix(self, hosts: List[HostMetricsRequest]) -> np.ndarray:
        """Xây dựng ma trận [host x tiêu chí], đúng thứ tự self.criteria."""
        decision_matrix = []
        for host in hosts:
            row = [
                host.cpu_free,
                host.ram_free,
                host.bw_free,
                host.failure_rate,
                host.latency,
                float(host.queue_length),
                host.expected_wait_time,
                host.timeout_rate,
                host.energy_efficiency,
                host.fragmentation,
                host.path_bottleneck_bw / 1_000_000.0
            ]
            decision_matrix.append(row)
        return np.array(decision_matrix, dtype=np.float64)

    def _normalize_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Chuẩn hoá min-max theo từng cột để mọi tiêu chí đều nằm trong
        [0, 1] và CÙNG CHIỀU "càng cao càng tốt" (goodness), tương ứng
        đúng cách bài báo dùng C_i (càng nhiều tài nguyên còn lại càng
        tốt) làm tiêu chí chọn i_most. Với tiêu chí 'cost' (càng thấp càng
        tốt), ta đảo chiều: goodness = (max - x) / (max - min)."""
        n_criteria = matrix.shape[1]
        goodness = np.zeros_like(matrix)
        for j, (name, info) in enumerate(self.criteria.items()):
            col = matrix[:, j]
            col_min, col_max = np.min(col), np.max(col)
            span = col_max - col_min
            if span <= 1e-12:
                # Mọi host giống nhau ở tiêu chí này -> không phân biệt được,
                # gán goodness trung tính = 1.0 cho tất cả.
                goodness[:, j] = 1.0
                continue
            if info['type'] == 'benefit':
                goodness[:, j] = (col - col_min) / span
            else:  # cost
                goodness[:, j] = (col_max - col) / span
        return goodness

    def _resource_priority_score(self, goodness_matrix: np.ndarray,
                                  effective_weights: np.ndarray) -> np.ndarray:
        """Điểm greedy chính: tổng có trọng số của goodness — tương đương
        trực tiếp bước "Select the node i_most with the most remaining
        resources" (Algorithm 2, dòng 6), mở rộng từ 1 chiều (C_i) sang đa
        chiều tài nguyên/QoS với trọng số ưu tiên cpu/bw cao nhất."""
        return goodness_matrix @ effective_weights

    @staticmethod
    def _sigma_g(cpu_free_values: np.ndarray, bw_free_values: np.ndarray) -> float:
        """Khôi phục Eq.(10): độ lệch chuẩn phân bố tài nguyên vật lý,
        kết hợp cả tài nguyên tính toán (node) và băng thông (link),
        sigma_G = sqrt( std(R_C)^2 + std(R_B)^2 ). Ở đây dùng "tài nguyên
        CÒN LẠI" thay cho "tài nguyên ĐÃ DÙNG" trong bài báo — độ lệch
        chuẩn không đổi dấu vì đây là số đo độ PHÂN TÁN, không phải giá
        trị tuyệt đối, nên tương đương về mặt ý nghĩa cân bằng tải."""
        if len(cpu_free_values) == 0:
            return 0.0
        std_cpu = float(np.std(cpu_free_values))
        std_bw = float(np.std(bw_free_values))
        return float(np.sqrt(std_cpu ** 2 + std_bw ** 2))

    def get_valid_hosts(self, hosts: List[HostMetricsRequest],
                        vnf_request: VNFRequestData) -> List[int]:
        """Lọc các host đủ tài nguyên — tương đương ràng buộc năng lực
        R_C(i) <= C_i, R_B(i,j) < B_i,j (Eq.8-9) của bài báo."""
        valid_indices = []
        for i, host in enumerate(hosts):
            if (host.cpu_free >= vnf_request.cpu_req and
                host.ram_free >= vnf_request.ram_req and
                host.bw_free >= vnf_request.bw_req):
                valid_indices.append(i)
        return valid_indices

    def decide(self, hosts: List[HostMetricsRequest],
               vnf_request: VNFRequestData) -> Dict[str, Any]:
        """Ra quyết định chọn host bằng Aggressive Migration Strategy."""

        # Sort hosts theo node_id để đảm bảo thứ tự nhất quán (giữ nguyên
        # hành vi so với bản trước, không liên quan tới thuật toán).
        hosts_sorted = sorted(hosts, key=lambda h: h.node_id)

        # Bước 1: lọc host hợp lệ (Eq. 8-9)
        valid_indices = self.get_valid_hosts(hosts_sorted, vnf_request)

        if len(valid_indices) == 0:
            logger.warning("No valid hosts found! All hosts have insufficient resources.")
            # Fallback: chọn host có tổng tài nguyên còn lại cao nhất —
            # vẫn đúng tinh thần "greedy theo tài nguyên còn lại nhiều
            # nhất" của Aggressive Migration khi không có lựa chọn khả thi
            # tuyệt đối nào.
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
                "decision_metrics": {"valid_hosts_count": 0}
            }

        valid_hosts = [hosts_sorted[i] for i in valid_indices]

        # Bước 2: điểm greedy "tài nguyên còn lại nhiều nhất" (Algorithm 2, dòng 5-8)
        decision_matrix = self._build_decision_matrix(valid_hosts)
        goodness_matrix = self._normalize_matrix(decision_matrix)

        base_weights = np.array(
            [self.RESOURCE_PRIORITY_WEIGHTS[c] for c in self.criteria.keys()],
            dtype=np.float64
        )
        effective_weights = self._apply_weight_bias(base_weights)

        resource_scores = self._resource_priority_score(goodness_matrix, effective_weights)

        # Bước 3: số hạng cân bằng tải mô phỏng sigma_G (Eq.10) SAU khi đặt
        # VNF lên từng ứng viên — đúng mục tiêu min(sigma_G + O_G) (Eq.13),
        # đây là điểm khác biệt cốt lõi của "aggressive" so với
        # "conservative" (cân bằng triệt để toàn mạng thay vì chỉ dịch VNF
        # cuối cùng).
        cpu_free_all = np.array([h.cpu_free for h in valid_hosts], dtype=np.float64)
        bw_free_all = np.array([h.bw_free for h in valid_hosts], dtype=np.float64)
        sigma_before = self._sigma_g(cpu_free_all, bw_free_all)

        sigma_after_candidates = np.zeros(len(valid_hosts), dtype=np.float64)
        for i in range(len(valid_hosts)):
            cpu_tentative = cpu_free_all.copy()
            bw_tentative = bw_free_all.copy()
            cpu_tentative[i] = max(0.0, cpu_tentative[i] - vnf_request.cpu_req)
            bw_tentative[i] = max(0.0, bw_tentative[i] - vnf_request.bw_req)
            sigma_after_candidates[i] = self._sigma_g(cpu_tentative, bw_tentative)

        # Balance score: càng làm sigma_G giảm nhiều (mạng càng cân bằng
        # hơn sau khi đặt) thì điểm càng cao. Chuẩn hoá về [0, 1].
        delta_sigma = sigma_before - sigma_after_candidates  # dương = tốt hơn (cân bằng hơn)
        span = float(np.max(delta_sigma) - np.min(delta_sigma))
        if span <= 1e-12:
            balance_scores = np.ones(len(valid_hosts), dtype=np.float64) * 0.5
        else:
            balance_scores = (delta_sigma - np.min(delta_sigma)) / span

        # Điểm cuối cùng = greedy theo tài nguyên còn lại (trọng số chính)
        # + số hạng cân bằng tải sigma_G (trọng số phụ, tie-break).
        final_scores = (
            (1.0 - self.BALANCE_TERM_WEIGHT) * resource_scores +
            self.BALANCE_TERM_WEIGHT * balance_scores
        )

        best_local_idx = int(np.argmax(final_scores))
        selected_global_idx = valid_indices[best_local_idx]

        # Confidence: mức độ vượt trội của node được chọn so với phần còn
        # lại (khoảng cách score chuẩn hoá theo tổng, giữ hành vi tương tự
        # bản trước để phía client không cần đổi cách diễn giải).
        if len(final_scores) > 1:
            score_std = float(np.std(final_scores))
            score_range = float(np.max(final_scores) - np.min(final_scores))
            score_sum = float(np.sum(final_scores))
            confidence = float(final_scores[best_local_idx] / score_sum) if score_sum > 0 else 0.0
            confidence = min(1.0, max(0.0, confidence * 2))
        else:
            score_std = 0.0
            score_range = 0.0
            confidence = 1.0

        # Ranking theo final_score giảm dần
        ranking_indices = np.argsort(final_scores)[::-1]
        ranking = [valid_hosts[i].node_id for i in ranking_indices]

        # Host không hợp lệ xếp cuối
        invalid_indices = [i for i in range(len(hosts_sorted)) if i not in valid_indices]
        ranking.extend([hosts_sorted[i].node_id for i in invalid_indices])

        # entropy_weights: giữ tên trường để không đổi format response,
        # nhưng nội dung là trọng số ưu tiên tài nguyên TĨNH của Aggressive
        # Migration Strategy (không suy ra từ entropy dữ liệu như bản
        # Entropy-TOPSIS trước đây).
        entropy_weights_dict = {}
        effective_weights_dict = {}
        for j, criterion_name in enumerate(self.criteria.keys()):
            entropy_weights_dict[criterion_name] = float(base_weights[j])
            effective_weights_dict[criterion_name] = float(effective_weights[j])

        # topsis_scores: giữ tên trường để không đổi format response, nội
        # dung là final_score (greedy + cân bằng tải) của Aggressive
        # Migration Strategy cho từng host.
        topsis_scores_dict = {}
        for i, idx in enumerate(valid_indices):
            node_id = hosts_sorted[idx].node_id
            topsis_scores_dict[f"node_{node_id}"] = float(final_scores[i])
        for idx in invalid_indices:
            node_id = hosts_sorted[idx].node_id
            topsis_scores_dict[f"node_{node_id}"] = 0.0

        # Ước lượng chi phí đặt chỗ, khôi phục tinh thần Eq.(11): o_r tỉ lệ
        # thuận với băng thông yêu cầu br và độ dài đoạn đường bị ảnh hưởng
        # Len(Po_r, Pm_r). Ở đây dùng số hop tới host được chọn thay cho
        # Len(...) vì service không có toàn bộ topology chi tiết.
        selected_host = hosts_sorted[selected_global_idx]
        estimated_placement_cost = float(vnf_request.bw_req * selected_host.hops)

        decision_metrics = {
            "valid_hosts_count": len(valid_indices),
            "total_hosts_count": len(hosts_sorted),
            "best_score": float(final_scores[best_local_idx]),
            "score_std": score_std,
            "score_range": score_range,
            # Khôi phục trực tiếp Eq.(10)/Eq.(13): độ lệch chuẩn phân bố
            # tài nguyên vật lý trước và sau khi đặt VNF lên host được chọn.
            "sigma_g_before": sigma_before,
            "sigma_g_after_selected": float(sigma_after_candidates[best_local_idx]),
            "sigma_g_reduction": float(delta_sigma[best_local_idx]),
            # Khôi phục tinh thần Eq.(11)-(12): chi phí O_G ước lượng.
            "estimated_placement_cost": estimated_placement_cost,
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

        logger.info(f"[Aggressive Migration] Selected node: {selected_host.node_id}")
        logger.info(f"[Aggressive Migration] Final score: {final_scores[best_local_idx]:.4f} "
                    f"(resource={resource_scores[best_local_idx]:.4f}, "
                    f"balance={balance_scores[best_local_idx]:.4f})")
        logger.info(f"[Aggressive Migration] sigma_G: {sigma_before:.4f} -> "
                    f"{sigma_after_candidates[best_local_idx]:.4f}")
        logger.info(f"[Aggressive Migration] Confidence: {confidence:.4f}")
        logger.info(f"[Aggressive Migration] Valid hosts: {len(valid_indices)}/{len(hosts_sorted)}")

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
# 4. FastAPI app — endpoints GIỮ NGUYÊN 100% so với bản gốc
# ============================================================
app = FastAPI(title="VNF Placement API - Aggressive Migration Strategy")
decision_maker = AggressiveMigrationStrategy()

@app.on_event("startup")
async def startup_event():
    logger.info("Aggressive Migration Strategy Decision Maker initialized")
    logger.info(f"Criteria: {list(decision_maker.criteria.keys())}")
    logger.info(f"Resource priority weights: {decision_maker.RESOURCE_PRIORITY_WEIGHTS}")
    logger.info("API Server ready")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_type": "Aggressive-Migration-Strategy",
        "criteria": list(decision_maker.criteria.keys()),
        "num_criteria": len(decision_maker.criteria)
    }

@app.post("/predict", response_model=PlacementResponse)
async def predict(request: PlacementRequest):
    try:
        result = decision_maker.decide(request.hosts, request.vnf_request)

        return PlacementResponse(
            selected_node=result["selected_node"],
            confidence=result["confidence"],
            entropy_weights=result["entropy_weights"],
            effective_weights=result["effective_weights"],
            topsis_scores=result["topsis_scores"],
            ranking=result["ranking"],
            best_nodes=result.get("best_nodes", []),
            timestamp_processed=datetime.now().isoformat(),
            model_version="Aggressive-Migration-Strategy_v1",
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
