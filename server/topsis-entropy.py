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
# 2. Pydantic models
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
# 3. Entropy-TOPSIS Decision Maker
# ============================================================
class EntropyTOPSIS:
    """Entropy-TOPSIS cho VNF Placement
    
    Nguyên lý:
    1. Entropy Weighting: Tính trọng số cho từng tiêu chí dựa trên mức độ 
       phân tán của dữ liệu. Tiêu chí nào có sự khác biệt lớn giữa các host 
       sẽ có trọng số cao hơn.
    2. TOPSIS: Tìm giải pháp lý tưởng (tốt nhất) và giải pháp tồi nhất, 
       sau đó chọn host có khoảng cách gần nhất với giải pháp lý tưởng.
    """
    
    def __init__(self):
        # Định nghĩa các tiêu chí và hướng tối ưu
        # benefit: giá trị cao tốt, cost: giá trị thấp tốt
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
        """Tải hệ số bias trọng số từ file JSON hoặc biến môi trường.

        Cơ chế này không thay đổi lõi TOPSIS. Nó chỉ nhân thêm một hệ số
        định hướng để người dùng có thể ưu tiên các tiêu chí liên quan trực
        tiếp đến timeout mà không sửa công thức entropy/TOPSIS.
        """
        default_bias = {
          "timeout_rate": 2.00,
    "expected_wait_time": 1.95,
    "queue_length": 1.90,
    "cpu_free": 1.55,
    "path_bottleneck_bw": 1.50,
    "bw_free": 1.35,
    "latency": 1.10,
    "fragmentation": 0.35,
    "energy_efficiency": 0.25,
    "ram_free": 0.25,
    "failure_rate": 0.20,
        }

        payload = None
        inline_json = os.getenv("TOPSIS_WEIGHT_BIAS_JSON", "").strip()
        file_path = os.getenv("TOPSIS_WEIGHT_BIAS_FILE", "").strip()
        if not file_path:
            candidate = os.path.join(os.getcwd(), "config", "topsis_weight_bias.json")
            if os.path.exists(candidate):
                file_path = candidate

        try:
            if inline_json:
                payload = json.loads(inline_json)
            elif file_path and os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
        except Exception as exc:
            logger.warning(f"Could not load TOPSIS weight bias: {exc}")
            payload = None

        if isinstance(payload, dict):
            for key, value in payload.items():
                if key in default_bias:
                    try:
                        value = float(value)
                        if value > 0:
                            default_bias[key] = value
                    except (TypeError, ValueError):
                        logger.warning(f"Ignoring invalid bias for {key}: {value}")

        return default_bias

    def _apply_weight_bias(self, entropy_weights: np.ndarray) -> np.ndarray:
        """Nhân trọng số entropy với bias rồi chuẩn hóa lại về tổng 1.0."""
        biased = []
        for criterion_name, weight in zip(self.criteria.keys(), entropy_weights):
            biased.append(float(weight) * float(self.weight_bias.get(criterion_name, 1.0)))
        biased = np.asarray(biased, dtype=np.float64)
        total = float(np.sum(biased))
        if total <= 0:
            return np.ones_like(biased) / len(biased)
        return biased / total
        
    def _build_decision_matrix(self, hosts: List[HostMetricsRequest]) -> np.ndarray:
        """Xây dựng ma trận quyết định từ danh sách hosts"""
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
        """Chuẩn hóa ma trận quyết định sử dụng vector normalization"""
        # Vector normalization: r_ij = x_ij / sqrt(sum(x_ij^2))
        col_norms = np.sqrt(np.sum(matrix ** 2, axis=0))
        # Tránh chia cho 0
        col_norms[col_norms == 0] = 1e-10
        return matrix / col_norms
    
    def _calculate_entropy_weights(self, normalized_matrix: np.ndarray) -> np.ndarray:
        """Tính trọng số entropy cho từng tiêu chí"""
        n = normalized_matrix.shape[0]  # Số lượng alternatives (hosts)
        m = normalized_matrix.shape[1]  # Số lượng criteria
        
        # Thêm epsilon nhỏ để tránh log(0)
        epsilon = 1e-10
        
        # Tính tỷ lệ p_ij
        col_sums = np.sum(normalized_matrix, axis=0)
        col_sums[col_sums == 0] = epsilon
        p_matrix = normalized_matrix / col_sums
        
        # Thêm epsilon để tránh log(0)
        p_matrix = np.clip(p_matrix, epsilon, 1)
        
        # Tính entropy cho từng tiêu chí
        k = 1.0 / np.log(n) if n > 1 else 1.0
        entropy = -k * np.sum(p_matrix * np.log(p_matrix), axis=0)
        
        # Tính độ phân tán (degree of diversification)
        divergence = 1 - entropy
        
        # Tính trọng số
        weights = divergence / np.sum(divergence) if np.sum(divergence) > 0 else np.ones(m) / m
        
        return weights
    
    def _calculate_topsis_scores(self, normalized_matrix: np.ndarray, 
                                 weights: np.ndarray) -> np.ndarray:
        """Tính TOPSIS scores cho từng host"""
        # Nhân trọng số vào ma trận đã chuẩn hóa
        weighted_matrix = normalized_matrix * weights
        
        # Xác định giải pháp lý tưởng và tồi nhất
        ideal_best = np.zeros(weighted_matrix.shape[1])
        ideal_worst = np.zeros(weighted_matrix.shape[1])
        
        for j, (criterion_name, criterion_info) in enumerate(self.criteria.items()):
            if criterion_info['type'] == 'benefit':
                ideal_best[j] = np.max(weighted_matrix[:, j])
                ideal_worst[j] = np.min(weighted_matrix[:, j])
            else:  # cost criterion
                ideal_best[j] = np.min(weighted_matrix[:, j])
                ideal_worst[j] = np.max(weighted_matrix[:, j])
        
        # Tính khoảng cách đến giải pháp lý tưởng và tồi nhất
        dist_best = np.sqrt(np.sum((weighted_matrix - ideal_best) ** 2, axis=1))
        dist_worst = np.sqrt(np.sum((weighted_matrix - ideal_worst) ** 2, axis=1))
        
        # Tính relative closeness (TOPSIS score)
        # Tránh chia cho 0
        denominator = dist_best + dist_worst
        denominator[denominator == 0] = 1e-10
        scores = dist_worst / denominator
        
        return scores
    
    def get_valid_hosts(self, hosts: List[HostMetricsRequest], 
                        vnf_request: VNFRequestData) -> List[int]:
        """Lọc các host đủ tài nguyên"""
        valid_indices = []
        for i, host in enumerate(hosts):
            if (host.cpu_free >= vnf_request.cpu_req and
                host.ram_free >= vnf_request.ram_req and
                host.bw_free >= vnf_request.bw_req):
                valid_indices.append(i)
        return valid_indices
    
    def decide(self, hosts: List[HostMetricsRequest], 
               vnf_request: VNFRequestData) -> Dict[str, Any]:
        """Ra quyết định chọn host tối ưu sử dụng Entropy-TOPSIS"""
        
        # Sort hosts theo node_id để đảm bảo thứ tự nhất quán
        hosts_sorted = sorted(hosts, key=lambda h: h.node_id)
        
        # Lọc valid hosts
        valid_indices = self.get_valid_hosts(hosts_sorted, vnf_request)
        
        if len(valid_indices) == 0:
            logger.warning("No valid hosts found! All hosts have insufficient resources.")
            # Fallback: Chọn host có tổng tài nguyên cao nhất
            host_scores = [h.cpu_free + h.ram_free + h.bw_free for h in hosts_sorted]
            selected_idx = int(np.argmax(host_scores))
            return {
                "selected_node": hosts_sorted[selected_idx].node_id,
                "confidence": 0.0,
                "entropy_weights": {},
                "topsis_scores": {},
                "ranking": [h.node_id for h in hosts_sorted],
                "best_nodes": [h.node_id for h in hosts_sorted][:3],
                "decision_metrics": {"valid_hosts_count": 0}
            }
        
        # Chỉ xét các host valid
        valid_hosts = [hosts_sorted[i] for i in valid_indices]
        
        # Xây dựng ma trận quyết định
        decision_matrix = self._build_decision_matrix(valid_hosts)
        
        # Chuẩn hóa ma trận
        normalized_matrix = self._normalize_matrix(decision_matrix)
        
        # Tính entropy weights
        entropy_weights = self._calculate_entropy_weights(normalized_matrix)
        weights = self._apply_weight_bias(entropy_weights)
        
        # Lưu trọng số
        entropy_weights_dict = {}
        effective_weights_dict = {}
        for j, criterion_name in enumerate(self.criteria.keys()):
            entropy_weights_dict[criterion_name] = float(entropy_weights[j])
            effective_weights_dict[criterion_name] = float(weights[j])
        
        # Tính TOPSIS scores
        topsis_scores = self._calculate_topsis_scores(normalized_matrix, weights)
        
        # Chọn host có score cao nhất
        best_local_idx = int(np.argmax(topsis_scores))
        selected_global_idx = valid_indices[best_local_idx]
        
        # Tính confidence dựa trên khoảng cách score
        if len(topsis_scores) > 1:
            score_std = np.std(topsis_scores)
            score_range = np.max(topsis_scores) - np.min(topsis_scores)
            confidence = float(topsis_scores[best_local_idx] / np.sum(topsis_scores)) if np.sum(topsis_scores) > 0 else 0.0
            # Normalize confidence to [0, 1]
            confidence = min(1.0, max(0.0, confidence * 2))  # Scale lên để confidence cao hơn
        else:
            confidence = 1.0
        
        # Tạo ranking
        ranking_indices = np.argsort(topsis_scores)[::-1]
        ranking = [valid_hosts[i].node_id for i in ranking_indices]
        
        # Thêm các host không valid vào cuối ranking
        invalid_indices = [i for i in range(len(hosts_sorted)) if i not in valid_indices]
        ranking.extend([hosts_sorted[i].node_id for i in invalid_indices])
        
        # Tạo scores dict
        topsis_scores_dict = {}
        for i, idx in enumerate(valid_indices):
            node_id = hosts_sorted[idx].node_id
            topsis_scores_dict[f"node_{node_id}"] = float(topsis_scores[i])
        
        # Thêm invalid hosts với score 0
        for idx in invalid_indices:
            node_id = hosts_sorted[idx].node_id
            topsis_scores_dict[f"node_{node_id}"] = 0.0
        
        # Decision metrics
        decision_metrics = {
            "valid_hosts_count": len(valid_indices),
            "total_hosts_count": len(hosts_sorted),
            "best_score": float(topsis_scores[best_local_idx]),
            "score_std": float(score_std) if len(topsis_scores) > 1 else 0.0,
            "score_range": float(score_range) if len(topsis_scores) > 1 else 0.0,
            "selected_host_metrics": {
                "node_id": hosts_sorted[selected_global_idx].node_id,
                "cpu_free": hosts_sorted[selected_global_idx].cpu_free,
                "ram_free": hosts_sorted[selected_global_idx].ram_free,
                "bw_free": hosts_sorted[selected_global_idx].bw_free,
                "utilization_after": (
                    (hosts_sorted[selected_global_idx].cpu_free - vnf_request.cpu_req) +
                    (hosts_sorted[selected_global_idx].ram_free - vnf_request.ram_req)
                ) / 200.0
            }
        }
        
        logger.info(f"Selected node: {hosts_sorted[selected_global_idx].node_id}")
        logger.info(f"TOPSIS score: {topsis_scores[best_local_idx]:.4f}")
        logger.info(f"Confidence: {confidence:.4f}")
        logger.info(f"Valid hosts: {len(valid_indices)}/{len(hosts_sorted)}")
        logger.info(f"Entropy weights: {entropy_weights_dict}")
        
        return {
            "selected_node": hosts_sorted[selected_global_idx].node_id,
            "confidence": confidence,
            "entropy_weights": entropy_weights_dict,
            "effective_weights": effective_weights_dict,
            "topsis_scores": topsis_scores_dict,
            "ranking": ranking,
            "best_nodes": ranking[:3],
            "decision_metrics": decision_metrics
        }

# ============================================================
# 4. FastAPI app
# ============================================================
app = FastAPI(title="VNF Placement API - Entropy-TOPSIS Decision Maker")
decision_maker = EntropyTOPSIS()

@app.on_event("startup")
async def startup_event():
    logger.info("Entropy-TOPSIS Decision Maker initialized")
    logger.info(f"Criteria: {list(decision_maker.criteria.keys())}")
    logger.info(f"Weight bias: {decision_maker.weight_bias}")
    logger.info("API Server ready")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_type": "Entropy-TOPSIS",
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
            model_version="Entropy-TOPSIS_v1",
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
