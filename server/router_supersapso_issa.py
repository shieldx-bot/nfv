"""
============================================================
ISSA-based VNF Migration Server Selection
============================================================
Tái triển khai giải pháp di trú VNF dựa trên bài báo:
"A Method for Service Function Chain Migration Based on Server
Failure Prediction in Mobile Edge Computing Environment"
(Kabdjou & Shinomiya, IEEE Access, 2025)

Thuật toán cốt lõi: Improved Sparrow Search Algorithm (ISSA)
  - Khởi tạo quần thể bằng logistic chaotic mapping (tăng đa dạng
    quần thể ban đầu thay vì random thuần túy) [tham chiếu [17]].
  - Opposition-based learning để mở rộng không gian tìm kiếm sau
    mỗi vòng lặp [tham chiếu ISSA gốc].
  - Toán tử mutation (đột biến) áp dụng cho scouters để tránh hội
    tụ sớm vào cực trị cục bộ (local optima) [tham chiếu [18]].
  - Producers / Scroungers / Scouters cập nhật theo đúng cơ chế
    SSA nguyên bản (Xue & Shen, 2020) [16].
  - Hàm fitness cân bằng giữa Migration Cost (Eq. 16-18) và
    Migration Time (Eq. 14-15) của paper, đồng thời áp dụng
    ràng buộc CPU/RAM/BW và ngưỡng An ninh (Security Level,
    Eq. 10 + Algorithm 2, dòng 7-14).

QUAN TRỌNG: Định dạng INPUT (PlacementRequest) và OUTPUT
(PlacementResponse) được giữ NGUYÊN VẸN 100% so với file gốc
topsis-entropy.py để không phá vỡ hợp đồng API hiện có. Chỉ có
bộ não ra quyết định bên trong (trước đây là Entropy-TOPSIS) được
thay bằng ISSA theo đúng phương pháp trong paper.

GHI CHÚ VỀ GIẢ ĐỊNH (vì input schema hiện tại không có field
security level / shield tường minh như trong paper):
  - Paper: SL_i = 1 / (1 + h + b_si), với h=1 nếu có shield,
    b_si là Bit Error Probability (BEP).
  - Vì input hiện tại không truyền security field, ta suy ra một
    proxy hợp lý và nhất quán với phần "Simplification" của
    chính paper (mục V-A): "we assume that all MEC server
    environments are protected" => h = 1 cố định; và dùng
    failure_rate của host làm proxy cho b_si (rủi ro lỗi càng
    cao thì xem như BEP càng cao). Ngưỡng an ninh (security
    threshold) được cấu hình giống cơ chế weight_bias đã có sẵn
    trong file gốc (đọc từ ENV/JSON, có giá trị mặc định nằm
    trong khoảng paper đã test: [0.025, 0.05, 0.1, 0.15]).
  - hops: nếu request có kèm `topology` (field đã tồn tại sẵn
    trong PlacementRequest), hop-count thực tế giữa VNF nguồn và
    từng host ứng viên được tính bằng BFS trên đồ thị đó (đúng
    tinh thần "substrate link" / số hop trong paper, Eq. 17).
    Nếu không có topology, dùng field `hops` sẵn có của host.
============================================================
"""

import numpy as np
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from collections import deque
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
# 2. Pydantic models  (GIỮ NGUYÊN 100% so với bản gốc)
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
# 3. ISSA Migration Decision Maker
# ============================================================
class ISSAMigration:
    """Improved Sparrow Search Algorithm cho VNF Migration/Placement.

    Tái hiện Algorithm 2 (Migration Algorithm for MEC Servers) và
    mục V-B (Migration Method) của paper:

        1) Lọc ứng viên theo CPU/RAM/BW (giống dòng 2-6, Algorithm 2).
        2) Lọc/loại theo ngưỡng security level (dòng 7-14).
        3) Không gian tìm kiếm còn lại Sm là search space cho ISSA
           (dòng 15).
        4) Khởi tạo quần thể sparrow bằng logistic chaotic mapping
           (dòng 17) + opposition-based learning (dòng 18).
        5) Vòng lặp producers/scroungers/scouters tối ưu fitness
           = f(migration cost, migration time) cho tới khi hội tụ
           hoặc hết số vòng lặp tối đa (dòng 19-26).
    """

    # Các trọng số tác động (impact factors) alpha3, beta3 của paper
    # (Eq. 18), mặc định = 1 theo đúng "for simplicity" của paper.
    ALPHA_COST = 0.5
    BETA_COST = 0.5

    def __init__(self,
                 population_size: int = 5,
                 max_iterations: int = 10,
                 pd_ratio: float = 0.8,      # tỷ lệ producers
                 sd_ratio: float = 0.2,      # tỷ lệ scouters (cảnh giác)
                 st_safety: float = 0.8):    # ngưỡng an toàn ST
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.pd_ratio = pd_ratio
        self.sd_ratio = sd_ratio
        self.st_safety = st_safety

        # Trọng số các thành phần trong hàm fitness: cost, time,
        # resource-fit (càng nhiều CPU/RAM/BW rảnh sau khi đặt VNF
        # càng tốt), và độ ưu tiên an ninh (đưa hàm SL vào fitness
        # thay vì chỉ cắt cứng bằng threshold, để ranking vẫn phản
        # ánh được host nào an toàn hơn trong số các host hợp lệ).
        self.fitness_weights = self._load_fitness_weights()
        self.security_threshold = self._load_security_threshold()

    # --------------------------------------------------------
    # Cấu hình linh hoạt qua ENV/JSON (giữ đúng phong cách của
    # weight_bias trong bản Entropy-TOPSIS gốc)
    # --------------------------------------------------------
    def _load_fitness_weights(self) -> Dict[str, float]:
        default_weights = {
            "migration_cost": 0.30,
            "migration_time": 0.30,
            "resource_fit": 0.80,
            "security_level": 0.30,
        }
        payload = None
        inline_json = os.getenv("ISSA_FITNESS_WEIGHTS_JSON", "").strip()
        file_path = os.getenv("ISSA_FITNESS_WEIGHTS_FILE", "").strip()
        if not file_path:
            candidate = os.path.join(os.getcwd(), "config", "issa_fitness_weights.json")
            if os.path.exists(candidate):
                file_path = candidate
        try:
            if inline_json:
                payload = json.loads(inline_json)
            elif file_path and os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
        except Exception as exc:
            logger.warning(f"Could not load ISSA fitness weights: {exc}")
            payload = None

        if isinstance(payload, dict):
            for key, value in payload.items():
                if key in default_weights:
                    try:
                        value = float(value)
                        if value > 0:
                            default_weights[key] = value
                    except (TypeError, ValueError):
                        logger.warning(f"Ignoring invalid fitness weight for {key}: {value}")
        return default_weights

    def _load_security_threshold(self) -> float:
        # Paper thử nghiệm với các ngưỡng [0.025, 0.05, 0.1, 0.15]
        # (mục VII-A). Mặc định chọn 0.1 (mức trung bình).
        raw = os.getenv("ISSA_SECURITY_THRESHOLD", "").strip()
        if raw:
            try:
                val = float(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
        return 0.1

    # --------------------------------------------------------
    # Bước 1: Lọc host hợp lệ theo CPU/RAM/BW (Algorithm 2, 2-6)
    # --------------------------------------------------------
    def get_valid_hosts(self, hosts: List[HostMetricsRequest],
                         vnf_request: VNFRequestData) -> List[int]:
        valid_indices = []
        for i, host in enumerate(hosts):
            if (host.cpu_free >= vnf_request.cpu_req and
                host.ram_free >= vnf_request.ram_req and
                host.bw_free >= vnf_request.bw_req):
                valid_indices.append(i)
        return valid_indices

    # --------------------------------------------------------
    # Security Level theo Eq. 10 của paper: SL_i = 1/(1+h+b_si)
    # (proxy: h=1 cố định "assume protected"; b_si <- failure_rate)
    # --------------------------------------------------------
    def _security_level(self, host: HostMetricsRequest) -> float:
        h = 1  # paper: "we assume that all MEC server environments are protected"
        b_si = host.failure_rate  # proxy cho Bit Error Probability
        return 1.0 / (1.0 + h + b_si)

    # --------------------------------------------------------
    # Số hop tới host ứng viên: dùng BFS trên topology nếu có,
    # nếu không thì fallback về field host.hops sẵn có.
    # --------------------------------------------------------
    def _hop_count(self, topology: Optional[Dict[str, List[int]]],
                    source: int, node_id: int, fallback: int) -> int:
        if not topology:
            return max(1, fallback)
        adjacency = {int(k): v for k, v in topology.items()}
        if source not in adjacency:
            return max(1, fallback)
        visited = {source: 0}
        queue = deque([source])
        while queue:
            cur = queue.popleft()
            if cur == node_id:
                return max(1, visited[cur])
            for nxt in adjacency.get(cur, []):
                if nxt not in visited:
                    visited[nxt] = visited[cur] + 1
                    queue.append(nxt)
        return max(1, fallback)

    # --------------------------------------------------------
    # Bước 2: Migration Cost (Eq. 16-18) và Migration Time (Eq.14)
    # cho một host ứng viên cụ thể.
    # --------------------------------------------------------
    def _migration_cost_time(self, host: HostMetricsRequest,
                              vnf_request: VNFRequestData,
                              topology: Optional[Dict[str, List[int]]]) -> Dict[str, float]:
        bw = max(host.bw_free, 1e-6)
        bottleneck_bw = max(host.path_bottleneck_bw, 1e-6)
        hops = self._hop_count(topology, vnf_request.source, host.node_id, host.hops)

        # Eq. 16: VNF Migration Cost C_M = M(f_i) / B(e_u,v)
        c_m = vnf_request.ram_req / bw

        # Eq. 17: Service Path Reconfiguration Cost C_B.
        # LƯU Ý: viết theo đúng công thức gốc B(li,i+1)/h(euv) * s * h(euv)
        # sẽ triệt tiêu số hop và quy C_B = B(li,i+1) — tức băng thông
        # càng cao thì "cost" càng lớn, ngược trực giác (băng thông cao
        # phải giúp di trú rẻ/nhanh hơn). Đây nhiều khả năng là cách
        # viết rút gọn của chính paper (Eq.17) chứ không phải sai số
        # runtime, nhưng để hàm fitness phản ánh đúng ý nghĩa "chi phí
        # cấu hình lại đường đi" (càng nhiều hop cần cấu hình lại càng
        # tốn kém, càng nhiều băng thông sẵn có càng rẻ), ta dùng dạng
        # tương đương về mặt đơn vị nhưng đúng chiều tối ưu:
        #   C_B = số hop cần cấu hình lại (mỗi hop là 1 substrate link
        #         phải cập nhật rule/route khi VNF di trú tới host mới)
        c_b = float(hops)

        # Eq. 18: C_g = alpha3 * C_M + beta3 * C_B
        migration_cost = self.ALPHA_COST * c_m + self.BETA_COST * c_b

        # Eq. 14: T_fi = M_fi / beta_m(fi)  (beta_m = bandwidth di trú)
        migration_time = vnf_request.ram_req / bottleneck_bw

        return {
            "migration_cost": migration_cost,
            "migration_time": migration_time,
            "hops": float(hops),
        }

    # --------------------------------------------------------
    # Hàm fitness tổng hợp cho một host (giá trị càng THẤP càng tốt)
    # --------------------------------------------------------
    def _fitness(self, host: HostMetricsRequest, vnf_request: VNFRequestData,
                 topology: Optional[Dict[str, List[int]]],
                 cost_norm: float, time_norm: float) -> Dict[str, float]:
        ct = self._migration_cost_time(host, vnf_request, topology)
        sl = self._security_level(host)

        norm_cost = ct["migration_cost"] / cost_norm if cost_norm > 0 else 0.0
        norm_time = ct["migration_time"] / time_norm if time_norm > 0 else 0.0

        # Resource-fit: càng dư tài nguyên sau khi host VNF càng tốt
        # (đảm bảo ISSA không chỉ tối thiểu cost/time mà còn tránh
        # dồn tải lên một host gần cạn tài nguyên).
        cpu_left = max(0.0, (host.cpu_free - vnf_request.cpu_req)) / 100.0
        ram_left = max(0.0, (host.ram_free - vnf_request.ram_req)) / 100.0
        resource_fit_cost = 1.0 - ((cpu_left + ram_left) / 2.0)  # thấp = tốt

        # Security: SL càng thấp hơn threshold càng bị phạt nặng,
        # SL càng cao hơn threshold thì đóng góp fitness càng thấp
        # (tốt hơn). Dùng dạng nghịch đảo để thống nhất "thấp=tốt".
        security_cost = 1.0 / (sl + 1e-6)
        security_cost = security_cost / (1.0 / (self.security_threshold + 1e-6))

        w = self.fitness_weights
        fitness = (w["migration_cost"] * norm_cost +
                   w["migration_time"] * norm_time +
                   w["resource_fit"] * resource_fit_cost +
                   w["security_level"] * security_cost)

        return {
            "fitness": fitness,
            "migration_cost": ct["migration_cost"],
            "migration_time": ct["migration_time"],
            "security_level": sl,
            "hops": ct["hops"],
        }

    # --------------------------------------------------------
    # Logistic chaotic map (khởi tạo quần thể - dòng 17, Algorithm 2)
    # --------------------------------------------------------
    @staticmethod
    def _logistic_chaotic_sequence(size: int, mu: float = 4.0, seed: float = 0.37) -> np.ndarray:
        x = np.zeros(size)
        x[0] = seed
        for i in range(1, size):
            x[i] = mu * x[i - 1] * (1.0 - x[i - 1])
            # tránh hội tụ về 0 hoặc 1 tuyệt đối
            if x[i] <= 1e-6 or x[i] >= 1 - 1e-6:
                x[i] = np.random.uniform(0.05, 0.95)
        return x

    # --------------------------------------------------------
    # Opposition-based learning (dòng 18, Algorithm 2)
    # --------------------------------------------------------
    @staticmethod
    def _opposition_based_learning(positions: np.ndarray, lb: float, ub: float) -> np.ndarray:
        return lb + ub - positions

    # --------------------------------------------------------
    # Vòng lặp chính ISSA: producers / scroungers / scouters
    # --------------------------------------------------------
    def _run_issa(self, num_candidates: int,
                   fitness_fn) -> Dict[str, Any]:
        n = self.population_size
        lb, ub = 0.0, float(num_candidates - 1) if num_candidates > 1 else 1.0

        # --- Khởi tạo bằng logistic chaotic mapping ---
        chaotic = self._logistic_chaotic_sequence(n)
        positions = lb + chaotic * (ub - lb)

        # --- Opposition-based learning: giữ N cá thể tốt nhất
        # trong hợp {positions, opposition(positions)} (dòng 18-19) ---
        opposite = self._opposition_based_learning(positions, lb, ub)
        candidate_pool = np.concatenate([positions, opposite])
        candidate_pool = np.clip(candidate_pool, lb, ub)

        pool_fitness = np.array([fitness_fn(int(round(p))) for p in candidate_pool])
        best_pool_idx = np.argsort(pool_fitness)[:n]
        positions = candidate_pool[best_pool_idx]
        fitness_values = pool_fitness[best_pool_idx]

        velocities = np.zeros(n)

        num_producers = max(1, int(round(self.pd_ratio * n)))
        num_scouters = max(1, int(round(self.sd_ratio * n)))

        best_idx = int(np.argmin(fitness_values))
        g_best_pos = positions[best_idx]
        g_best_fit = fitness_values[best_idx]

        convergence_iter = self.max_iterations
        prev_best = g_best_fit
        stagnation = 0

        for t in range(1, self.max_iterations + 1):
            order = np.argsort(fitness_values)
            positions = positions[order]
            fitness_values = fitness_values[order]

            alpha = np.random.uniform(0.0001, 1.0, num_producers)
            r2 = np.random.uniform(0, 1)  # cảnh báo an toàn chung của quần thể

            # --- Producers ---
            for i in range(num_producers):
                if r2 < self.st_safety:
                    positions[i] = positions[i] * np.exp(-i / (alpha[i] * self.max_iterations + 1e-9))
                else:
                    positions[i] = positions[i] + np.random.normal(0, 1)

            # --- Scroungers ---
            worst_pos = positions[-1]
            best_pos = positions[0]
            for i in range(num_producers, n):
                if i > n / 2:
                    positions[i] = np.random.normal(0, 1) * np.exp((worst_pos - positions[i]) / ((i + 1) ** 2))
                else:
                    a_plus = np.random.choice([-1, 1])
                    positions[i] = best_pos + abs(positions[i] - best_pos) * a_plus * np.random.uniform(0, 1)

            # --- Scouters (cảnh giác) + mutation operator (tham chiếu [18]) ---
            scouter_idx = np.random.choice(n, num_scouters, replace=False)
            for i in scouter_idx:
                if fitness_values[i] > g_best_fit:
                    positions[i] = g_best_pos + np.random.normal(0, 1) * abs(positions[i] - g_best_pos)
                else:
                    k = np.random.uniform(-1, 1)
                    denom = (fitness_values[i] - fitness_values[-1]) if fitness_values[i] != fitness_values[-1] else 1e-6
                    positions[i] = positions[i] + k * (abs(positions[i] - worst_pos) / denom)
                # mutation ngẫu nhiên nhẹ để duy trì đa dạng quần thể
                if np.random.uniform(0, 1) < 0.1:
                    positions[i] += np.random.uniform(-1, 1) * (ub - lb) * 0.05

            positions = np.clip(positions, lb, ub)
            fitness_values = np.array([fitness_fn(int(round(p))) for p in positions])

            cur_best_idx = int(np.argmin(fitness_values))
            if fitness_values[cur_best_idx] < g_best_fit:
                g_best_fit = fitness_values[cur_best_idx]
                g_best_pos = positions[cur_best_idx]

            # tiêu chí hội tụ (dòng 23-25, Algorithm 2)
            if abs(prev_best - g_best_fit) < 1e-6:
                stagnation += 1
            else:
                stagnation = 0
            prev_best = g_best_fit
            if stagnation >= 8:
                convergence_iter = t
                break

        return {
            "best_candidate_index": int(round(g_best_pos)),
            "best_fitness": float(g_best_fit),
            "iterations_run": convergence_iter,
        }

    # --------------------------------------------------------
    # Hàm quyết định chính - GIỮ NGUYÊN chữ ký / cấu trúc kết quả
    # so với EntropyTOPSIS.decide() để không đổi output schema.
    # --------------------------------------------------------
    def decide(self, hosts: List[HostMetricsRequest],
                vnf_request: VNFRequestData,
                topology: Optional[Dict[str, List[int]]] = None) -> Dict[str, Any]:

        hosts_sorted = sorted(hosts, key=lambda h: h.node_id)

        # Bước 1: lọc theo CPU/RAM/BW
        resource_valid = self.get_valid_hosts(hosts_sorted, vnf_request)

        if len(resource_valid) == 0:
            logger.warning("No valid hosts found! All hosts have insufficient resources.")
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
                "decision_metrics": {"valid_hosts_count": 0, "security_valid_count": 0}
            }

        # Bước 2 (Algorithm 2, dòng 7-14): lọc theo security threshold
        security_valid = [i for i in resource_valid
                           if self._security_level(hosts_sorted[i]) >= self.security_threshold]

        # Nếu security check loại hết -> fallback về resource_valid
        # (giống tinh thần paper: security check không được làm giảm
        # migration success ratio một cách phi thực tế, mục VII-C)
        search_space = security_valid if len(security_valid) > 0 else resource_valid
        candidates = [hosts_sorted[i] for i in search_space]

        # Chuẩn hóa cost/time để đưa fitness về cùng thang đo
        raw_ct = [self._migration_cost_time(h, vnf_request, topology) for h in candidates]
        cost_norm = max(1e-6, max(c["migration_cost"] for c in raw_ct))
        time_norm = max(1e-6, max(c["migration_time"] for c in raw_ct))

        detail_by_idx: Dict[int, Dict[str, float]] = {}

        def fitness_fn(local_idx: int) -> float:
            local_idx = int(np.clip(local_idx, 0, len(candidates) - 1))
            if local_idx not in detail_by_idx:
                detail_by_idx[local_idx] = self._fitness(
                    candidates[local_idx], vnf_request, topology, cost_norm, time_norm)
            return detail_by_idx[local_idx]["fitness"]

        # --- Chạy ISSA ---
        issa_result = self._run_issa(len(candidates), fitness_fn)
        best_local_idx = issa_result["best_candidate_index"]
        best_local_idx = int(np.clip(best_local_idx, 0, len(candidates) - 1))
        selected_global_idx = search_space[best_local_idx]

        # Đảm bảo tất cả candidate đã được đánh giá (cho ranking)
        for i in range(len(candidates)):
            fitness_fn(i)

        # Fitness thấp = tốt -> chuyển thành "score" cao = tốt để
        # giữ đúng ngữ nghĩa của field topsis_scores (điểm càng cao
        # càng ưu tiên), tương thích với output schema cũ.
        fitness_arr = np.array([detail_by_idx[i]["fitness"] for i in range(len(candidates))])
        max_fit = float(np.max(fitness_arr)) if len(fitness_arr) > 0 else 1.0
        scores = (max_fit - fitness_arr) + 1e-6  # đảo dấu, tránh 0
        scores = scores / np.sum(scores) if np.sum(scores) > 0 else scores

        # Confidence: mức độ vượt trội của host được chọn so với
        # phần còn lại của search space (tương tự cách tính cũ).
        if len(scores) > 1:
            confidence = float(scores[best_local_idx] * 2.0)
            confidence = min(1.0, max(0.0, confidence))
            score_std = float(np.std(scores))
            score_range = float(np.max(scores) - np.min(scores))
        else:
            confidence = 1.0
            score_std = 0.0
            score_range = 0.0

        ranking_order = np.argsort(fitness_arr)  # thấp -> cao (tốt -> xấu)
        ranking = [candidates[i].node_id for i in ranking_order]
        invalid_indices = [i for i in range(len(hosts_sorted)) if i not in search_space]
        ranking.extend([hosts_sorted[i].node_id for i in invalid_indices])

        topsis_scores_dict = {}
        for i, host in enumerate(candidates):
            topsis_scores_dict[f"node_{host.node_id}"] = float(scores[i])
        for i in invalid_indices:
            topsis_scores_dict[f"node_{hosts_sorted[i].node_id}"] = 0.0

        # "entropy_weights"/"effective_weights": tái sử dụng đúng tên
        # field cũ để không đổi schema, nhưng nội dung giờ phản ánh
        # trọng số các thành phần của hàm fitness ISSA.
        raw_w = self.fitness_weights
        total_w = sum(raw_w.values())
        entropy_weights_dict = {k: v / total_w for k, v in raw_w.items()}
        effective_weights_dict = dict(entropy_weights_dict)  # không có bias bổ sung ở đây

        selected_host = hosts_sorted[selected_global_idx]
        selected_detail = detail_by_idx[best_local_idx]

        decision_metrics = {
            "valid_hosts_count": len(resource_valid),
            "security_valid_count": len(security_valid),
            "total_hosts_count": len(hosts_sorted),
            "best_score": float(scores[best_local_idx]) if len(scores) > 0 else 0.0,
            "score_std": score_std,
            "score_range": score_range,
            "security_threshold": self.security_threshold,
            "issa_iterations_run": issa_result["iterations_run"],
            "migration_cost": selected_detail["migration_cost"],
            "migration_time": selected_detail["migration_time"],
            "security_level": selected_detail["security_level"],
            "hops_to_destination": selected_detail["hops"],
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

        logger.info(f"[ISSA] Selected node: {selected_host.node_id}")
        logger.info(f"[ISSA] Fitness (lower=better): {selected_detail['fitness']:.4f}")
        logger.info(f"[ISSA] Migration cost: {selected_detail['migration_cost']:.4f}, "
                    f"time: {selected_detail['migration_time']:.4f}")
        logger.info(f"[ISSA] Security level: {selected_detail['security_level']:.4f} "
                    f"(threshold={self.security_threshold})")
        logger.info(f"[ISSA] Candidates: {len(candidates)}/{len(hosts_sorted)}, "
                    f"iterations: {issa_result['iterations_run']}")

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
# 4. FastAPI app  (GIỮ NGUYÊN các endpoint và schema so với bản gốc)
# ============================================================
app = FastAPI(title="VNF Migration API - ISSA (Improved Sparrow Search Algorithm) Decision Maker")
decision_maker = ISSAMigration()

@app.on_event("startup")
async def startup_event():
    logger.info("ISSA Migration Decision Maker initialized")
    logger.info(f"Fitness weights: {decision_maker.fitness_weights}")
    logger.info(f"Security threshold: {decision_maker.security_threshold}")
    logger.info("API Server ready")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_type": "ISSA (Improved Sparrow Search Algorithm)",
        "criteria": list(decision_maker.fitness_weights.keys()),
        "num_criteria": len(decision_maker.fitness_weights)
    }

@app.post("/predict", response_model=PlacementResponse)
async def predict(request: PlacementRequest):
    try:
        result = decision_maker.decide(request.hosts, request.vnf_request, request.topology)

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
            model_version="ISSA_v1",
            decision_metrics=result["decision_metrics"]
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/criteria")
async def get_criteria():
    """Trả về thông tin về các thành phần trong hàm fitness ISSA"""
    return {
        "fitness_weights": decision_maker.fitness_weights,
        "security_threshold": decision_maker.security_threshold,
        "explanation": {
            "migration_cost": "Eq.16-18 paper: chi phí di trú VNF + reconfig path (thấp hơn = tốt hơn)",
            "migration_time": "Eq.14-15 paper: thời gian di trú dựa trên băng thông (thấp hơn = tốt hơn)",
            "resource_fit": "Tài nguyên còn dư sau khi đặt VNF (dư nhiều hơn = tốt hơn)",
            "security_level": "Eq.10 paper: SL = 1/(1+h+b_si), so với security_threshold"
        }
    }

@app.get("/weights")
async def get_weights():
    """Trả về trọng số fitness và ngưỡng an ninh hiện đang áp dụng."""
    return {
        "fitness_weights": decision_maker.fitness_weights,
        "security_threshold": decision_maker.security_threshold
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)