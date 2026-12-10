# router.py - VNF Placement API dựa trên DBN (Deep Belief Network) Prediction
#             + Tabu Search Migration Optimization
#
# Khôi phục lại đúng 2 cấu phần cốt lõi của bài báo:
#   "Virtual Network Function Migration Based on Dynamic Resource
#    Requirements Prediction" (L. Tang et al., IEEE Access, vol.7, 2019)
#
#   1) DBN (2 RBM xếp chồng + lớp hồi quy multi-task) để dự đoán nhu cầu
#      CPU/RAM/BW ở slot t+1 dựa trên d slot lịch sử gần nhất, học online
#      (single-sample CD-k) có hỗ trợ bởi offline pretraining, learning
#      rate thích nghi (Section IV).
#   2) TPGDM-DBN (Algorithm 1 & 2): thuật toán tham lam topology-aware chọn
#      node đích dựa trên mô hình chi phí hệ thống C_tot = α·C_M + β·C_B
#      (Section III.C, V.A).
#   3) TADM-DBN (Algorithm 3): Tabu Search dùng lời giải TPGDM-DBN làm lời
#      giải khởi tạo, tối ưu thêm bằng exchange-neighborhood + tabu list +
#      aspiration criterion (Section V.B).
#
# QUAN TRỌNG: định dạng input/output (các Pydantic model HostMetricsRequest,
# VNFRequestData, PlacementRequest, PlacementResponse) và các endpoint HTTP
# (/health, /predict, /criteria, /weights) được GIỮ NGUYÊN 100% so với bản
# router Entropy-TOPSIS trước đó. Chỉ bộ máy ra quyết định bên trong (trước
# đây là EntropyTOPSIS) được thay bằng DBNTabuPlacementEngine.
#
# Các trường entropy_weights / effective_weights / topsis_scores trong
# response được TÁI SỬ DỤNG (không đổi tên/đổi kiểu) để giữ khả năng tương
# thích ngược cho các client hiện có, nhưng nay mang ý nghĩa mới:
#   - entropy_weights / effective_weights -> hệ số α (migration overhead) và
#     β (bandwidth overhead) đang dùng trong hàm chi phí hệ thống C_tot.
#   - topsis_scores -> điểm phù hợp (suitability, cao hơn = tốt hơn) được
#     suy ra từ chi phí hệ thống C_tot mà TPGDM-DBN/TADM-DBN tính cho từng
#     node (KHÔNG còn là điểm TOPSIS thuần tuý).

import threading
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import logging

# ============================================================
# 1. Cấu hình logging
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================
# 2. Pydantic models - GIỮ NGUYÊN so với router gốc (KHÔNG đổi input/output)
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
# 3. RBM (Restricted Boltzmann Machine) - khối xây dựng của DBN
#    CD-k (Hinton, [34]) + adaptive learning rate (Section IV.D)
# ============================================================
class RBM:
    """Một RBM: lớp visible v <-> lớp hidden h, năng lượng E(v,h) = -a^T v
    - b^T h - h^T w v (Eq.9). Huấn luyện bằng Contrastive Divergence CD-k
    (Eq.13-17)."""

    def __init__(self, n_visible: int, n_hidden: int, seed: Optional[int] = None):
        rng = np.random.default_rng(seed)
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.w = rng.normal(0, 0.05, size=(n_visible, n_hidden))
        self.a = np.zeros(n_visible)   # bias lớp visible
        self.b = np.zeros(n_hidden)    # bias lớp hidden
        self.lr = 1e-3                 # learning rate xi ban đầu (sẽ tự thích nghi)
        self._prev_recon_err: Optional[float] = None

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def prop_up(self, v: np.ndarray) -> np.ndarray:
        """P(h=1|v) - Eq.(18)."""
        return self._sigmoid(self.b + v @ self.w)

    def prop_down(self, h: np.ndarray) -> np.ndarray:
        """P(v=1|h) - Eq.(19)."""
        return self._sigmoid(self.a + h @ self.w.T)

    def contrastive_divergence(self, v0: np.ndarray, k: int = 1) -> float:
        """CD-k: cập nhật w, a, b theo Eq.(15)-(17) cho một (hoặc một batch nhỏ)
        sample v0. Trả về lỗi tái tạo (reconstruction error) để adaptive lr dùng."""
        v0 = np.atleast_2d(v0)
        ph0 = self.prop_up(v0)
        h_sample = (np.random.random(ph0.shape) < ph0).astype(np.float64)

        vk, hk = v0, h_sample
        for _ in range(k):
            vk = self.prop_down(hk)      # Gibbs sampling (mean-field)
            hk = self.prop_up(vk)

        dw = (v0.T @ ph0 - vk.T @ hk) / v0.shape[0]
        da = np.mean(v0 - vk, axis=0)
        db = np.mean(ph0 - hk, axis=0)

        self.w += self.lr * dw
        self.a += self.lr * da
        self.b += self.lr * db

        recon_err = float(np.mean((v0 - vk) ** 2))
        self._update_adaptive_lr(recon_err)
        return recon_err

    def _update_adaptive_lr(self, recon_err: float) -> None:
        """Section IV.D: nếu lỗi tái tạo giảm -> tăng xi (x1.2); nếu tăng ->
        giảm xi (x0.8), giúp RBM hội tụ nhanh hơn."""
        if self._prev_recon_err is not None:
            if recon_err < self._prev_recon_err:
                self.lr = min(self.lr * 1.2, 0.05)
            else:
                self.lr = max(self.lr * 0.8, 1e-5)
        self._prev_recon_err = recon_err

    def transform(self, v: np.ndarray) -> np.ndarray:
        return self.prop_up(np.atleast_2d(v))


# ============================================================
# 4. DBN dự đoán nhu cầu tài nguyên (2 RBM + multi-task regression layer)
#    Section IV.A-C, IV.E (offline training + online learning)
# ============================================================
class DBNResourcePredictor:
    """
    Dự đoán {CPU, RAM, BW} utilization ở slot t+1 cho từng host, dựa trên
    d slot lịch sử gần nhất X_t, X_{t-1}, ..., X_{t-d+1} (mẫu Oj trong
    paper). Áp dụng chế độ multi-task learning (MTL, Section IV.A): 3 đầu
    ra (CPU/RAM/BW) chia sẻ chung 2 lớp RBM ẩn.

    Học online (single-sample, Section IV.E - Step 2,3): mỗi khi có quan sát
    mới cho một host, DBN cập nhật trọng số bằng CD-k (RBM) + backprop tinh
    chỉnh (fine-tuning) lớp hồi quy, dùng sliding window (Step 3) để giữ
    kích thước mẫu cố định là d.
    """

    def __init__(self, d_slots: int = 5, n_features: int = 3,
                 h1: int = 16, h2: int = 8, seed: int = 42):
        self.d = d_slots
        self.n_features = n_features  # cpu_util, mem_util, bw_util
        n_visible = self.d * self.n_features

        self.rbm1 = RBM(n_visible, h1, seed=seed)
        self.rbm2 = RBM(h1, h2, seed=seed + 1)

        rng = np.random.default_rng(seed + 2)
        self.w_out = rng.normal(0, 0.05, size=(h2, n_features))
        self.b_out = np.zeros(n_features)
        self.out_lr = 5e-3

        # Sliding window lịch sử cho từng host (đảm bảo kích thước mẫu = d)
        self._history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.d))

        # Offline training (Section IV.E - Step 1): pretrain trên dữ liệu
        # tổng hợp mô phỏng đặc tính tuần hoàn + bursty giống Section VI.A
        # (chồng tín hiệu sin/cos + nhiễu Poisson) để khởi tạo tham số theta
        # = (w, a, b) hợp lý thay vì hoàn toàn ngẫu nhiên.
        self._offline_pretrain()

    # ---------- Offline training ----------
    def _offline_pretrain(self, n_batches: int = 30, batch_size: int = 8) -> None:
        rng = np.random.default_rng(7)
        t = np.linspace(0, 8 * np.pi, 400)
        cpu = np.clip(0.5 + 0.3 * np.sin(t) + 0.02 * rng.poisson(1, size=t.shape), 0.01, 0.99)
        mem = np.clip(0.5 + 0.25 * np.cos(t * 1.1) + 0.02 * rng.poisson(1, size=t.shape), 0.01, 0.99)
        bw = np.clip(0.5 + 0.2 * np.sin(t * 0.7 + 1) + 0.02 * rng.poisson(1, size=t.shape), 0.01, 0.99)
        seq = np.stack([cpu, mem, bw], axis=1)

        for _ in range(n_batches):
            idx = rng.integers(0, len(seq) - self.d - 1, size=batch_size)
            for i in idx:
                window = seq[i:i + self.d].flatten()
                target = seq[i + self.d]
                self.rbm1.contrastive_divergence(window, k=1)
                feat1 = self.rbm1.transform(window)
                self.rbm2.contrastive_divergence(feat1, k=1)
                self._finetune_step(window, target)

    # ---------- Forward pass qua toàn bộ DBN + lớp hồi quy ----------
    def _forward(self, window_vec: np.ndarray):
        h1 = self.rbm1.transform(window_vec)
        h2 = self.rbm2.transform(h1)
        out = 1.0 / (1.0 + np.exp(-np.clip(h2 @ self.w_out + self.b_out, -30, 30)))
        return h1, h2, out

    # ---------- Fine-tuning bằng backpropagation (Section IV.C, cuối) ----------
    def _finetune_step(self, window_vec: np.ndarray, target: np.ndarray) -> float:
        window_vec = np.atleast_2d(window_vec)
        target = np.atleast_2d(target)
        h1, h2, out = self._forward(window_vec)
        err = out - target
        d_out = err * out * (1 - out)
        grad_w_out = h2.T @ d_out
        grad_b_out = np.mean(d_out, axis=0)
        self.w_out -= self.out_lr * grad_w_out
        self.b_out -= self.out_lr * grad_b_out
        return float(np.mean(err ** 2))

    # ---------- Online learning + dự đoán (Section IV.E - Step 2-4) ----------
    def observe_and_predict(self, node_id: int, cpu_util: float,
                             mem_util: float, bw_util: float) -> Dict[str, float]:
        """
        Cập nhật sliding window của host `node_id` với quan sát hiện tại và
        trả về dự đoán DBN cho slot kế tiếp (t+1). Khi chưa tích luỹ đủ d
        slot lịch sử (giai đoạn "làm nóng"), dùng dự đoán persistence
        (= giá trị hiện tại) làm baseline, vẫn hợp lý về mặt vận hành.
        """
        hist = self._history[node_id]
        cur = np.array([cpu_util, mem_util, bw_util], dtype=np.float64)

        if len(hist) == self.d:
            window_vec = np.concatenate(list(hist))
            # Online learning: CD-k single-sample (Eq.15-17) + fine-tuning
            self.rbm1.contrastive_divergence(window_vec, k=1)
            feat1 = self.rbm1.transform(window_vec)
            self.rbm2.contrastive_divergence(feat1, k=1)
            self._finetune_step(window_vec, cur)

            _, _, pred = self._forward(window_vec)
            pred = pred.flatten()
        else:
            pred = cur.copy()

        hist.append(cur)
        return {
            "cpu_pred": float(np.clip(pred[0], 0.0, 1.0)),
            "mem_pred": float(np.clip(pred[1], 0.0, 1.0)),
            "bw_pred": float(np.clip(pred[2], 0.0, 1.0)),
            "history_len": len(hist),
        }


# ============================================================
# 5. Engine ra quyết định: TPGDM-DBN (greedy topology-aware, Algorithm 1&2)
#    + TADM-DBN (Tabu Search, Algorithm 3)
# ============================================================
class DBNTabuPlacementEngine:
    """
    Thay thế EntropyTOPSIS trước đây. Quy trình (giống Fig.4 trong paper):

        [monitoring] -> DBN prediction -> [ngưỡng gamma_C/M/B] -> nếu vượt
        ngưỡng dự đoán -> TPGDM-DBN chọn lời giải ban đầu bằng tham lam
        topology-aware (Algorithm 1, 2) -> TADM-DBN tinh chỉnh bằng Tabu
        Search (Algorithm 3) -> selected_node.
    """

    def __init__(self, d_slots: int = 5,
                 gamma_cpu: float = 0.85, gamma_mem: float = 0.85, gamma_bw: float = 0.85,
                 alpha: float = 0.5, beta: float = 0.5,
                 tabu_tenure: int = 3, max_tabu_iterations: int = 25):
        self.predictor = DBNResourcePredictor(d_slots=d_slots)

        # Ngưỡng tài nguyên (gamma_C, gamma_M, gamma_B) - Eq.(2)
        self.gamma_c = gamma_cpu
        self.gamma_m = gamma_mem
        self.gamma_b = gamma_bw

        # Hệ số hàm chi phí hệ thống C_tot = alpha*C_M + beta*C_B - Eq.(6)
        self.alpha = alpha
        self.beta = beta

        self.tabu_tenure = tabu_tenure
        self.max_tabu_iterations = max_tabu_iterations

        # Giữ tương thích ngược cho endpoint /criteria, /weights
        self.criteria = {
            'cpu_free': {'type': 'benefit'},
            'ram_free': {'type': 'benefit'},
            'bw_free': {'type': 'benefit'},
            'failure_rate': {'type': 'cost'},
            'latency': {'type': 'cost'},
            'queue_length': {'type': 'cost'},
            'expected_wait_time': {'type': 'cost'},
            'timeout_rate': {'type': 'cost'},
            'energy_efficiency': {'type': 'benefit'},
            'fragmentation': {'type': 'cost'},
            'path_bottleneck_bw': {'type': 'benefit'},
        }
        self.weight_bias = {
            "migration_overhead(alpha)": self.alpha,
            "bandwidth_overhead(beta)": self.beta,
        }
        self._lock = threading.Lock()

    # ---------- Bước 1: DBN dự đoán cho mọi host ----------
    def _predict_hosts(self, hosts: List[HostMetricsRequest]) -> Dict[int, Dict[str, float]]:
        preds = {}
        for h in hosts:
            cpu_util = 1.0 - h.cpu_free / 100.0
            mem_util = 1.0 - h.ram_free / 100.0
            bw_util = 1.0 - h.bw_free / 100.0
            preds[h.node_id] = self.predictor.observe_and_predict(h.node_id, cpu_util, mem_util, bw_util)
        return preds

    # ---------- Bước 2: lọc host khả dụng theo dự đoán (Eq.2) ----------
    def _filter_valid(self, hosts: List[HostMetricsRequest],
                       preds: Dict[int, Dict[str, float]],
                       vnf: VNFRequestData) -> List[HostMetricsRequest]:
        valid = []
        for h in hosts:
            p = preds[h.node_id]
            cpu_after = p["cpu_pred"] + (vnf.cpu_req / 100.0)
            mem_after = p["mem_pred"] + (vnf.ram_req / 100.0)
            bw_after = p["bw_pred"] + (vnf.bw_req / 100.0)

            free_now_ok = (h.cpu_free >= vnf.cpu_req and
                           h.ram_free >= vnf.ram_req and
                           h.bw_free >= vnf.bw_req)
            predicted_ok = (cpu_after < self.gamma_c and
                            mem_after < self.gamma_m and
                            bw_after < self.gamma_b)
            if free_now_ok and predicted_ok:
                valid.append(h)
        return valid

    # ---------- Bước 3: mô hình chi phí hệ thống (Eq.3-6) ----------
    def _system_overhead(self, host: HostMetricsRequest, vnf: VNFRequestData,
                          pred: Dict[str, float]):
        # C_M: overhead di trú/khởi tạo VNF ~ khối lượng tài nguyên (bộ nhớ
        # là chủ yếu, theo paper) / băng thông khả dụng trên đường đi - Eq.(3)
        data_volume = vnf.ram_req + vnf.cpu_req * 0.5
        avail_bw = max(host.path_bottleneck_bw, 1.0)
        c_migration = data_volume / avail_bw

        # C_B: overhead băng thông ~ bw_req * số hop tới điểm gắn VNF lân
        # cận (topology-aware), tương tự Eq.(4)-(5)
        c_bandwidth = vnf.bw_req * host.hops

        # Rủi ro quá tải theo dự đoán DBN (trung bình 3 chiều tài nguyên dự
        # báo) dùng để điều chỉnh chi phí - phản ánh "predict ahead of time"
        overload_risk = (pred["cpu_pred"] + pred["mem_pred"] + pred["bw_pred"]) / 3.0

        c_tot = (self.alpha * c_migration + self.beta * c_bandwidth) * (1.0 + overload_risk)
        return c_tot, c_migration, c_bandwidth, overload_risk

    # ---------- Algorithm 1 & 2: TPGDM-DBN (greedy topology-aware) ----------
    def _topology_aware_greedy(self, candidates: List[HostMetricsRequest],
                                vnf: VNFRequestData,
                                preds: Dict[int, Dict[str, float]]):
        costs = {}
        for h in candidates:
            c_tot, c_m, c_b, risk = self._system_overhead(h, vnf, preds[h.node_id])
            costs[h.node_id] = {
                "c_tot": c_tot, "c_migration": c_m,
                "c_bandwidth": c_b, "overload_risk": risk,
            }
        best_node = min(costs, key=lambda n: costs[n]["c_tot"])
        return best_node, costs

    # ---------- Algorithm 3: TADM-DBN (Tabu Search) ----------
    def _tabu_search(self, candidates: List[HostMetricsRequest],
                      initial_node: int, costs: Dict[int, Dict[str, float]]):
        node_ids = [h.node_id for h in candidates]
        if len(node_ids) <= 1:
            return initial_node, 0

        z_star = initial_node
        c_star = costs[z_star]["c_tot"]
        z_cur = z_star

        n = len(node_ids)
        tenure = max(1, min(self.tabu_tenure, n - 1))   # n-1 vòng lặp - Section V.B.3
        tabu_list: Dict[int, int] = {}
        no_improve_rounds = 0
        iterations = 0

        for _ in range(self.max_tabu_iterations):
            iterations += 1
            neighbors = [nid for nid in node_ids if nid != z_cur]
            if not neighbors:
                break

            # Neighborhood solutions N(Z): exchange strategy - Section V.B.2
            neighbors_sorted = sorted(neighbors, key=lambda nid: costs[nid]["c_tot"])

            x_star = None
            for nid in neighbors_sorted:
                if tabu_list.get(nid, 0) <= 0:
                    x_star = nid
                    break
                if costs[nid]["c_tot"] < c_star:   # Aspiration criterion
                    x_star = nid
                    break
            if x_star is None:
                x_star = neighbors_sorted[0]

            improved = costs[x_star]["c_tot"] < c_star
            if improved:
                z_star = x_star
                c_star = costs[x_star]["c_tot"]
                no_improve_rounds = 0
            else:
                no_improve_rounds += 1

            # Cập nhật tabu list (Section V.B.3)
            tabu_list[z_cur] = tenure
            for nid in list(tabu_list.keys()):
                tabu_list[nid] -= 1
                if tabu_list[nid] <= 0:
                    del tabu_list[nid]

            z_cur = x_star

            # Stopping condition 2: không cải thiện sau nhiều vòng liên tiếp
            if no_improve_rounds >= max(5, n):
                break

        return z_star, iterations

    # ---------- API chính ----------
    def decide(self, hosts: List[HostMetricsRequest],
               vnf_request: VNFRequestData) -> Dict[str, Any]:
        with self._lock:
            hosts_sorted = sorted(hosts, key=lambda h: h.node_id)

            # 1) Dự đoán DBN cho toàn bộ host (online learning + prediction)
            preds = self._predict_hosts(hosts_sorted)

            # 2) Lọc host khả dụng theo tài nguyên hiện tại VÀ dự đoán tương lai
            valid_hosts = self._filter_valid(hosts_sorted, preds, vnf_request)

            if len(valid_hosts) == 0:
                logger.warning("Khong co host nao du tai nguyen hien tai / duoi nguong du bao cua DBN.")
                host_scores = [h.cpu_free + h.ram_free + h.bw_free for h in hosts_sorted]
                selected_idx = int(np.argmax(host_scores))
                fallback_node = hosts_sorted[selected_idx].node_id
                fallback_weights = dict(self.weight_bias)
                return {
                    "selected_node": fallback_node,
                    "confidence": 0.0,
                    "entropy_weights": fallback_weights,
                    "effective_weights": fallback_weights,
                    "topsis_scores": {f"node_{h.node_id}": 0.0 for h in hosts_sorted},
                    "ranking": [h.node_id for h in hosts_sorted],
                    "best_nodes": [h.node_id for h in hosts_sorted][:3],
                    "decision_metrics": {
                        "valid_hosts_count": 0,
                        "total_hosts_count": len(hosts_sorted),
                        "algorithm": "fallback_max_resource (DBN: khong co ung vien kha thi)",
                        "dbn_predictions": preds,
                    },
                }

            # 3) TPGDM-DBN: lời giải ban đầu bằng tham lam topology-aware
            greedy_node, costs = self._topology_aware_greedy(valid_hosts, vnf_request, preds)

            # 4) TADM-DBN: tối ưu lời giải bằng Tabu Search
            final_node, tabu_iterations = self._tabu_search(valid_hosts, greedy_node, costs)

            # 5) Điểm phù hợp (suitability, cao hơn = tốt hơn) suy từ C_tot
            all_costs = np.array([costs[nid]["c_tot"] for nid in costs])
            max_c, min_c = float(np.max(all_costs)), float(np.min(all_costs))
            span = max(max_c - min_c, 1e-9)
            suitability = {nid: 1.0 - (costs[nid]["c_tot"] - min_c) / span for nid in costs}

            ranking_ids = sorted(suitability.keys(), key=lambda n: suitability[n], reverse=True)
            invalid_ids = [h.node_id for h in hosts_sorted if h.node_id not in suitability]
            ranking = ranking_ids + invalid_ids

            # confidence: softmax trên -C_tot của các ứng viên hợp lệ
            cost_arr = np.array([costs[nid]["c_tot"] for nid in ranking_ids])
            neg = -(cost_arr - np.min(cost_arr))
            exp_neg = np.exp(neg)
            probs = exp_neg / np.sum(exp_neg)
            confidence = float(probs[ranking_ids.index(final_node)])
            confidence = min(1.0, max(0.0, confidence))

            sel_pred = preds[final_node]
            sel_host = next(h for h in hosts_sorted if h.node_id == final_node)

            topsis_scores_dict = {f"node_{nid}": float(suitability[nid]) for nid in suitability}
            for nid in invalid_ids:
                topsis_scores_dict[f"node_{nid}"] = 0.0

            weights_dict = {
                "migration_overhead(alpha)": float(self.alpha),
                "bandwidth_overhead(beta)": float(self.beta),
            }

            decision_metrics = {
                "valid_hosts_count": len(valid_hosts),
                "total_hosts_count": len(hosts_sorted),
                "algorithm": "TPGDM-DBN (greedy topology-aware) + TADM-DBN (Tabu Search)",
                "greedy_initial_solution": greedy_node,
                "tabu_search_final_solution": final_node,
                "tabu_iterations": tabu_iterations,
                "best_score": float(suitability[final_node]),
                "system_overhead": {
                    "c_total": float(costs[final_node]["c_tot"]),
                    "c_migration": float(costs[final_node]["c_migration"]),
                    "c_bandwidth": float(costs[final_node]["c_bandwidth"]),
                    "overload_risk": float(costs[final_node]["overload_risk"]),
                },
                "dbn_prediction_selected_node": sel_pred,
                "selected_host_metrics": {
                    "node_id": sel_host.node_id,
                    "cpu_free": sel_host.cpu_free,
                    "ram_free": sel_host.ram_free,
                    "bw_free": sel_host.bw_free,
                    "utilization_after": (
                        (sel_host.cpu_free - vnf_request.cpu_req) +
                        (sel_host.ram_free - vnf_request.ram_req)
                    ) / 200.0,
                },
            }

            logger.info(
                f"[TADM-DBN] selected_node={final_node} greedy_initial={greedy_node} "
                f"tabu_iterations={tabu_iterations} c_tot={costs[final_node]['c_tot']:.4f} "
                f"confidence={confidence:.4f} valid_hosts={len(valid_hosts)}/{len(hosts_sorted)}"
            )

            return {
                "selected_node": final_node,
                "confidence": confidence,
                "entropy_weights": weights_dict,
                "effective_weights": weights_dict,
                "topsis_scores": topsis_scores_dict,
                "ranking": ranking,
                "best_nodes": ranking[:3],
                "decision_metrics": decision_metrics,
            }


# ============================================================
# 6. FastAPI app - endpoint GIỮ NGUYÊN so với router gốc
# ============================================================
app = FastAPI(title="VNF Placement API - DBN Prediction + Tabu Search (TPGDM-DBN / TADM-DBN)")
decision_maker = DBNTabuPlacementEngine()


@app.on_event("startup")
async def startup_event():
    logger.info("DBN + Tabu Search Placement Engine initialized")
    logger.info(
        f"Thresholds: gamma_C={decision_maker.gamma_c}, "
        f"gamma_M={decision_maker.gamma_m}, gamma_B={decision_maker.gamma_b}"
    )
    logger.info(f"Cost coefficients: alpha={decision_maker.alpha}, beta={decision_maker.beta}")
    logger.info("API Server ready")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_type": "DBN (2xRBM + multi-task regression) + Tabu Search",
        "algorithm": "TPGDM-DBN + TADM-DBN",
        "d_slots": decision_maker.predictor.d,
        "thresholds": {
            "gamma_C": decision_maker.gamma_c,
            "gamma_M": decision_maker.gamma_m,
            "gamma_B": decision_maker.gamma_b,
        },
        "cost_coefficients": {"alpha": decision_maker.alpha, "beta": decision_maker.beta},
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
            model_version="DBN-TabuSearch_v1",
            decision_metrics=result["decision_metrics"],
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/criteria")
async def get_criteria():
    """Trả về thông tin về các tiêu chí đánh giá (giữ tương thích ngược)."""
    return {
        "criteria": decision_maker.criteria,
        "weight_bias": decision_maker.weight_bias,
        "explanation": {
            "benefit": "Giá trị cao hơn là tốt hơn",
            "cost": "Giá trị thấp hơn là tốt hơn",
            "note": (
                "Quyết định chọn node hiện dựa trên DBN dự đoán tài nguyên "
                "tương lai + mô hình chi phí hệ thống C_tot=alpha*C_M+beta*C_B, "
                "tối ưu bằng TPGDM-DBN (greedy) + TADM-DBN (Tabu Search). "
                "Danh sách tiêu chí bên trên chỉ mang tính tham chiếu/tương "
                "thích ngược với client cũ."
            ),
        },
    }


@app.get("/weights")
async def get_weights():
    """Trả về hệ số alpha/beta (migration/bandwidth overhead) hiện đang áp dụng."""
    return {
        "weight_bias": decision_maker.weight_bias,
        "criteria": list(decision_maker.criteria.keys()),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
