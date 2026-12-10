# # # router.py - Cập nhật với action masking và model v2
# # #
# # # ĐÃ SỬA (so với bản gốc):
# # #   1. [BUG CRITICAL] hidden_dim mismatch: DuelingDQN ở đây có default
# # #      hidden_dim=512, trong khi train.py train với default hidden_dim=256.
# # #      -> load_state_dict() luôn ném RuntimeError (size mismatch), service
# # #      không bao giờ start được. Đã verify bằng thực nghiệm (torch báo lỗi
# # #      "size mismatch for fc1.weight: [256,397] vs [512,397]").
# # #      Fix: KHÔNG hardcode hidden_dim ở serve-side nữa. Thay vào đó suy ra
# # #      trực tiếp từ shape của fc1.weight trong checkpoint, để 2 file train/
# # #      serve không bao giờ có thể lệch nhau kiểu này nữa (kể cả sau này đổi
# # #      hidden_dim khi train mà quên sửa router.py).
# # #   2. [BUG chất lượng dự đoán] preprocess() không đảm bảo thứ tự host theo
# # #      node_id trước khi build state vector, trong khi model học vị trí cố
# # #      định trong vector 397 chiều (position i luôn là node i lúc train).
# # #      Nếu client gửi hosts không theo thứ tự này, Q-values sẽ vô nghĩa dù
# # #      không crash. Fix: sort hosts theo node_id trước khi build state, và
# # #      cảnh báo nếu số host lệch đáng kể so với số host lúc train.
# # #   3. Xiết lại validation cho timeout_rate (khớp [0, 0.2] như lúc train
# # #      thay vì [-1, 1] quá lỏng) để chặn input ngoài phân phối training sớm
# # #      ở tầng API.

# import numpy as np
# import torch
# import torch.nn as nn
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel, Field
# from typing import List, Optional, Dict, Any
# import uvicorn
# import logging
# from datetime import datetime
# import os

# # ============================================================
# # 1. Cấu hình logging
# # ============================================================
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)

# # ============================================================
# # 2. Pydantic models
# # ============================================================
# class HostMetricsRequest(BaseModel):
#     node_id: int
#     cpu_free: float = Field(..., ge=0, le=100)
#     ram_free: float = Field(..., ge=0, le=100)
#     bw_free: float = Field(..., ge=0, le=100)
#     failure_rate: float = Field(..., ge=0, le=1)
#     latency: float = Field(..., ge=0)
#     hops: int = Field(..., ge=1)
#     queue_length: int = Field(..., ge=0)
#     expected_wait_time: float = Field(..., ge=0)
#     # SỬA #3: khớp phân phối lúc train (uniform(0,0.1) init, clip [0,0.2]
#     # sau update) thay vì [-1,1] quá lỏng, để chặn input rác sớm.
#     timeout_rate: float = Field(..., ge=0, le=0.2)
#     active_vnf_count: int = Field(..., ge=0)
#     predicted_util: float = Field(..., ge=0, le=1)
#     energy_efficiency: float = Field(..., ge=0, le=1)
#     fragmentation: float = Field(..., ge=0, le=1)
#     path_bottleneck_bw: float = Field(..., ge=0)

# class VNFRequestData(BaseModel):
#     request_id: Optional[int] = None
#     source: int
#     destination: int
#     cpu_req: float = Field(..., ge=0)
#     ram_req: float = Field(..., ge=0)
#     bw_req: float = Field(..., ge=0)
#     latency_req: float = Field(..., ge=0)
#     vnf_type: str = "Firewall"
#     deadline: float = Field(..., ge=0)
#     user_id: Optional[str] = None

# class PlacementRequest(BaseModel):
#     hosts: List[HostMetricsRequest]
#     vnf_request: VNFRequestData
#     topology: Optional[Dict[str, List[int]]] = None
#     timestamp: Optional[str] = None

# class PlacementResponse(BaseModel):
#     selected_node: int
#     confidence: float
#     q_values: Dict[str, float]
#     ranking: List[int]
#     best_nodes: List[int]
#     timestamp_processed: str
#     model_version: str

# # ============================================================
# # 3. Định nghĩa mạng Dueling DQN (phải khớp với lúc train)
# # ============================================================
# class DuelingDQN(nn.Module):
#     """Dueling DQN với LayerNorm - phải khớp với model đã train.

#     Lưu ý: hidden_dim ở đây chỉ là giá trị mặc định dùng khi KHÔNG suy ra
#     được từ checkpoint (fallback). Trong thực tế ModelManager luôn truyền
#     hidden_dim lấy trực tiếp từ shape của checkpoint, nên giá trị default
#     này không quan trọng cho việc load model đúng.
#     """
#     def __init__(self, state_dim, action_dim, hidden_dim=256):
#         super(DuelingDQN, self).__init__()

#         # Shared layers với LayerNorm
#         self.fc1 = nn.Linear(state_dim, hidden_dim)
#         self.ln1 = nn.LayerNorm(hidden_dim)

#         self.fc2 = nn.Linear(hidden_dim, hidden_dim)
#         self.ln2 = nn.LayerNorm(hidden_dim)

#         # Value stream
#         self.value_fc = nn.Linear(hidden_dim, hidden_dim // 2)
#         self.value_ln = nn.LayerNorm(hidden_dim // 2)
#         self.value = nn.Linear(hidden_dim // 2, 1)

#         # Advantage stream
#         self.adv_fc = nn.Linear(hidden_dim, hidden_dim // 2)
#         self.adv_ln = nn.LayerNorm(hidden_dim // 2)
#         self.advantage = nn.Linear(hidden_dim // 2, action_dim)

#         self.dropout = nn.Dropout(0.1)

#     def forward(self, x):
#         x = torch.relu(self.ln1(self.fc1(x)))
#         x = torch.relu(self.ln2(self.fc2(x)))
#         x = self.dropout(x)

#         value = torch.relu(self.value_ln(self.value_fc(x)))
#         value = self.value(value)

#         advantage = torch.relu(self.adv_ln(self.adv_fc(x)))
#         advantage = self.advantage(advantage)

#         q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

#         return q_values

# # ============================================================
# # 4. Model Manager
# # ============================================================
# class ModelManager:
#     def __init__(self, model_path: str, device: str = None):
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         self.model_path = model_path

#         # Load checkpoint
#         checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

#         state_dim = checkpoint['state_dim']
#         action_dim = checkpoint['action_dim']

#         # --- SỬA BUG #1 (CRITICAL) ---
#         # Cũ: DuelingDQN(state_dim, action_dim) dùng default hidden_dim=512
#         #     trong khi train.py train với default 256 -> load_state_dict
#         #     luôn crash với RuntimeError size mismatch, service không bao
#         #     giờ khởi động được (đã verify thực nghiệm).
#         # Mới: suy ra hidden_dim trực tiếp từ shape thật của checkpoint,
#         #     không phụ thuộc vào việc 2 file train/serve phải "nhớ" đồng
#         #     bộ giá trị hardcode với nhau.
#         state_dict = checkpoint['state_dict']
#         if 'fc1.weight' not in state_dict:
#             raise ValueError("Checkpoint không có key 'fc1.weight', không thể suy ra hidden_dim.")
#         hidden_dim = state_dict['fc1.weight'].shape[0]
#         logger.info(f"Inferred hidden_dim={hidden_dim} from checkpoint (fc1.weight shape={tuple(state_dict['fc1.weight'].shape)})")

#         self.model = DuelingDQN(state_dim, action_dim, hidden_dim=hidden_dim).to(self.device)
#         self.model.load_state_dict(state_dict)
#         self.model.eval()

#         # Lưu các tham số normalization
#         self.state_dim = state_dim
#         self.action_dim = action_dim
#         self.hidden_dim = hidden_dim
#         self.metrics_per_node = 14
#         self.request_features = 7
#         self.max_nodes = (state_dim - self.request_features) // self.metrics_per_node

#         # Lấy mean/std từ checkpoint
#         self.state_mean = checkpoint.get('state_mean', None)
#         self.state_std = checkpoint.get('state_std', None)

#         logger.info(f"Model loaded from {model_path}")
#         logger.info(f"State dim: {state_dim}, Action dim: {action_dim}, Hidden dim: {hidden_dim}, Max nodes: {self.max_nodes}")
#         if self.state_mean is not None:
#             logger.info("Normalization stats loaded")
#             logger.info(f"State mean shape: {self.state_mean.shape}")
#         else:
#             logger.warning("No normalization stats found in checkpoint")

#     def preprocess(self, hosts: List[HostMetricsRequest],
#                    vnf_request: VNFRequestData) -> np.ndarray:
#         """Chuyển đổi request thành vector state chuẩn hóa giống lúc training"""
#         if len(hosts) > self.max_nodes:
#             raise ValueError(f"Too many hosts: {len(hosts)}. Model supports max {self.max_nodes} hosts.")

#         # --- SỬA BUG #2 ---
#         # Cũ: duyệt `hosts` theo đúng thứ tự client gửi lên. Model được train
#         #     với giả định vị trí i trong vector luôn là node_id=i cố định
#         #     (env._get_state() luôn duyệt self.hosts theo thứ tự node_id
#         #     0..num_nodes-1). Nếu client gửi hosts không theo thứ tự này,
#         #     Q-values sẽ bị tính trên state "lệch vị trí" so với lúc train
#         #     -> dự đoán sai một cách âm thầm (không crash, không log lỗi).
#         # Mới: luôn sort theo node_id trước khi build state, và cảnh báo
#         #     nếu số lượng host lệch nhiều so với lúc train (out-of-
#         #     distribution risk).
#         hosts_sorted = sorted(hosts, key=lambda h: h.node_id)

#         if len(hosts_sorted) < self.max_nodes * 0.5:
#             logger.warning(
#                 f"So luong host gui len ({len(hosts_sorted)}) thap hon nhieu so voi "
#                 f"luc train ({self.max_nodes}). Du doan co the kem tin cay do "
#                 f"out-of-distribution input."
#             )

#         # Tạo vector state với đúng kích thước
#         state = []
#         for host in hosts_sorted:
#             state.extend([
#                 host.cpu_free / 100.0,      # Scale như trong training
#                 host.ram_free / 100.0,
#                 host.bw_free / 100.0,
#                 host.failure_rate,
#                 host.latency * 10,           # Scale latency
#                 float(host.hops) / 6.0,
#                 float(host.queue_length) / 30.0,
#                 host.expected_wait_time,
#                 host.timeout_rate,
#                 float(host.active_vnf_count) / 15.0,
#                 host.predicted_util,
#                 host.energy_efficiency,
#                 host.fragmentation,
#                 host.path_bottleneck_bw / 1_000_000.0
#             ])

#         # Padding các host còn thiếu bằng giá trị trung bình của HOST METRICS
#         remaining_hosts = self.max_nodes - len(hosts_sorted)
#         if remaining_hosts > 0:
#             if self.state_mean is not None:
#                 # Lấy mean của 13 metrics đầu tiên (host đầu tiên)
#                 host_metric_means = self.state_mean[:self.metrics_per_node]
#                 for _ in range(remaining_hosts):
#                     state.extend(host_metric_means)
#             else:
#                 # Fallback: dùng 0
#                 for _ in range(remaining_hosts):
#                     state.extend([0.0] * self.metrics_per_node)

#         # Thêm request features (scale giống training)
#         state.extend([
#             float(vnf_request.source) / self.max_nodes,
#             float(vnf_request.destination) / self.max_nodes,
#             vnf_request.cpu_req / 40.0,
#             vnf_request.ram_req / 35.0,
#             vnf_request.bw_req / 20.0,
#             vnf_request.latency_req * 10,
#             vnf_request.deadline / 2.0
#         ])

#         state = np.array(state, dtype=np.float32)

#         # Áp dụng normalization nếu có
#         if self.state_mean is not None and self.state_std is not None:
#             state = (state - self.state_mean) / self.state_std

#         return state

#     def get_valid_actions(self, hosts: List[HostMetricsRequest],
#                           vnf_request: VNFRequestData) -> List[int]:
#         """Lọc ra các host đủ tài nguyên (index tương ứng với `hosts`, đã
#         được sắp xếp theo node_id để khớp thứ tự dùng trong preprocess)."""
#         valid_actions = []
#         for i, host in enumerate(hosts):
#             if (host.cpu_free >= vnf_request.cpu_req and
#                 # host.ram_free >= vnf_request.ram_req and
#                 host.bw_free >= vnf_request.bw_req):
#                 valid_actions.append(i)
#         return valid_actions

#     def predict(self, hosts: List[HostMetricsRequest],
#                 vnf_request: VNFRequestData) -> Dict[str, Any]:
    
#         try:
#             # Sort theo node_id MỘT LẦN, dùng chung cho preprocess() và
#             # get_valid_actions() để đảm bảo cùng một thứ tự/index xuyên
#             # suốt hàm này (tránh lệch index giữa 2 bước).
#             hosts_sorted = sorted(hosts, key=lambda h: h.node_id)

#             valid_actions = self.get_valid_actions(hosts_sorted, vnf_request)

#             if len(valid_actions) == 0:
#                 logger.warning("No valid hosts found! All hosts have insufficient resources.")
#                 # Trả về host có tài nguyên cao nhất (fallback)
#                 host_scores = [h.cpu_free + h.ram_free + h.bw_free for h in hosts_sorted]
#                 selected_idx = int(np.argmax(host_scores))
#                 return {
#                     "selected_node": hosts_sorted[selected_idx].node_id,
#                     "confidence": 0.0,
#                     "q_values": {f"node_{h.node_id}": 0.0 for h in hosts_sorted},
#                     "ranking": [h.node_id for h in hosts_sorted],
#                     "best_nodes": [h.node_id for h in hosts_sorted][:3],
#                     "valid_actions_count": 0
#                 }

#             logger.info(f"Valid actions: {len(valid_actions)}/{len(hosts_sorted)} hosts")

#             state = self.preprocess(hosts_sorted, vnf_request)

#             if state.shape[0] != self.state_dim:
#                 raise ValueError(f"State dimension mismatch: {state.shape[0]} vs {self.state_dim}")

#             state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

#             with torch.no_grad():
#                 q_values = self.model(state_tensor).cpu().numpy().flatten()

#             # ============ Action Masking ============
#             masked_q_values = q_values.copy()
#             num_actual_hosts = len(hosts_sorted)
#             for i in range(num_actual_hosts):
#                 if i not in valid_actions:
#                     masked_q_values[i] = -float('inf')

#             actual_q_values = masked_q_values[:num_actual_hosts]

#             selected_idx = int(np.argmax(actual_q_values))

#             # Tính confidence dựa trên softmax của valid actions
#             valid_q_values = actual_q_values[valid_actions]
#             q_exp = np.exp(valid_q_values - np.max(valid_q_values))
#             probs = q_exp / np.sum(q_exp)

#             valid_idx_in_probs = valid_actions.index(selected_idx)
#             confidence = float(probs[valid_idx_in_probs])

#             # Sắp xếp ranking (chỉ các valid actions)
#             valid_q_sorted = np.argsort(valid_q_values)[::-1]
#             ranking = [hosts_sorted[valid_actions[i]].node_id for i in valid_q_sorted]

#             # Thêm các host không valid vào cuối ranking
#             invalid_actions = [i for i in range(num_actual_hosts) if i not in valid_actions]
#             ranking.extend([hosts_sorted[i].node_id for i in invalid_actions])

#             # Tạo dict Q-values
#             q_values_dict = {}
#             for i in range(num_actual_hosts):
#                 node_id = hosts_sorted[i].node_id
#                 if np.isneginf(actual_q_values[i]):
#                     q_values_dict[f"node_{node_id}"] = float(-1e10)
#                 else:
#                     q_values_dict[f"node_{node_id}"] = float(actual_q_values[i])

#             logger.info(f"Selected node: {hosts_sorted[selected_idx].node_id}, Confidence: {confidence:.4f}")
#             logger.info(f"Valid actions count: {len(valid_actions)}")

#             return {
#                 "selected_node": hosts_sorted[selected_idx].node_id,
#                 "confidence": confidence,
#                 "q_values": q_values_dict,
#                 "ranking": ranking,
#                 "best_nodes": ranking[:3],
#                 "valid_actions_count": len(valid_actions)
#             }

#         except Exception as e:
#             logger.error(f"Prediction error: {e}")
#             raise

# # ============================================================
# # 5. FastAPI app
# # ============================================================
# app = FastAPI(title="VNF Placement DRL API (CloudSimSDN-NFV) - v2 with Action Masking")
# model_manager = None

# @app.on_event("startup")
# async def startup_event():
#     global model_manager
#     # Model v2 đã train với action masking
#     model_path = os.getenv("MODEL_PATH", "final_model.pth")
#     try:
#         model_manager = ModelManager(model_path)
#         logger.info("API Server ready")
#     except Exception as e:
#         logger.error(f"Failed to load model: {e}")
#         raise

# @app.get("/health")
# async def health_check():
#     if model_manager is None:
#         return {"status": "error", "message": "Model not loaded"}
#     return {
#         "status": "healthy",
#         "max_nodes": model_manager.max_nodes,
#         "state_dim": model_manager.state_dim,
#         "action_dim": model_manager.action_dim,
#         "hidden_dim": model_manager.hidden_dim,
#         "normalization": model_manager.state_mean is not None,
#         "model_type": "DuelingDQN_v2_with_action_masking"
#     }

# @app.post("/predict", response_model=PlacementResponse)
# async def predict(request: PlacementRequest):
#     if model_manager is None:
#         raise HTTPException(status_code=503, detail="Model not loaded")

#     try:
#         result = model_manager.predict(request.hosts, request.vnf_request)

#         logger.info(f"Prediction result: selected={result['selected_node']}, "
#                    f"confidence={result['confidence']:.4f}, "
#                    f"valid_actions={result.get('valid_actions_count', 0)}")

#         return PlacementResponse(
#             selected_node=result["selected_node"],
#             confidence=result["confidence"],
#             q_values=result["q_values"],
#             ranking=result["ranking"],
#             best_nodes=result.get("best_nodes", []),
#             timestamp_processed=datetime.now().isoformat(),
#             model_version="DQN_CloudSim_v2_action_masking"
#         )
#     except ValueError as e:
#         raise HTTPException(status_code=400, detail=str(e))
#     except Exception as e:
#         logger.error(f"Unexpected error: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)



# router_entropy_topsis.py - Cập nhật với Entropy-TOPSIS thay vì DQN
#
# TÍNH NĂNG MỚI:
#   1. Sử dụng Entropy-TOPSIS (Technique for Order Preference by Similarity 
#      to Ideal Solution) để ra quyết định đa tiêu chí thay vì DQN
#   2. Entropy weighting: Tự động tính trọng số cho từng tiêu chí dựa trên 
#      mức độ biến thiên của dữ liệu (không cần huấn luyện)
#   3. TOPSIS: Chọn host gần nhất với giải pháp lý tưởng và xa nhất với 
#      giải pháp tồi nhất
#   4. Action masking tích hợp: Chỉ xét các host đủ tài nguyên
#   5. Hỗ trợ cả CPU và RAM constraints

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
            "cpu_free": 1.20,
            "ram_free": 0.2,
            "bw_free": 1.20,
            "failure_rate": 0.1,
            "latency": 0.5,
            "queue_length": 1.45,
            "expected_wait_time": 1.45,
            "timeout_rate": 1.60,
            "energy_efficiency": 0.75,
            "fragmentation": 1.27,
            "path_bottleneck_bw": 1.60,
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
