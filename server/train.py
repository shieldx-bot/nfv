 
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
import logging
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# ============================================================
# 1. Cau truc du lieu
# ============================================================
@dataclass
class HostMetrics:
    node_id: int
    cpu_free: float
    ram_free: float
    bw_free: float
    failure_rate: float
    latency: float
    hops: int
    queue_length: int
    expected_wait_time: float
    timeout_rate: float
    active_vnf_count: int
    predicted_util: float
    energy_efficiency: float
    fragmentation: float

@dataclass
class VNFRequest:
    request_id: int
    source: int
    destination: int
    cpu_req: float
    ram_req: float
    bw_req: float
    latency_req: float
    vnf_type: str
    deadline: float

# ============================================================
# 2. Environment với Reward Function v5 - Strong Load Balancing
# ============================================================
class OptimizedVNFEnv:
    # Hằng số expected_wait_time: cùng thang đo với deadline (~0.3-2.0)
    MAX_WAIT_TIME = 2.0

    # --- Hằng số reward cơ bản ---
    BASE_ACCEPT = 30.0
    STEP_BONUS = 1.0
    ENERGY_PENALTY_WEIGHT = 20.0
    ENERGY_MAX_REF = 12.0
    SOFT_REJECT_PENALTY = -15.0
    HARD_REJECT_PENALTY = -20.0
    LATENCY_PENALTY_CAP = 10.0

    # --- Hằng số v5: STRONG load balancing ---
    # LOAD_IMBALANCE_WEIGHT: Trọng số cho penalty bậc 2 theo z-score
    # Calibrate: z=1 -> penalty=15, z=2 -> penalty=60, z=3 -> penalty=135
    # Đủ mạnh để ngăn chặn hoàn toàn việc dồn tải
    LOAD_IMBALANCE_WEIGHT = 15.0
    
    # LOAD_BALANCE_BONUS: Reward tích cực khi chọn host giúp giảm variance
    LOAD_BALANCE_BONUS = 5.0
    
    # LOAD_FACTOR_SCALE: Hệ số nhân energy penalty theo utilization
    LOAD_FACTOR_SCALE = 1.0
    
    # ENERGY_PENALTY_REDUCTION: Giảm weight energy penalty để load balancing ưu thế
    ENERGY_PENALTY_REDUCTION = 0.7

    def __init__(self, num_nodes=100, max_steps=150):
        self.num_nodes = num_nodes
        self.max_steps = max_steps
        self.current_step = 0
        self.done = False
        self.hosts = []
        self.current_request = None
        self.time = 0
        self.total_timeouts = 0
        self.total_energy_consumption = 0
        self.episode_steps = 0
        self.episode_timeouts = 0
        self.episode_accepted = 0
        self.prev_timeout_rate = None
        # Đếm số lần mỗi điều kiện trong timeout_risk trigger
        self.episode_wait_triggers = 0
        self.episode_queue_triggers = 0
        self.episode_tor_triggers = 0
        # Metrics cho load balancing
        self.episode_balance_bonuses = 0
        self.episode_imbalance_penalties = 0
        self._init_hosts()

    def _init_hosts(self):
        self.hosts = []
        for i in range(self.num_nodes):
            host_type = random.choice(['high', 'medium', 'low'])
            if host_type == 'high':
                cpu_range = (50, 90); ram_range = (50, 90); fail_range = (0.001, 0.02); active_range = (0, 5); energy_range = (0.6, 1.0)
            elif host_type == 'medium':
                cpu_range = (30, 70); ram_range = (30, 70); fail_range = (0.005, 0.04); active_range = (2, 8); energy_range = (0.4, 0.8)
            else:
                cpu_range = (10, 50); ram_range = (10, 50); fail_range = (0.01, 0.07); active_range = (5, 15); energy_range = (0.2, 0.6)
            host = HostMetrics(
                node_id=i,
                cpu_free=random.uniform(*cpu_range),
                ram_free=random.uniform(*ram_range),
                bw_free=random.uniform(20, 90),
                failure_rate=random.uniform(*fail_range),
                latency=random.uniform(0.001, 0.05),
                hops=random.randint(1, 6),
                queue_length=random.randint(0, 20),
                expected_wait_time=random.uniform(0, 0.5),
                timeout_rate=random.uniform(0, 0.1),
                active_vnf_count=random.randint(*active_range),
                predicted_util=random.uniform(0.2, 0.9),
                energy_efficiency=random.uniform(*energy_range),
                fragmentation=random.uniform(0.0, 0.7)
            )
            self.hosts.append(host)

    def _calculate_energy_consumption(self, host, cpu_req, ram_req, bw_req):
        base_energy = 0.5
        cpu_energy = cpu_req * 0.1
        ram_energy = ram_req * 0.05
        bw_energy = bw_req * 0.02
        efficiency_factor = 1.0 / (host.energy_efficiency + 0.1)
        return (base_energy + cpu_energy + ram_energy + bw_energy) * efficiency_factor

    def _host_utilization(self, host):
        """% tài nguyên (CPU+RAM) ĐÃ DÙNG của host, trong [0, 1]"""
        return 1.0 - (host.cpu_free + host.ram_free) / 200.0

    def _calculate_load_balance_reward(self, chosen_host, chosen_util_before, req):
        """
        Tính toán reward/penalty cho load balancing (v5)
        
        Returns:
            imbalance_penalty: Penalty bậc 2 theo z-score (cả 2 phía)
            balance_bonus: Bonus khi chọn host giúp giảm variance
        """
        # Tính z-score của host được chọn
        utils = [self._host_utilization(h) for h in self.hosts]
        mean_util = float(np.mean(utils))
        std_util = float(np.std(utils)) + 1e-6
        z_score = (chosen_util_before - mean_util) / std_util
        
        # Penalty bậc 2: mạnh hơn nhiều so với max(0, z)
        # z=0 -> penalty=0 (host cân bằng hoàn hảo)
        # z=1 -> penalty=15 (host lệch 1 std)
        # z=2 -> penalty=60 (host lệch 2 std - rất mạnh)
        # z=3 -> penalty=135 (host lệch 3 std - cực kỳ mạnh)
        imbalance_penalty = self.LOAD_IMBALANCE_WEIGHT * (z_score ** 2)
        
        # Tính variance trước và sau khi thêm request vào host
        utils_before = np.array(utils)
        var_before = np.var(utils_before)
        
        # Giả sử host nhận thêm request
        cpu_after = max(0.01, chosen_host.cpu_free - req.cpu_req)
        ram_after = max(0.01, chosen_host.ram_free - req.ram_req)
        util_after = 1.0 - (cpu_after + ram_after) / 200.0
        
        # Tìm index của chosen_host trong list hosts
        host_idx = self.hosts.index(chosen_host)
        utils_after = utils_before.copy()
        utils_after[host_idx] = util_after
        var_after = np.var(utils_after)
        
        # Nếu variance giảm -> reward tích cực
        # Nếu variance tăng -> penalty
        var_delta = var_before - var_after
        balance_bonus = self.LOAD_BALANCE_BONUS * var_delta
        
        return imbalance_penalty, balance_bonus

    def _update_hosts(self):
        self.time += 1
        for host in self.hosts:
            host.cpu_free = max(5.0, min(95.0, host.cpu_free + random.uniform(-10, 10)))
            host.ram_free = max(5.0, min(95.0, host.ram_free + random.uniform(-10, 10)))
            host.bw_free = max(10.0, min(90.0, host.bw_free + random.uniform(-8, 8)))
            if random.random() < 0.3:
                host.queue_length = max(0, min(30, host.queue_length + random.randint(-5, 5)))
            if random.random() < 0.1:
                host.timeout_rate = max(0.0, min(0.2, host.timeout_rate + random.uniform(-0.02, 0.02)))
            if random.random() < 0.05:
                host.failure_rate = max(0.001, min(0.15, host.failure_rate + random.uniform(-0.01, 0.01)))
            
            # Chuẩn hóa expected_wait_time
            queue_load = host.queue_length / 30.0
            cpu_pressure = 1.0 - (host.cpu_free / 100.0)
            host.expected_wait_time = queue_load * cpu_pressure * self.MAX_WAIT_TIME

    def _generate_request(self, step):
        if random.random() < 0.2:
            cpu_req = random.uniform(20, 40); ram_req = random.uniform(15, 35); bw_req = random.uniform(8, 20)
        else:
            cpu_req = random.uniform(5, 20); ram_req = random.uniform(5, 15); bw_req = random.uniform(2, 8)
        return VNFRequest(
            request_id=step,
            source=random.randint(0, self.num_nodes-1),
            destination=random.randint(0, self.num_nodes-1),
            cpu_req=cpu_req, ram_req=ram_req, bw_req=bw_req,
            latency_req=random.uniform(0.01, 0.1),
            vnf_type=random.choice(["Firewall", "IDS", "LoadBalancer", "Proxy", "NAT", "VPN"]),
            deadline=random.uniform(0.3, 2.0)
        )

    def reset(self):
        self.current_step = 0
        self.done = False
        self.time = 0
        self.total_timeouts = 0
        self.total_energy_consumption = 0
        self.episode_steps = 0
        self.episode_timeouts = 0
        self.episode_accepted = 0
        self.episode_wait_triggers = 0
        self.episode_queue_triggers = 0
        self.episode_tor_triggers = 0
        self.episode_balance_bonuses = 0
        self.episode_imbalance_penalties = 0
        # Không reset prev_timeout_rate để so sánh giữa các episode
        self._init_hosts()
        self.current_request = self._generate_request(0)
        return self._get_state()

    def _get_state(self):
        state = []
        for host in self.hosts:
            state.extend([
                host.cpu_free / 100.0, host.ram_free / 100.0, host.bw_free / 100.0,
                host.failure_rate, host.latency * 10, float(host.hops) / 6.0,
                float(host.queue_length) / 30.0, host.expected_wait_time,
                host.timeout_rate, float(host.active_vnf_count) / 15.0,
                host.predicted_util, host.energy_efficiency, host.fragmentation
            ])
        req = self.current_request
        state.extend([
            float(req.source) / self.num_nodes, float(req.destination) / self.num_nodes,
            req.cpu_req / 40.0, req.ram_req / 35.0, req.bw_req / 20.0,
            req.latency_req * 10, req.deadline / 2.0
        ])
        return np.array(state, dtype=np.float32)

    def get_valid_actions(self):
        req = self.current_request
        valid = []
        for i, host in enumerate(self.hosts):
            if (host.cpu_free >= req.cpu_req and host.ram_free >= req.ram_req and host.bw_free >= req.bw_req):
                valid.append(i)
        return valid

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode da ket thuc")
        if not (0 <= action < self.num_nodes):
            raise ValueError(f"Action {action} khong hop le")

        self.episode_steps += 1
        chosen_host = self.hosts[action]
        req = self.current_request

        # Kiểm tra insufficient resources
        insufficient = (chosen_host.cpu_free < req.cpu_req or 
                       chosen_host.ram_free < req.ram_req or 
                       chosen_host.bw_free < req.bw_req)
        
        if insufficient:
            reward = self.HARD_REJECT_PENALTY
            self.total_timeouts += 1
            self.episode_timeouts += 1
            self.done = True
            reward += self._calculate_timeout_rate_reward()
            return self._get_state(), reward, self.done, {
                "success": False, "timeout": True, 
                "energy_consumption": self.total_energy_consumption
            }

        # Kiểm tra timeout risk
        wait_trigger = chosen_host.expected_wait_time > req.deadline
        queue_trigger = chosen_host.queue_length > 25
        tor_trigger = chosen_host.timeout_rate > 0.15
        timeout_risk = wait_trigger or queue_trigger or tor_trigger

        energy = 0.0
        if timeout_risk:
            if wait_trigger: self.episode_wait_triggers += 1
            if queue_trigger: self.episode_queue_triggers += 1
            if tor_trigger: self.episode_tor_triggers += 1
            reward = self.SOFT_REJECT_PENALTY
            self.total_timeouts += 1
            self.episode_timeouts += 1
        else:
            # --- v5: Đo utilization và tính toán load balance mạnh mẽ ---
            utils = [self._host_utilization(h) for h in self.hosts]
            chosen_util_before = self._host_utilization(chosen_host)
            
            # Tính toán load balance reward/penalty TRƯỚC khi thay đổi host
            imbalance_penalty, balance_bonus = self._calculate_load_balance_reward(
                chosen_host, chosen_util_before, req
            )
            
            # Đặt VNF thành công
            chosen_host.cpu_free -= req.cpu_req
            chosen_host.ram_free -= req.ram_req
            chosen_host.bw_free -= req.bw_req
            chosen_host.active_vnf_count += 1

            energy = self._calculate_energy_consumption(chosen_host, req.cpu_req, req.ram_req, req.bw_req)
            self.total_energy_consumption += energy
            self.episode_accepted += 1

            # Base reward
            reward = self.BASE_ACCEPT
            reward += self.STEP_BONUS
            
            # Reward cho host ít rủi ro
            reward += 10.0 * (1.0 - chosen_host.timeout_rate)
            reward += 5.0 * (1.0 - chosen_host.queue_length / 30.0)
            
            # --- v5: Áp dụng load balancing penalty mạnh mẽ ---
            reward -= imbalance_penalty
            self.episode_imbalance_penalties += imbalance_penalty
            
            # --- v5: Áp dụng balance bonus cho việc giảm variance ---
            reward += balance_bonus
            self.episode_balance_bonuses += balance_bonus
            
            # Energy penalty với weight giảm để load balancing chiếm ưu thế
            load_factor = 1.0 + self.LOAD_FACTOR_SCALE * chosen_util_before
            energy_ratio = min(energy / self.ENERGY_MAX_REF, 1.0)
            reward -= self.ENERGY_PENALTY_WEIGHT * energy_ratio * load_factor * self.ENERGY_PENALTY_REDUCTION
            
            # Reward cho failure rate thấp
            reward += 5.0 * (1.0 - chosen_host.failure_rate)
            
            # Latency reward/penalty
            if chosen_host.latency <= req.latency_req:
                reward += 5.0
            else:
                latency_penalty = 5.0 * (chosen_host.latency - req.latency_req) / req.latency_req
                reward -= min(latency_penalty, self.LATENCY_PENALTY_CAP)

        # Cập nhật step
        self.current_step += 1
        if self.current_step >= self.max_steps:
            self.done = True
        else:
            self._update_hosts()
            self.current_request = self._generate_request(self.current_step)

        if self.done:
            reward += self._calculate_timeout_rate_reward()

        return self._get_state(), reward, self.done, {
            "success": not timeout_risk,
            "timeout_risk": timeout_risk,
            "wait_trigger": wait_trigger,
            "queue_trigger": queue_trigger,
            "tor_trigger": tor_trigger,
            "energy_consumption": self.total_energy_consumption,
            "step_energy": energy,
            "total_timeouts": self.total_timeouts,
            "imbalance_penalty": imbalance_penalty if not timeout_risk and not insufficient else 0,
            "balance_bonus": balance_bonus if not timeout_risk and not insufficient else 0
        }

    def _calculate_timeout_rate_reward(self):
        if self.episode_steps > 0:
            current_rate = self.episode_timeouts / self.episode_steps
            if self.prev_timeout_rate is not None:
                delta = self.prev_timeout_rate - current_rate
                self.prev_timeout_rate = current_rate
                return 20.0 * delta
            else:
                self.prev_timeout_rate = current_rate
                return 0.0
        return 0.0

    def load_balance_stats(self):
        """
        v5: Metrics chi tiết về load balancing
        Returns:
            cpu_std: Độ lệch chuẩn của CPU free
            cpu_cv: Coefficient of variation của CPU free
            balance_score: Điểm cân bằng tổng thể (0-1, càng cao càng tốt)
        """
        cpu_free_list = np.array([h.cpu_free for h in self.hosts])
        ram_free_list = np.array([h.ram_free for h in self.hosts])
        
        # CPU metrics
        cpu_mean = float(np.mean(cpu_free_list))
        cpu_std = float(np.std(cpu_free_list))
        cpu_cv = cpu_std / cpu_mean if cpu_mean > 1e-6 else 0.0
        
        # RAM metrics
        ram_mean = float(np.mean(ram_free_list))
        ram_std = float(np.std(ram_free_list))
        ram_cv = ram_std / ram_mean if ram_mean > 1e-6 else 0.0
        
        # Overall balance score (0-1, 1 = perfectly balanced)
        # Kết hợp cả CPU và RAM, càng gần 0 càng mất cân bằng
        balance_score = 1.0 / (1.0 + cpu_cv + ram_cv)
        
        return cpu_std, cpu_cv, balance_score

# ============================================================
# 3. Mang Dueling DQN
# ============================================================
class DuelingDQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(DuelingDQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.value_fc = nn.Linear(hidden_dim, hidden_dim // 2)
        self.value_ln = nn.LayerNorm(hidden_dim // 2)
        self.value = nn.Linear(hidden_dim // 2, 1)
        self.adv_fc = nn.Linear(hidden_dim, hidden_dim // 2)
        self.adv_ln = nn.LayerNorm(hidden_dim // 2)
        self.advantage = nn.Linear(hidden_dim // 2, action_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = torch.relu(self.ln1(self.fc1(x)))
        x = torch.relu(self.ln2(self.fc2(x)))
        x = self.dropout(x)
        value = torch.relu(self.value_ln(self.value_fc(x)))
        value = self.value(value)
        advantage = torch.relu(self.adv_ln(self.adv_fc(x)))
        advantage = self.advantage(advantage)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))

# ============================================================
# 4. Prioritized Replay Buffer
# ============================================================
class PrioritizedReplayBuffer:
    def __init__(self, capacity=100000, alpha=0.6, beta_start=0.4, beta_frames=100000):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.state_mean = None
        self.state_std = None

    def push(self, state, action, reward, next_state, done):
        max_priority = np.max(self.priorities) if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def compute_normalization_stats(self):
        if len(self.buffer) < 100:
            return
        all_states = []
        for s, _, _, ns, _ in self.buffer:
            all_states.append(s)
            all_states.append(ns)
        all_states = np.array(all_states)
        self.state_mean = np.mean(all_states, axis=0)
        self.state_std = np.std(all_states, axis=0)
        self.state_std[self.state_std < 1e-6] = 1.0

    def normalize_state(self, state):
        if self.state_mean is not None:
            return (state - self.state_mean) / self.state_std
        return state

    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        self.beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1
        priorities = self.priorities[:len(self.buffer)]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        batch = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = map(np.stack, zip(*batch))
        if self.state_mean is not None:
            states = (states - self.state_mean) / self.state_std
            next_states = (next_states - self.state_mean) / self.state_std
        # Reward v5 có thang giá trị rộng hơn do imbalance penalty bậc 2
        # Có thể lên đến -135 ở z=3, nên clip rộng hơn
        rewards = np.clip(rewards, -150, 60) / 5.0
        return (torch.FloatTensor(states),
                torch.LongTensor(actions).unsqueeze(1),
                torch.FloatTensor(rewards).unsqueeze(1),
                torch.FloatTensor(next_states),
                torch.FloatTensor(dones).unsqueeze(1),
                torch.FloatTensor(weights).unsqueeze(1),
                indices)

    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6

    def __len__(self):
        return len(self.buffer)

# ============================================================
# 5. Agent
# ============================================================
class OptimizedDQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.995,
                 batch_size=128, target_update=500, update_frequency=4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DuelingDQN(state_dim, action_dim).to(self.device)
        self.target_network = DuelingDQN(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=2000, eta_min=1e-5)
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.episode_count = 0
        self.batch_size = batch_size
        self.target_update = target_update
        self.update_frequency = update_frequency
        self.update_count = 0
        self.replay_buffer = PrioritizedReplayBuffer()
        self.criterion = nn.SmoothL1Loss(reduction='none')
        self.losses = []
        self.action_dim = action_dim
        logger.info(f"Agent initialized on {self.device}")

    def decay_epsilon(self):
        self.episode_count += 1
        self.epsilon = max(self.epsilon_end, self.epsilon_start * (self.epsilon_decay ** self.episode_count))

    def select_action(self, state, valid_actions=None, evaluate=False):
        if not evaluate and random.random() < self.epsilon:
            if valid_actions is not None and len(valid_actions) > 0:
                return random.choice(valid_actions)
            return random.randint(0, self.action_dim - 1)
        normalized_state = self.replay_buffer.normalize_state(state)
        state_tensor = torch.FloatTensor(normalized_state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        if valid_actions is not None and len(valid_actions) > 0:
            mask = torch.ones_like(q_values) * -float('inf')
            mask[0, valid_actions] = 0
            q_values = q_values + mask
        if evaluate:
            return q_values.argmax().item()
        if random.random() < 0.1:
            noise = torch.randn_like(q_values) * 0.1
            q_values = q_values + noise
        return q_values.argmax().item()

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return None
        batch = self.replay_buffer.sample(self.batch_size)
        if batch is None:
            return None
        states, actions, rewards, next_states, dones, weights, indices = batch
        states = states.to(self.device); actions = actions.to(self.device); rewards = rewards.to(self.device)
        next_states = next_states.to(self.device); dones = dones.to(self.device); weights = weights.to(self.device)
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(1, keepdim=True)
            next_q_values = self.target_network(next_states).gather(1, next_actions)
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        current_q_values = self.q_network(states).gather(1, actions)
        td_errors = (target_q_values - current_q_values).detach().cpu().numpy()
        loss = (self.criterion(current_q_values, target_q_values) * weights).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.scheduler.step()
        self.replay_buffer.update_priorities(indices, td_errors.flatten())
        self.update_count += 1
        if self.update_count % self.target_update == 0:
            self.update_target_network()
        self.losses.append(loss.item())
        return loss.item()

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path):
        torch.save({
            'state_dict': self.q_network.state_dict(),
            'state_dim': self.q_network.fc1.in_features,
            'action_dim': self.action_dim,
            'epsilon': self.epsilon,
            'losses': self.losses,
            'state_mean': self.replay_buffer.state_mean,
            'state_std': self.replay_buffer.state_std
        }, path)
        logger.info(f"Model saved to {path}")

# ============================================================
# 6. Training với Warmup cải tiến
# ============================================================
def warmup(env, agent, num_episodes=50):
    logger.info(f"Warm-up with heuristic for {num_episodes} episodes...")
    for _ in range(num_episodes):
        state = env.reset()
        done = False
        while not done:
            valid = env.get_valid_actions()
            if len(valid) == 0:
                break
            
            # v5: Warmup heuristic ưu tiên cân bằng tải MẠNH MẼ
            utils = [env._host_utilization(h) for h in env.hosts]
            mean_util = np.mean(utils)
            std_util = np.std(utils) + 1e-6
            
            best_score = -float('inf')
            best_action = valid[0]
            for a in valid:
                h = env.hosts[a]
                util = env._host_utilization(h)
                z_score = (util - mean_util) / std_util
                
                # Score mới: ưu tiên host có z-score gần 0 (cân bằng)
                balance_score = -abs(z_score) * 100
                resource_score = (h.cpu_free + h.ram_free) * 0.5
                health_score = -h.timeout_rate * 50 - h.queue_length * 0.5
                
                score = balance_score + resource_score + health_score
                if score > best_score:
                    best_score = score
                    best_action = a
            
            action = best_action
            next_state, reward, done, info = env.step(action)
            agent.replay_buffer.push(state, action, reward, next_state, done)
            state = next_state
    
    # Tính normalization stats ngay sau warm-up
    agent.replay_buffer.compute_normalization_stats()

def evaluate(agent, env, episodes=10):
    total_rewards = []
    success_rates = []
    energy_per_success = []
    load_stds = []
    load_cvs = []
    balance_scores = []
    
    for _ in range(episodes):
        state = env.reset()
        done = False
        ep_reward = 0
        successes = 0
        steps = 0
        while not done:
            valid = env.get_valid_actions()
            if len(valid) == 0:
                break
            action = agent.select_action(state, valid, evaluate=True)
            next_state, reward, done, info = env.step(action)
            ep_reward += reward
            if info.get('success', False):
                successes += 1
            steps += 1
            state = next_state
        
        total_rewards.append(ep_reward)
        success_rates.append(successes / steps if steps > 0 else 0)
        energy_per_success.append(env.total_energy_consumption / successes if successes > 0 else 0.0)
        load_std, load_cv, balance_score = env.load_balance_stats()
        load_stds.append(load_std)
        load_cvs.append(load_cv)
        balance_scores.append(balance_score)
    
    return (np.mean(total_rewards), np.mean(success_rates), np.mean(energy_per_success),
            np.mean(load_stds), np.mean(load_cvs), np.mean(balance_scores))

def train(num_episodes=5000, num_nodes=30, max_steps=150, eval_interval=500):
    best_balance_score = 0.0
    best_success = 0.0
    METRICS_PER_NODE = 13
    REQUEST_FEATURES = 7
    STATE_DIM = METRICS_PER_NODE * num_nodes + REQUEST_FEATURES
    ACTION_DIM = num_nodes

    env = OptimizedVNFEnv(num_nodes=num_nodes, max_steps=max_steps)
    agent = OptimizedDQNAgent(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        lr=1e-3,
        epsilon_decay=0.995,
        batch_size=128,
        target_update=500,
        update_frequency=4
    )

    warmup(env, agent, num_episodes=20)

    logger.info(f"Training on {agent.device}, state_dim={STATE_DIM}, action_dim={ACTION_DIM}")
    logger.info("Reward Function v5 - Strong Load Balancing:")
    logger.info(f"  LOAD_IMBALANCE_WEIGHT: {env.LOAD_IMBALANCE_WEIGHT}")
    logger.info(f"  LOAD_BALANCE_BONUS: {env.LOAD_BALANCE_BONUS}")
    logger.info(f"  ENERGY_PENALTY_REDUCTION: {env.ENERGY_PENALTY_REDUCTION}")

    for episode in range(num_episodes):
        state = env.reset()
        done = False
        step = 0
        ep_reward = 0
        ep_success = 0
        ep_timeout = 0
        losses = []

        while not done and step < max_steps:
            valid_actions = env.get_valid_actions()
            if len(valid_actions) == 0:
                break
            action = agent.select_action(state, valid_actions)
            next_state, reward, done, info = env.step(action)

            agent.replay_buffer.push(state, action, reward, next_state, done)

            if step % agent.update_frequency == 0:
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)

            if info.get('success', False):
                ep_success += 1
            if info.get('timeout_risk', False) or info.get('timeout', False):
                ep_timeout += 1

            ep_reward += reward
            state = next_state
            step += 1

        agent.decay_epsilon()

        if episode % 100 == 0:
            agent.replay_buffer.compute_normalization_stats()

        if (episode + 1) % 100 == 0:
            avg_loss = np.mean(losses) if losses else 0
            success_rate = ep_success / step if step > 0 else 0
            timeout_rate = ep_timeout / step if step > 0 else 0
            avg_energy_per_accepted = env.total_energy_consumption / ep_success if ep_success > 0 else 0.0
            cpu_std, cpu_cv, balance_score = env.load_balance_stats()
            
            logger.info(f"Episode {episode+1}/{num_episodes} | "
                        f"reward={ep_reward:.2f} | steps={step} | "
                        f"success_rate={success_rate:.2%} | timeout_rate={timeout_rate:.2%} | "
                        f"[wait={env.episode_wait_triggers} queue={env.episode_queue_triggers} tor={env.episode_tor_triggers}] | "
                        f"total_energy={env.total_energy_consumption:.2f} | "
                        f"avg_energy_per_accepted={avg_energy_per_accepted:.3f} | "
                        f"load_std={cpu_std:.2f} | load_cv={cpu_cv:.3f} | "
                        f"balance_score={balance_score:.3f} | "
                        f"avg_imbalance_penalty={env.episode_imbalance_penalties/step if step > 0 else 0:.2f} | "
                        f"avg_balance_bonus={env.episode_balance_bonuses/step if step > 0 else 0:.2f} | "
                        f"avg_loss={avg_loss:.4f} | epsilon={agent.epsilon:.4f}")

        if (episode + 1) % eval_interval == 0:
            avg_eval_reward, avg_eval_success, avg_eval_energy, avg_eval_load_std, avg_eval_load_cv, avg_eval_balance = evaluate(agent, env, episodes=10)
            logger.info(f"=== Evaluation at episode {episode+1} ===")
            logger.info(f"  Avg reward: {avg_eval_reward:.2f}")
            logger.info(f"  Avg success rate: {avg_eval_success:.2%}")
            logger.info(f"  Avg energy/accepted: {avg_eval_energy:.3f}")
            logger.info(f"  Avg load_std: {avg_eval_load_std:.2f}")
            logger.info(f"  Avg load_cv: {avg_eval_load_cv:.3f}")
            logger.info(f"  Avg balance_score: {avg_eval_balance:.3f}")
            
            # Lưu model tốt nhất dựa trên balance score
            if avg_eval_balance > best_balance_score:
                best_balance_score = avg_eval_balance
                agent.save("best_balanced_model.pth")
                logger.info(f"  New best balanced model saved (balance {best_balance_score:.3f})")
            
            # Vẫn lưu model tốt nhất dựa trên success rate
            if avg_eval_success > best_success:
                best_success = avg_eval_success
                agent.save("best_success_model.pth")
                logger.info(f"  New best success model saved (success {best_success:.2%})")

    agent.save("final_model.pth")
    logger.info("Training completed!")
    logger.info(f"Best balance score: {best_balance_score:.3f}")
    logger.info(f"Best success rate: {best_success:.2%}")

if __name__ == "__main__":
    # Cấu hình training
    train(num_episodes=1000, num_nodes=30, max_steps=150, eval_interval=500)


    