"""Q-TAS（Q学习 + 紧凑状态表示）对比算法"""

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim, time
import sys, os
try:
    from tqdm import tqdm as _tqdm
except ImportError:
    def _tqdm(it, **kw):
        """在 tqdm 不可用时保持训练循环可迭代。"""

        return it
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from utils.progress import get_tqdm
_tqdm = get_tqdm()
from config import (RL_GAMMA, RL_LR, RL_BATCH_SIZE, K_PATHS, PHI_FIXED, ACTION_DIM)
from .base import BaseOnlineScheduler
from .da_mppo import execute_schedule, compute_reward
from scheduling.online.time_offset import action_to_path_offset, offset_index_to_us


class QTASBaseline(BaseOnlineScheduler):
    """Q-TAS 对比算法，使用 Q 网络在离散路径/偏移动作空间中选取调度动作。"""

    STATE_DIM    = 32
    REPLAY_SIZE  = 2000
    MIN_REPLAY   = 200
    TARGET_UPDATE = 50

    def __init__(self, seed=42):
        super().__init__(name='Q-TAS', seed=seed)
        self.K       = K_PATHS
        self.epsilon = 1.0
        self.eps_min = 0.05
        self.eps_dec = 0.995
        self.q_net   = self._net()
        self.t_net   = self._net()
        self.t_net.load_state_dict(self.q_net.state_dict())
        self.opt     = optim.Adam(self.q_net.parameters(), lr=RL_LR)
        self.replay  = []
        self.steps   = 0

    def _net(self):
        """构造 Q 值网络，输出每个离散动作的价值估计。"""

        return nn.Sequential(nn.Linear(self.STATE_DIM,128),nn.ReLU(),
                             nn.Linear(128,128),nn.ReLU(),
                             nn.Linear(128,ACTION_DIM))

    def _state(self, flow_i, slot_matrix):
        """构造 Q-TAS 使用的紧凑状态向量。"""

        s = np.zeros(self.STATE_DIM, dtype=np.float32)
        s[0] = flow_i.get('priority',1) / 7.0
        s[1] = min(flow_i['size_bytes'] / 1500.0, 1.0)
        dl   = flow_i.get('deadline_us') or 20000
        s[2] = min(dl / 20000.0, 1.0)
        for idx, (key, intervals) in enumerate(list(slot_matrix.occupancy.items())[:16]):
            s[3+idx] = min(len(intervals) / 10.0, 1.0)
        return s

    def _ak(self, a):
        """将一维动作编号解码为路径编号和偏移编号。"""

        return action_to_path_offset(a, PHI_FIXED)

    def train(self, n_epochs=500, steps_per_epoch=64, static_flows=None,
              dep_matrix=None, initial_slot=None, initial_sched=None, **kw):
        """在第三章初始时隙占用上训练 Q-TAS 基线。"""

        from scheduling.online.slot_matrix import build_initial_slot_matrix
        from data.data_generator import load_or_generate_flows
        from network.topology import get_end_systems
        from network.flow_model import generate_burst_tt_flow

        print("[Q-TAS] 开始训练...")
        if static_flows is None:
            static_flows = load_or_generate_flows(self.G, n=100, seed=self.seed)
        es = get_end_systems(self.G)
        if initial_slot is None:
            initial_slot, _ = build_initial_slot_matrix(static_flows, self.G)
        else:
            initial_slot = initial_slot.copy()
        cnt = 10000

        pbar = _tqdm(range(n_epochs), desc='[Q-TAS]', unit='ep',
                     dynamic_ncols=True, leave=True)
        for epoch in pbar:
            slot = initial_slot.copy()
            for _ in range(steps_per_epoch):
                flow_i = generate_burst_tt_flow(
                    cnt, es, self.rng, graph=self.G); cnt += 1
                s      = self._state(flow_i, slot)
                cps    = self._get_candidate_paths(flow_i, self.K)
                if self.rng.random() < self.epsilon:
                    a = int(self.rng.integers(ACTION_DIM))
                else:
                    with torch.no_grad():
                        a = self.q_net(torch.tensor(s, dtype=torch.float32
                                                    ).unsqueeze(0)).argmax().item()
                k, offset_idx = self._ak(a)
                d = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                ok, e2e, _ = execute_schedule(flow_i, k, d, cps, slot, self.G)
                r  = compute_reward(ok, e2e, flow_i.get('deadline_us'))
                ns = self._state(flow_i, slot)
                self.replay.append((s, a, r, ns, 0.0))
                if len(self.replay) > self.REPLAY_SIZE:
                    self.replay.pop(0)
                if len(self.replay) >= self.MIN_REPLAY:
                    self._update()
                self.steps += 1
                if self.steps % self.TARGET_UPDATE == 0:
                    self.t_net.load_state_dict(self.q_net.state_dict())
            self.epsilon = max(self.eps_min, self.epsilon * self.eps_dec)
            pbar.set_postfix({'ε': f'{self.epsilon:.3f}'})
        self.trained = True; print("[Q-TAS] 训练完成")

    def _update(self):
        """从经验回放池采样并执行一次 DQN 目标更新。"""

        idx   = self.rng.integers(0, len(self.replay),
                                  size=min(RL_BATCH_SIZE, len(self.replay)))
        batch = [self.replay[i] for i in idx]
        s,a,r,ns,d = zip(*batch)
        s_t  = torch.tensor(np.array(s),  dtype=torch.float32)
        a_t  = torch.tensor(a, dtype=torch.long)
        r_t  = torch.tensor(r, dtype=torch.float32)
        ns_t = torch.tensor(np.array(ns), dtype=torch.float32)
        d_t  = torch.tensor(d, dtype=torch.float32)
        qc   = self.q_net(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            qt = r_t + RL_GAMMA * self.t_net(ns_t).max(1)[0] * (1-d_t)
        loss = F.mse_loss(qc, qt)
        self.opt.zero_grad(); loss.backward(); self.opt.step()

    def online_inference(self, target_flows, dep_matrix, flow_index,
                         slot_matrix, scheduled_info, failed_edge=None):
        """使用当前 Q 网络对在线到达流选择动作并尝试调度。"""

        self.q_net.eval()
        if failed_edge:
            from network.topology import mark_link_failed
            mark_link_failed(self.G, *failed_edge)
        sorted_flows = sorted(target_flows, key=lambda f: f.get('priority',0), reverse=True)
        results = {}
        with torch.no_grad():
            for flow_i in sorted_flows:
                s   = self._state(flow_i, slot_matrix)
                cps = self._get_candidate_paths(flow_i, self.K)
                t0  = time.time()
                a   = self.q_net(torch.tensor(s, dtype=torch.float32
                                              ).unsqueeze(0)).argmax().item()
                inf = (time.time()-t0)*1e6
                k, offset_idx = self._ak(a)
                d = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                ok, e2e, recs = execute_schedule(flow_i, k, d, cps, slot_matrix, self.G)
                if ok:
                    scheduled_info[flow_i['flow_id']] = {
                        'path': cps[k], 'start_us': float(d),
                        'end_us': float(d)+e2e, 'records': recs}
                results[flow_i['flow_id']] = {
                    'success': ok, 'e2e_us': e2e if ok else None, 'inference_us': inf}
        return results
