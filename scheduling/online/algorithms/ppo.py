"""PPO（无掩码标准PPO）对比算法"""

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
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
from config import (RL_GAMMA, RL_LAMBDA_GAE, RL_EPSILON, RL_BETA1, RL_BETA2,
                    RL_LR, RL_BATCH_SIZE, K_PATHS, PHI_FIXED, ACTION_DIM,
                    RES_DIM, TOPO_DIM, DEP_DIM, R_FAIL)
from .base import BaseOnlineScheduler
from .da_mppo import execute_schedule, compute_reward, compute_gae
from scheduling.online.state_builder import build_state_vector
from scheduling.online.time_offset import action_to_path_offset, offset_index_to_us


class _PPONet(nn.Module):
    """不使用 DA-Mask 和多分量编码的标准 PPO 网络。"""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.actor  = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh(),
                                    nn.Linear(128, 128), nn.Tanh(),
                                    nn.Linear(128, action_dim))
        self.critic = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh(),
                                    nn.Linear(128, 1))

    def get_action(self, state, greedy=False):
        """根据扁平状态向量采样或贪心选择动作。"""

        logits = self.actor(state)
        probs  = F.softmax(logits, dim=-1)
        action = probs.argmax(-1) if greedy else torch.distributions.Categorical(probs).sample()
        lp     = torch.log(probs.gather(1, action.unsqueeze(-1)) + 1e-8).squeeze(-1)
        val    = self.critic(state).squeeze(-1)
        return action, lp, val

    def evaluate(self, state, actions):
        """计算 PPO 更新所需的动作 log-prob、熵和价值估计。"""

        probs   = F.softmax(self.actor(state), dim=-1)
        dist    = torch.distributions.Categorical(probs)
        return dist.log_prob(actions), dist.entropy(), self.critic(state).squeeze(-1)


class PPOBaseline(BaseOnlineScheduler):
    """第四章标准 PPO 对比算法，不使用依赖感知动作掩码。"""

    STATE_DIM = RES_DIM + TOPO_DIM + DEP_DIM

    def __init__(self, seed=42):
        super().__init__(name='PPO', seed=seed)
        self.K     = K_PATHS
        self.model = _PPONet(self.STATE_DIM, ACTION_DIM)
        self.opt   = optim.Adam(self.model.parameters(), lr=RL_LR)

    def _flat_state(self, flow_i, candidate_paths, slot_matrix, dep_matrix, flow_index):
        """将三类状态特征拼接为 PPO 使用的单一向量。"""

        s_res, s_topo, s_dep = build_state_vector(
            flow_i, candidate_paths, slot_matrix, self.G, dep_matrix, flow_index)
        return np.concatenate([s_res, s_topo, s_dep])

    def _ak(self, a):
        """将一维动作编号解码为路径编号和偏移编号。"""

        return action_to_path_offset(a, PHI_FIXED)

    def train(self, n_epochs=500, steps_per_epoch=64, ppo_iters=4,
              static_flows=None, dep_matrix=None, initial_slot=None,
              initial_sched=None):
        """
        在第三章初始时隙占用上训练 PPO 基线。

        该基线观察与 DA-MPPO 相同的状态信息，但不在策略采样前使用 DA-Mask
        过滤非法动作，因此用于衡量依赖感知掩码和结构化编码的贡献。
        """

        from scheduling.online.slot_matrix import build_initial_slot_matrix
        from scheduling.offline.dep_matrix import generate_dep_matrix
        from data.data_generator import load_or_generate_flows
        from network.topology import get_end_systems
        from network.flow_model import generate_burst_tt_flow

        print("[PPO] 开始训练...")
        if static_flows is None:
            static_flows = load_or_generate_flows(self.G, n=100, seed=self.seed)
        if dep_matrix is None:
            dep_matrix = generate_dep_matrix(static_flows, seed=self.seed)

        if initial_slot is None:
            initial_slot, _ = build_initial_slot_matrix(static_flows, self.G)
        else:
            initial_slot = initial_slot.copy()
        fi   = {f['flow_id']: i for i, f in enumerate(static_flows)}
        es   = get_end_systems(self.G)
        cnt  = 10000

        pbar = _tqdm(range(n_epochs), desc='[PPO]', unit='ep',
                     dynamic_ncols=True, leave=True)
        for epoch in pbar:
            slot = initial_slot.copy()
            bufs = {'s':[],'a':[],'lp':[],'v':[],'r':[],'d':[]}
            for _ in range(steps_per_epoch):
                flow_i = generate_burst_tt_flow(
                    cnt, es, self.rng, graph=self.G); cnt += 1
                cps    = self._get_candidate_paths(flow_i, self.K)
                st     = self._flat_state(flow_i, cps, slot, dep_matrix, fi)
                s_t    = torch.tensor(st, dtype=torch.float32).unsqueeze(0)
                a, lp, v = self.model.get_action(s_t)
                k, offset_idx = self._ak(a.item())
                d = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                ok, e2e, _ = execute_schedule(flow_i, k, d, cps, slot, self.G)
                r = compute_reward(ok, e2e, flow_i.get('deadline_us'))
                bufs['s'].append(st); bufs['a'].append(a.item())
                bufs['lp'].append(lp.item()); bufs['v'].append(v.item())
                bufs['r'].append(r); bufs['d'].append(0.0)

            if not bufs['a']: continue
            nv = bufs['v'][1:] + [0.0]
            advs, rets = compute_gae(np.array(bufs['r']), bufs['v'], nv,
                                     np.array(bufs['d']))
            advs = (advs - advs.mean()) / (advs.std() + 1e-8)
            s_t  = torch.tensor(np.array(bufs['s']), dtype=torch.float32)
            a_t  = torch.tensor(bufs['a'], dtype=torch.long)
            olp  = torch.tensor(bufs['lp'], dtype=torch.float32)
            r_t  = torch.tensor(rets, dtype=torch.float32)
            ad_t = torch.tensor(advs, dtype=torch.float32)
            n    = len(bufs['a'])
            for _ in range(ppo_iters):
                for i in range(0, n, RL_BATCH_SIZE):
                    b = slice(i, min(i+RL_BATCH_SIZE, n))
                    lp2, ent, v2 = self.model.evaluate(s_t[b], a_t[b])
                    rat  = torch.exp(lp2 - olp[b])
                    loss = -(torch.min(rat*ad_t[b],
                             torch.clamp(rat,1-RL_EPSILON,1+RL_EPSILON)*ad_t[b])).mean() \
                           + RL_BETA1*F.mse_loss(v2, r_t[b]) - RL_BETA2*ent.mean()
                    self.opt.zero_grad(); loss.backward(); self.opt.step()
            if bufs['a']:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        self.trained = True
        print("[PPO] 训练完成")

    def online_inference(self, target_flows, dep_matrix, flow_index,
                         slot_matrix, scheduled_info, failed_edge=None):
        """对在线到达流执行贪心策略推理并尝试写入 SlotMatrix。"""

        self.model.eval()
        if failed_edge:
            from network.topology import mark_link_failed
            mark_link_failed(self.G, *failed_edge)
        sorted_flows = sorted(target_flows, key=lambda f: f.get('priority',0), reverse=True)
        results = {}
        with torch.no_grad():
            for flow_i in sorted_flows:
                cps = self._get_candidate_paths(flow_i, self.K)
                st  = self._flat_state(flow_i, cps, slot_matrix, dep_matrix, flow_index)
                t0  = time.time()
                a, _, _ = self.model.get_action(
                    torch.tensor(st, dtype=torch.float32).unsqueeze(0), greedy=True)
                inf = (time.time()-t0)*1e6
                k, offset_idx = self._ak(a.item())
                d = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                ok, e2e, recs = execute_schedule(flow_i, k, d, cps, slot_matrix, self.G)
                if ok:
                    scheduled_info[flow_i['flow_id']] = {
                        'path': cps[k], 'start_us': float(d),
                        'end_us': float(d)+e2e, 'records': recs}
                results[flow_i['flow_id']] = {
                    'success': ok, 'e2e_us': e2e if ok else None, 'inference_us': inf}
        return results
