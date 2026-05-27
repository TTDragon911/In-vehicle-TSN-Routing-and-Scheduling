"""
DA-MPPO：依赖感知多路径近端策略优化（论文第四章提出算法）

主要创新点：
  1. 三类状态特征（资源位图+拓扑+依赖）→ LightweightEncoder融合
  2. DA-Mask：基于依赖关系的动作掩码，剔除非法(k,delta)组合
  3. 在线快速推理：训练后固化模型参数，毫秒级响应动态事件

算法流程（对应论文算法4-2）：
  离线训练阶段（第1-14行）：
    1. 初始化环境（静态流+拓扑）
    2. 收集轨迹（掩码采样→执行→计算奖励）
    3. GAE计算优势估计
    4. PPO迭代更新策略网络
  在线推理阶段（第15-24行）：
    5. 接收动态事件（突发TT流/BE流/故障）
    6. 按优先级排序待调度流
    7. 逐流执行DA-Mask + greedy推理 → 执行调度
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import time
import sys, os
try:
    from tqdm import tqdm as _tqdm
except ImportError:
    def _tqdm(it, **kw):
        """在 tqdm 不可用时保持可迭代接口不变。"""

        return it      # tqdm不可用时静默降级
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from utils.progress import get_tqdm
_tqdm = get_tqdm()

from config import (RL_GAMMA, RL_LAMBDA_GAE, RL_EPSILON, RL_BETA1, RL_BETA2,
                    RL_LR, RL_BATCH_SIZE, RL_LAMBDA_DELAY,
                    K_PATHS, PHI_FIXED, ACTION_DIM,
                    RES_DIM, TOPO_DIM, DEP_DIM, EMBED_DIM,
                    R_SUCCESS, R_FAIL)
from .base import BaseOnlineScheduler
from .actor_critic import DAMPPOModel
from scheduling.online.da_mask import generate_mask, NEG_INF
from scheduling.online.state_builder import build_state_vector
from scheduling.online.time_offset import action_to_path_offset, offset_index_to_us
from network.tsn_protocol import calc_transmission_us
from config import BW_BACKBONE_BPS


def compute_reward(scheduled: bool, e2e_us: float,
                   deadline_us: float, lam: float = RL_LAMBDA_DELAY) -> float:
    """计算单步奖励（论文式4-14）"""
    if not scheduled:
        return R_FAIL
    if deadline_us and e2e_us > deadline_us:
        return R_SUCCESS - lam * (e2e_us / deadline_us)
    return R_SUCCESS


def compute_gae(rewards, values, next_values, dones,
                gamma=RL_GAMMA, lam=RL_LAMBDA_GAE):
    """广义优势估计（GAE）"""
    adv = np.zeros_like(rewards, dtype=np.float32)
    last = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1 - dones[t]) - values[t]
        adv[t] = delta + gamma * lam * (1 - dones[t]) * last
        last = adv[t]
    returns = adv + np.array(values, dtype=np.float32)
    return adv, returns


def execute_schedule(flow_i: dict, k: int, delta: int,
                     candidate_paths: list, slot_matrix, G) -> tuple:
    """
    解码动作(k, delta)并执行调度。
    含以太网帧开销的传输时延计算（via tsn_protocol.calc_transmission_us）。

    Returns: (success, e2e_us, records)
    """
    if k >= len(candidate_paths) or not candidate_paths[k]:
        return False, 0, []

    path       = candidate_paths[k]
    size_bytes = flow_i['size_bytes']
    cur        = float(delta)
    records    = []

    for i in range(len(path) - 1):
        edge = (path[i], path[i + 1])
        bw   = G[path[i]][path[i + 1]].get('bandwidth', BW_BACKBONE_BPS)
        trans = calc_transmission_us(size_bytes, bw)
        end_t = cur + trans
        if slot_matrix.is_conflict(edge, cur, end_t):
            return False, 0, []
        records.append((edge, cur, end_t))
        cur = end_t

    for (edge, s, e) in records:
        slot_matrix.allocate(edge, s, e, flow_id=flow_i['flow_id'])

    e2e = cur - float(delta)
    return True, e2e, records


class DAMPPO(BaseOnlineScheduler):
    """
    DA-MPPO在线调度器
    """

    def __init__(self, seed: int = 42):
        super().__init__(name='DA-MPPO', seed=seed)
        self.K      = K_PATHS
        self.device = torch.device('cpu')
        self.model  = DAMPPOModel(
            res_dim=RES_DIM, topo_dim=TOPO_DIM, dep_dim=DEP_DIM,
            action_dim=ACTION_DIM, embed_dim=EMBED_DIM,
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=RL_LR)

    def _action_to_k_delta(self, action_idx: int) -> tuple:
        """将一维动作编号解码为候选路径编号和时间偏移编号。"""

        return action_to_path_offset(action_idx, PHI_FIXED)

    def train(self, n_epochs: int = 500, steps_per_epoch: int = 64,
              ppo_iters: int = 4, static_flows: list = None,
              dep_matrix: np.ndarray = None, initial_slot=None,
              initial_sched=None):
        """
        离线训练阶段（算法4-2 第1-14行）

        Args:
            static_flows: 初始静态流集（用于构建初始环境状态）
            dep_matrix:   静态流依赖矩阵
        """
        from scheduling.online.slot_matrix import build_initial_slot_matrix
        from data.data_generator import load_or_generate_flows
        from scheduling.offline.dep_matrix import generate_dep_matrix

        print(f"[DA-MPPO] 开始离线训练 ({n_epochs} epochs)...")
        self.model.train()

        if static_flows is None:
            static_flows = load_or_generate_flows(self.G, n=100, seed=self.seed)
        if dep_matrix is None:
            dep_matrix = generate_dep_matrix(static_flows, seed=self.seed)

        if initial_slot is None or initial_sched is None:
            initial_slot, initial_sched = build_initial_slot_matrix(
                static_flows, self.G)
        else:
            initial_slot = initial_slot.copy()
            initial_sched = dict(initial_sched)
        flow_index     = {f['flow_id']: i for i, f in enumerate(static_flows)}
        reward_history = []

        from network.flow_model import generate_burst_tt_flow, generate_burst_be_flow
        from network.topology import get_end_systems
        end_systems = get_end_systems(self.G)
        dyn_counter = 10000

        pbar = _tqdm(range(n_epochs), desc='[DA-MPPO]', unit='ep',
                     dynamic_ncols=True, leave=True)
        for epoch in pbar:
            slot_matrix = initial_slot.copy()
            scheduled_info = dict(initial_sched)
            buf_res, buf_topo, buf_dep = [], [], []
            buf_act, buf_lp, buf_val  = [], [], []
            buf_rew, buf_don, buf_msk = [], [], []
            epoch_rew = 0.0; epoch_ok = 0; epoch_tot = 0

            for _ in range(steps_per_epoch):
                # 随机生成动态事件（突发TT流）
                flow_i = generate_burst_tt_flow(
                    dyn_counter, end_systems, self.rng, graph=self.G)
                dyn_counter += 1
                epoch_tot  += 1

                candidate_paths = self._get_candidate_paths(flow_i, self.K)
                s_res, s_topo, s_dep = build_state_vector(
                    flow_i, candidate_paths, slot_matrix,
                    self.G, dep_matrix, flow_index)

                mask, phi_i = generate_mask(
                    flow_i, candidate_paths, slot_matrix,
                    dep_matrix, flow_index, scheduled_info, self.G,
                    K=self.K, phi_override=PHI_FIXED)
                mask_flat = torch.tensor(mask.flatten(), dtype=torch.float32
                                         ).unsqueeze(0)

                # 无合法动作
                if mask_flat.eq(0).sum().item() == 0:
                    buf_rew.append(R_FAIL)
                    buf_don.append(1.0)
                    epoch_rew += R_FAIL
                    continue

                s_res_t  = torch.tensor(s_res,  dtype=torch.float32).unsqueeze(0)
                s_topo_t = torch.tensor(s_topo, dtype=torch.float32).unsqueeze(0)
                s_dep_t  = torch.tensor(s_dep,  dtype=torch.float32).unsqueeze(0)

                act, lp, val, _ = self.model.get_action(
                    s_res_t, s_topo_t, s_dep_t, mask_flat, greedy=False)
                k, offset_idx = self._action_to_k_delta(act.item())
                delta = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                ok, e2e, recs = execute_schedule(
                    flow_i, k, delta, candidate_paths, slot_matrix, self.G)
                rew = compute_reward(ok, e2e, flow_i.get('deadline_us'))

                if ok:
                    epoch_ok += 1
                    scheduled_info[flow_i['flow_id']] = {
                        'path': candidate_paths[k],
                        'start_us': float(delta), 'end_us': float(delta) + e2e,
                        'records': recs,
                    }

                buf_res.append(s_res); buf_topo.append(s_topo); buf_dep.append(s_dep)
                buf_act.append(act.item()); buf_lp.append(lp.item())
                buf_val.append(val.item())
                buf_rew.append(rew); buf_don.append(0.0)
                buf_msk.append(mask_flat.squeeze(0).numpy())
                epoch_rew += rew

            if not buf_act:
                continue

            next_vals = buf_val[1:] + [0.0]
            advs, rets = compute_gae(
                np.array(buf_rew[:len(buf_act)]), buf_val, next_vals,
                np.array(buf_don[:len(buf_act)]))
            advs = (advs - advs.mean()) / (advs.std() + 1e-8)

            s_res_arr  = torch.tensor(np.array(buf_res),  dtype=torch.float32)
            s_topo_arr = torch.tensor(np.array(buf_topo), dtype=torch.float32)
            s_dep_arr  = torch.tensor(np.array(buf_dep),  dtype=torch.float32)
            acts_t     = torch.tensor(buf_act, dtype=torch.long)
            old_lp_t   = torch.tensor(buf_lp,  dtype=torch.float32)
            rets_t     = torch.tensor(rets,     dtype=torch.float32)
            adv_t      = torch.tensor(advs,     dtype=torch.float32)
            msk_arr    = torch.tensor(np.array(buf_msk), dtype=torch.float32)

            n = len(buf_act)
            for _ in range(ppo_iters):
                idx = np.random.permutation(n)
                for start in range(0, n, RL_BATCH_SIZE):
                    b = idx[start:start + RL_BATCH_SIZE]
                    lp2, ent, val2 = self.model.evaluate(
                        s_res_arr[b], s_topo_arr[b], s_dep_arr[b],
                        acts_t[b], msk_arr[b])
                    ratio    = torch.exp(lp2 - old_lp_t[b])
                    clip_adv = torch.clamp(ratio, 1 - RL_EPSILON, 1 + RL_EPSILON) * adv_t[b]
                    pol_loss = -torch.min(ratio * adv_t[b], clip_adv).mean()
                    val_loss = F.mse_loss(val2, rets_t[b])
                    loss     = pol_loss + RL_BETA1 * val_loss - RL_BETA2 * ent.mean()
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                    self.optimizer.step()

            sr = epoch_ok / max(epoch_tot, 1)
            avg_rew = epoch_rew / max(epoch_tot, 1)
            reward_history.append(avg_rew)
            pbar.set_postfix({'SR': f'{sr:.3f}', 'Rew': f'{avg_rew:.4f}',
                              'loss': f'{loss.item():.4f}' if buf_act else 'N/A'})

        self.trained = True
        print("[DA-MPPO] 训练完成")
        return reward_history

    def online_inference(
        self, target_flows, dep_matrix, flow_index,
        slot_matrix, scheduled_info, failed_edge=None,
    ) -> dict:
        """
        在线推理（算法4-2 第15-24行）
        """
        self.model.eval()

        # 处理链路故障：标记故障边，释放受影响流时隙
        if failed_edge is not None:
            u, v = failed_edge
            from network.topology import mark_link_failed
            mark_link_failed(self.G, u, v)
            affected = [fid for fid, info in scheduled_info.items()
                        if any((info['path'][i] == u and info['path'][i+1] == v)
                               or (info['path'][i] == v and info['path'][i+1] == u)
                               for i in range(len(info['path']) - 1))]
            for fid in affected:
                slot_matrix.release_flow(fid)
                scheduled_info.pop(fid, None)

        sorted_flows = sorted(target_flows,
                               key=lambda f: f.get('priority', 0), reverse=True)
        results = {}

        with torch.no_grad():
            for flow_i in sorted_flows:
                candidate_paths = self._get_candidate_paths(flow_i, self.K)
                s_res, s_topo, s_dep = build_state_vector(
                    flow_i, candidate_paths, slot_matrix,
                    self.G, dep_matrix, flow_index)
                mask, _ = generate_mask(
                    flow_i, candidate_paths, slot_matrix,
                    dep_matrix, flow_index, scheduled_info, self.G,
                    K=self.K, phi_override=PHI_FIXED)
                mask_flat = torch.tensor(mask.flatten(),
                                          dtype=torch.float32).unsqueeze(0)

                if mask_flat.eq(0).sum().item() == 0:
                    results[flow_i['flow_id']] = {
                        'success': False, 'e2e_us': None, 'inference_us': 0.0}
                    continue

                t0 = time.time()
                s_res_t  = torch.tensor(s_res,  dtype=torch.float32).unsqueeze(0)
                s_topo_t = torch.tensor(s_topo, dtype=torch.float32).unsqueeze(0)
                s_dep_t  = torch.tensor(s_dep,  dtype=torch.float32).unsqueeze(0)
                act, _, _, _ = self.model.get_action(
                    s_res_t, s_topo_t, s_dep_t, mask_flat, greedy=True)
                inf_us = (time.time() - t0) * 1e6

                k, offset_idx = self._action_to_k_delta(act.item())
                delta = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                ok, e2e, recs = execute_schedule(
                    flow_i, k, delta, candidate_paths, slot_matrix, self.G)

                if ok:
                    scheduled_info[flow_i['flow_id']] = {
                        'path': candidate_paths[k],
                        'start_us': float(delta),
                        'end_us':   float(delta) + e2e,
                        'records':  recs,
                    }

                results[flow_i['flow_id']] = {
                    'success': ok,
                    'e2e_us':  e2e if ok else None,
                    'inference_us': inf_us,
                }

        return results
