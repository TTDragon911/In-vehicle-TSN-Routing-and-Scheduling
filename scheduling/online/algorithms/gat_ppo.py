"""GAT-PPO（图注意力网络 + PPO）对比算法"""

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
                    DEP_DIM, TOPO_DIM)
from .base import BaseOnlineScheduler
from .da_mppo import execute_schedule, compute_reward, compute_gae
from scheduling.online.time_offset import action_to_path_offset, offset_index_to_us


class GATLayer(nn.Module):
    """单层图注意力网络，用于从拓扑邻接关系提取结构特征。"""

    def __init__(self, in_dim, out_dim, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.hd      = out_dim // n_heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * self.hd, 1, bias=False)

    def forward(self, x, adj):
        """根据节点特征和邻接矩阵计算注意力聚合后的节点表示。"""

        N, h = x.size(0), self.W(x).view(x.size(0), self.n_heads, self.hd)
        h_i  = h.unsqueeze(1).expand(N, N, self.n_heads, self.hd)
        h_j  = h.unsqueeze(0).expand(N, N, self.n_heads, self.hd)
        e    = F.leaky_relu(self.a(torch.cat([h_i, h_j], -1)).squeeze(-1), 0.2)
        e    = e.masked_fill((adj.unsqueeze(-1) == 0), -1e9)
        alpha = F.softmax(e, dim=1)
        out  = (alpha.unsqueeze(-1) * h_j).sum(1).view(N, -1)
        return F.elu(out)


class _GATPPONet(nn.Module):
    """GAT-PPO 基线网络，将拓扑图嵌入与依赖特征输入 PPO 头。"""

    def __init__(self, node_feat=4, action_dim=ACTION_DIM, gat_out=32, heads=4):
        super().__init__()
        hd = gat_out * heads
        self.gat1  = GATLayer(node_feat, hd, heads)
        self.gat2  = GATLayer(hd, hd, heads)
        self.actor  = nn.Sequential(nn.Linear(hd + DEP_DIM, 128), nn.Tanh(),
                                    nn.Linear(128, action_dim))
        self.critic = nn.Sequential(nn.Linear(hd + DEP_DIM, 128), nn.Tanh(),
                                    nn.Linear(128, 1))

    def _adj(self, G, n):
        """从当前活动拓扑构造 GAT 使用的邻接矩阵。"""

        adj = torch.zeros(n, n)
        for u, v, d in G.edges(data=True):
            if u < n and v < n and not d.get('failed', False):
                adj[u][v] = adj[v][u] = 1
        return adj

    def _feats(self, G, n):
        """构造节点类型和度数归一化组成的轻量节点特征。"""

        f = torch.zeros(n, 4)
        for nd, d in G.nodes(data=True):
            if nd >= n: continue
            f[nd, 0] = 1.0 if d.get('type') == 'VCC'       else 0.0
            f[nd, 1] = 1.0 if d.get('type') == 'ZCU'       else 0.0
            f[nd, 2] = 1.0 if d.get('type') == 'EndSystem' else 0.0
            f[nd, 3] = G.degree(nd) / 10.0
        return f

    def forward(self, G, s_dep, n=TOPO_DIM):
        """输出图级拓扑嵌入与依赖特征拼接后的策略输入。"""

        adj  = self._adj(G, n)
        feat = self._feats(G, n)
        h    = self.gat2(self.gat1(feat, adj), adj).mean(0, keepdim=True)
        return torch.cat([h, s_dep.unsqueeze(0)], dim=-1)

    def get_action(self, G, s_dep, greedy=False, n=TOPO_DIM):
        """根据图嵌入策略分布采样或贪心选择动作。"""

        x     = self.forward(G, s_dep, n)
        probs = F.softmax(self.actor(x), -1)
        a     = probs.argmax(-1) if greedy else torch.distributions.Categorical(probs).sample()
        lp    = torch.log(probs.gather(1, a.unsqueeze(-1)) + 1e-8).squeeze(-1)
        v     = self.critic(x).squeeze(-1)
        return a, lp, v


class GATPPOBaseline(BaseOnlineScheduler):
    """图注意力 PPO 对比算法，用于评估显式拓扑编码的影响。"""

    def __init__(self, seed=42):
        super().__init__(name='GAT-PPO', seed=seed)
        self.K     = K_PATHS
        self.model = _GATPPONet()
        self.opt   = optim.Adam(self.model.parameters(), lr=RL_LR)
        self.n_nodes = TOPO_DIM

    def _ak(self, a):
        """将一维动作编号解码为路径编号和偏移编号。"""

        return action_to_path_offset(a, PHI_FIXED)

    def _dep_vec(self, flow_i, dep_matrix, flow_index):
        """从 DEP 矩阵中提取当前流的依赖比例特征。"""

        s = np.zeros(DEP_DIM, dtype=np.float32)
        fi = flow_index.get(flow_i['flow_id'], -1)
        if fi >= 0 and dep_matrix is not None and fi < dep_matrix.shape[0]:
            row = dep_matrix[fi]
            s[0] = np.sum(row == 1) / max(len(row), 1)
            s[1] = np.sum(row == -1) / max(len(row), 1)
            s[2] = np.sum(row == 2) / max(len(row), 1)
        return torch.tensor(s, dtype=torch.float32)

    def train(self, n_epochs=500, steps_per_epoch=64, ppo_iters=4,
              static_flows=None, dep_matrix=None, initial_slot=None,
              initial_sched=None):
        """在第三章初始时隙占用上训练 GAT-PPO 基线。"""

        from scheduling.online.slot_matrix import build_initial_slot_matrix
        from scheduling.offline.dep_matrix import generate_dep_matrix
        from data.data_generator import load_or_generate_flows
        from network.topology import get_end_systems
        from network.flow_model import generate_burst_tt_flow

        print("[GAT-PPO] 开始训练...")
        if static_flows is None:
            static_flows = load_or_generate_flows(self.G, n=100, seed=self.seed)
        if dep_matrix is None:
            dep_matrix = generate_dep_matrix(static_flows, seed=self.seed)
        fi = {f['flow_id']: i for i, f in enumerate(static_flows)}
        es = get_end_systems(self.G)
        if initial_slot is None:
            initial_slot, _ = build_initial_slot_matrix(static_flows, self.G)
        else:
            initial_slot = initial_slot.copy()
        cnt = 10000

        pbar = _tqdm(range(n_epochs), desc='[GAT-PPO]', unit='ep',
                     dynamic_ncols=True, leave=True)
        for epoch in pbar:
            slot = initial_slot.copy()
            buf = {'dv':[],'a':[],'lp':[],'v':[],'r':[],'d':[]}
            for _ in range(steps_per_epoch):
                flow_i = generate_burst_tt_flow(
                    cnt, es, self.rng, graph=self.G); cnt += 1
                dv     = self._dep_vec(flow_i, dep_matrix, fi)
                cps    = self._get_candidate_paths(flow_i, self.K)
                a, lp, v = self.model.get_action(self.G, dv, n=self.n_nodes)
                k, offset_idx = self._ak(a.item())
                d = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                ok, e2e, _ = execute_schedule(flow_i, k, d, cps, slot, self.G)
                r = compute_reward(ok, e2e, flow_i.get('deadline_us'))
                buf['dv'].append(dv.numpy()); buf['a'].append(a.item())
                buf['lp'].append(lp.item()); buf['v'].append(v.item())
                buf['r'].append(r); buf['d'].append(0.0)
            if not buf['a']: continue
            nv = buf['v'][1:]+[0.0]
            advs, rets = compute_gae(np.array(buf['r']), buf['v'], nv, np.array(buf['d']))
            advs = (advs-advs.mean())/(advs.std()+1e-8)
            dv_t = torch.tensor(np.array(buf['dv']), dtype=torch.float32)
            a_t  = torch.tensor(buf['a'], dtype=torch.long)
            olp  = torch.tensor(buf['lp'], dtype=torch.float32)
            rt   = torch.tensor(rets, dtype=torch.float32)
            adt  = torch.tensor(advs, dtype=torch.float32)
            n    = len(buf['a'])
            for _ in range(ppo_iters):
                for i in range(0, n, RL_BATCH_SIZE):
                    b   = slice(i, min(i+RL_BATCH_SIZE, n))
                    x = torch.cat(
                        [self.model.forward(self.G, dv, n=self.n_nodes)
                         for dv in dv_t[b]],
                        dim=0,
                    )
                    p   = F.softmax(self.model.actor(x), -1)
                    d2  = torch.distributions.Categorical(p)
                    lp2 = d2.log_prob(a_t[b])
                    ent = d2.entropy()
                    v2  = self.model.critic(x).squeeze(-1)
                    rat = torch.exp(lp2-olp[b])
                    loss= -(torch.min(rat*adt[b],
                            torch.clamp(rat,1-RL_EPSILON,1+RL_EPSILON)*adt[b])).mean() \
                          + RL_BETA1*F.mse_loss(v2,rt[b]) - RL_BETA2*ent.mean()
                    self.opt.zero_grad(); loss.backward(); self.opt.step()
            if buf['a']:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        self.trained = True; print("[GAT-PPO] 训练完成")

    def online_inference(self, target_flows, dep_matrix, flow_index,
                         slot_matrix, scheduled_info, failed_edge=None):
        """对在线到达流执行 GAT-PPO 贪心推理并尝试调度。"""

        self.model.eval()
        if failed_edge:
            from network.topology import mark_link_failed
            mark_link_failed(self.G, *failed_edge)
        sorted_flows = sorted(target_flows, key=lambda f: f.get('priority',0), reverse=True)
        results = {}
        with torch.no_grad():
            for flow_i in sorted_flows:
                dv  = self._dep_vec(flow_i, dep_matrix, flow_index)
                cps = self._get_candidate_paths(flow_i, self.K)
                t0  = time.time()
                a, _, _ = self.model.get_action(self.G, dv, greedy=True, n=self.n_nodes)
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
