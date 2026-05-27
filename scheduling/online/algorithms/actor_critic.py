"""
DA-MPPO神经网络模块

论文第四章：轻量级状态编码器 + Actor-Critic双网络

LightweightEncoder（算法4-2中的特征提取部分）：
  S_res  → 1D-CNN（提取时隙占用的局部特征）
  S_topo → FC层
  S_dep  → FC层
  融合   → 统一状态嵌入 h(s_t) ∈ R^{embed_dim}

Actor: π_θ(a_t | s_t)  — 输出动作概率分布
Critic: V_φ(s_t)       — 输出状态价值估计
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from config import RES_DIM, TOPO_DIM, DEP_DIM, ACTION_DIM, EMBED_DIM


class LightweightEncoder(nn.Module):
    """
    三类状态特征融合编码器。

    S_res → 1D-CNN（捕获时隙占用的时间局部相关性）
    S_topo, S_dep → FC层（处理全局结构和依赖信息）
    输出：状态嵌入 h(s_t) ∈ R^{embed_dim}
    """

    def __init__(self, res_dim=RES_DIM, topo_dim=TOPO_DIM, dep_dim=DEP_DIM,
                 hidden_dim=128, embed_dim=EMBED_DIM):
        super().__init__()
        self.embed_dim = embed_dim

        # 1D-CNN处理资源位图（S_res）
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),   # 固定输出长度，适应不同res_dim
        )
        cnn_out_dim = 32 * 16          # = 512

        # FC处理拓扑与依赖特征
        self.topo_fc = nn.Sequential(nn.Linear(topo_dim, hidden_dim), nn.ReLU())
        self.dep_fc  = nn.Sequential(nn.Linear(dep_dim,  hidden_dim), nn.ReLU())

        # 融合层
        fuse_dim = cnn_out_dim + hidden_dim + hidden_dim
        self.fusion = nn.Sequential(nn.Linear(fuse_dim, embed_dim), nn.ReLU())

    def forward(self, s_res, s_topo, s_dep):
        """编码三类状态特征并输出统一状态嵌入。"""

        x_res  = self.cnn(s_res.unsqueeze(1))    # (B, 32, 16)
        x_res  = x_res.view(x_res.size(0), -1)   # (B, 512)
        x_topo = self.topo_fc(s_topo)
        x_dep  = self.dep_fc(s_dep)
        h = self.fusion(torch.cat([x_res, x_topo, x_dep], dim=-1))
        return h


class Actor(nn.Module):
    """策略网络 π_θ，输出动作logits（掩码后Softmax采样）"""

    def __init__(self, embed_dim=EMBED_DIM, action_dim=ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.Tanh(),
            nn.Linear(128, action_dim),
        )

    def forward(self, h):
        """根据状态嵌入输出未归一化动作 logits。"""

        return self.net(h)

    def masked_action(self, h, mask_flat):
        """在非法动作上叠加负无穷掩码后计算动作概率。"""

        logits = self.net(h) + mask_flat  # mask_flat: 0=合法, NEG_INF=非法
        return F.softmax(logits, dim=-1)

    def select_action(self, h, mask_flat, greedy=False):
        """按掩码后的策略分布采样或贪心选择动作。"""

        probs  = self.masked_action(h, mask_flat)
        if greedy:
            action = probs.argmax(dim=-1)
        else:
            action = torch.distributions.Categorical(probs).sample()
        log_prob = torch.log(
            probs.gather(1, action.unsqueeze(-1)) + 1e-8
        ).squeeze(-1)
        return action, log_prob, probs


class Critic(nn.Module):
    """价值网络 V_φ，输出标量价值估计"""

    def __init__(self, embed_dim=EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, h):
        """输出状态价值估计 V(s)。"""

        return self.net(h).squeeze(-1)


class DAMPPOModel(nn.Module):
    """DA-MPPO完整模型：Encoder + Actor + Critic"""

    def __init__(self, res_dim=RES_DIM, topo_dim=TOPO_DIM, dep_dim=DEP_DIM,
                 action_dim=ACTION_DIM, hidden_dim=128, embed_dim=EMBED_DIM):
        super().__init__()
        self.encoder = LightweightEncoder(res_dim, topo_dim, dep_dim,
                                          hidden_dim, embed_dim)
        self.actor   = Actor(embed_dim, action_dim)
        self.critic  = Critic(embed_dim)

    def get_action(self, s_res, s_topo, s_dep, mask_flat, greedy=False):
        """完成状态编码、动作选择和价值估计，用于训练采样与在线推理。"""

        h = self.encoder(s_res, s_topo, s_dep)
        action, log_prob, probs = self.actor.select_action(h, mask_flat, greedy)
        value = self.critic(h)
        return action, log_prob, value, probs

    def evaluate(self, s_res, s_topo, s_dep, actions, mask_flat):
        """计算给定动作的 log-prob、熵和价值，用于 PPO 损失。"""

        h       = self.encoder(s_res, s_topo, s_dep)
        logits  = self.actor.net(h) + mask_flat
        probs   = F.softmax(logits, dim=-1)
        dist    = torch.distributions.Categorical(probs)
        log_prob = dist.log_prob(actions)
        entropy  = dist.entropy()
        value    = self.critic(h)
        return log_prob, entropy, value
