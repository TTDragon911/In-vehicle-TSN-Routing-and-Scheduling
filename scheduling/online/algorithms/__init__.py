"""
在线调度算法注册表

新增在线对比算法步骤：
  1. 新建 <algo>.py，继承 BaseOnlineScheduler
  2. 在 ALGORITHM_REGISTRY 中添加一行
  3. ch4_online_exp.py 会自动读取此注册表

当前已注册算法：
  DA-MPPO  — 论文提出算法（proposed）
  PPO      — 标准PPO（无依赖感知掩码）
  GAT-PPO  — 图注意力PPO
  Q-TAS    — Q学习 + 紧凑状态
  IPSO     — IPSO静态重调度（在线模式）
"""

from .da_mppo       import DAMPPO
from .ppo           import PPOBaseline
from .gat_ppo       import GATPPOBaseline
from .q_tas         import QTASBaseline
from .ipso_online   import IPSOOnlineBaseline

ALGORITHM_REGISTRY = {
    'DA-MPPO': DAMPPO,           # 提出算法
    'PPO':     PPOBaseline,
    'GAT-PPO': GATPPOBaseline,
    'Q-TAS':   QTASBaseline,
    'IPSO':    IPSOOnlineBaseline,
    # 示例：新在线算法接入
    # 'SAC':  SACBaseline,
    # 'TD3':  TD3Baseline,
}

PROPOSED_ALGORITHM = 'DA-MPPO'

__all__ = list(ALGORITHM_REGISTRY.keys()) + ['ALGORITHM_REGISTRY', 'PROPOSED_ALGORITHM']
