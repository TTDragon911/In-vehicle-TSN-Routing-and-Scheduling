"""
离线调度算法注册表

新增对比算法步骤：
  1. 在此目录下新建 <algo_name>.py，继承 BaseOfflineScheduler
  2. 在 ALGORITHM_REGISTRY 中添加一行：'NAME': YourClass
  3. 无需修改其他文件，实验框架会自动发现

当前已注册算法：
  IPSO  — 论文提出的改进PSO（proposed）
  PSO   — 标准PSO（baseline）
  GSKA  — 求解器知识型算法（baseline）
  IGWO  — 改进灰狼优化（baseline）
"""

from .ipso import IPSOScheduler
from .pso  import PSOScheduler
from .gska import GSKAScheduler
from .igwo import IGWOScheduler

# ── 注册表：按此顺序在实验中出现 ──────────────────────────────────
# 新增算法时只需在此添加一行
ALGORITHM_REGISTRY = {
    'IPSO': IPSOScheduler,   # 提出算法（排首位）
    'PSO':  PSOScheduler,
    'GSKA': GSKAScheduler,
    'IGWO': IGWOScheduler,
    # 示例：新算法接入
    # 'DE':   DEScheduler,
    # 'GWO':  GWOScheduler,
}

PROPOSED_ALGORITHM = 'IPSO'   # 标记提出算法（用于可视化标注）

__all__ = list(ALGORITHM_REGISTRY.keys()) + ['ALGORITHM_REGISTRY', 'PROPOSED_ALGORITHM']
