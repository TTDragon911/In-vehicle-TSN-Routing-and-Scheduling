"""
全局配置参数 — 车载TSN路由与调度系统

单位约定：
  离线调度 (Chapter 3): 毫秒 (ms)
  在线调度 (Chapter 4): 微秒 (μs)

时延模型说明：
  离线调度默认计入传输时延（transmission delay）和时隙偏移时延（offset），
  不计入排队时延（queuing）和传播时延（propagation）。
  车内链路≤5m，传播时延<25ns，相比μs级传输时延可忽略。
  若需做完整物理时延对比实验，将 PROC_DELAY_ENABLE / PROP_DELAY_ENABLE 设为 True。
"""

# ── 时延模型开关 ──────────────────────────────────────────────────
PROC_DELAY_ENABLE = False   # False=仅传输+偏移时延；True=含交换机处理延迟
PROP_DELAY_ENABLE = False   # True=含传播延迟（车内<25ns，通常忽略）

# ── 网络物理参数 ─────────────────────────────────────────────────
BW_BACKBONE_BPS = 100_000_000      # 骨干链路带宽：100 Mbps
BW_ACCESS_BPS   = 100_000_000      # 接入链路带宽：100 Mbps（SW→传感器/执行器）

PROP_DELAY_US_PER_M     = 0.0      # 实验默认不计传播延迟；完整物理仿真可改为0.005
CABLE_LENGTH_BACKBONE_M = 5.0      # 保留物理参数；仅当PROP_DELAY_US_PER_M>0时参与传播延迟计算
CABLE_LENGTH_ACCESS_M   = 1.0      # 保留物理参数；仅当PROP_DELAY_US_PER_M>0时参与传播延迟计算

SW_PROC_DELAY_US = 0.0             # 交换机转发处理延迟（μs）；默认设为0

# 以太网帧开销（bytes）
# 组成：目的MAC(6)+源MAC(6)+EtherType(2) = 14B；VLAN标签4B；FCS校验4B；帧间隙12B
ETH_HEADER_BYTES   = 0
VLAN_TAG_BYTES     = 0
ETH_FCS_BYTES      = 0
ETH_IFG_BYTES      = 0
ETH_OVERHEAD_BYTES = ETH_HEADER_BYTES + VLAN_TAG_BYTES + ETH_FCS_BYTES + ETH_IFG_BYTES

ETH_MIN_PAYLOAD = 0      # 流大小已视为实际上线帧长，默认不再补最小帧或额外开销
ETH_MAX_PAYLOAD = 1500   # 标准MTU（bytes）

# ── TSN协议参数 ──────────────────────────────────────────────────
N_QUEUES      = 8      # IEEE 802.1Q规定8个优先级队列（PCP 0~7，7为最高）
GCL_SLOT_US   = 1.0    # GCL时隙粒度（μs）；用于门控时间离散化，独立于链路带宽
GUARD_BAND_US = 1.0    # 保护带（μs）；防止低优先级帧抢占TT时隙窗口边界

'''
    典型业务流周期集合（ms）；LCM=200ms，即调度超周期。
    该集合用于覆盖车载TSN中不同实时性等级的周期业务：
    5/10/20ms主要表示高实时TT业务，可对应控制指令、感知数据或融合结果；
    100/200ms主要表示低频状态上报、诊断信息或非强实时控制类业务。
    同一周期可对应多种业务类型，同一业务类型也可根据实时性需求配置不同周期。
'''
TYPICAL_PERIODS_MS = [5, 10, 20, 100, 200]

# ── 离线调度参数（Chapter 3）────────────────────────────────────
OFFLINE_BANDWIDTH_BPS = BW_BACKBONE_BPS

# RACFP链流划分权重
# W1+W2+W3 应归一化为1.0；优先级和帧大小各占40%，截止时间20%
RACFP_LAMBDA = 0.5   # 依赖关系密度控制参数λ，用于控制协作/顺序依赖候选流对的抽样比例
RACFP_W1     = 0.4   # 优先级相似性权重（TT流优先级差异越小越倾向合并）
RACFP_W2     = 0.4   # 帧大小相似性权重（传输时延接近的流合并后GCL冲突更少）
RACFP_W3     = 0.2   # 截止时间相似性权重（截止时间差异影响调度紧迫度）
RACFP_CRITICAL_SINGLETON_GROUP_SIZE = 4
RACFP_SINGLETON_DELAY_RATIO_THRESHOLD = 0.8
RACFP_CRITICAL_SINGLETON_PRIORITY = 7
RACFP_CRITICAL_SINGLETON_DEADLINE_MS = 10.0
RACFP_CRITICAL_SINGLETON_MIN_HOPS = 4
RACFP_CRITICAL_SINGLETON_SIZE_BYTES = 1000
RACFP_RESTARTS_BY_FLOW_SIZE = {
    50: 3,
    100: 2,
    150: 2,
    200: 2,
    250: 2,
    300: 2,
}
RACFP_DEFAULT_RESTARTS = 2

DELTA_COLLAB_MS = 0.1   # 协作流同步时窗（ms）；rel=2的流需在0.1ms内同时到达目的端

# 目标函数权重：F = W_D·D_ratio + W_F·Failure_rate + W_P·Penalty
# 其中 D_ratio 为端到端时延比率，Failure_rate = sqrt(1 - SR)。
# Penalty 由周期性/链路资源冲突、顺序性和协作性三类惩罚分别归一化后求和得到。
# W_F最大（0.5）表示优先降低调度失败率；W_P次之（0.3）表示减少约束违反；W_D最小（0.2）表示兼顾时延优化。
OBJ_W_PENALTY = 0.3   # 调度惩罚项权重（资源冲突+顺序约束+协作约束）
OBJ_W_FAILURE = 0.5   # 调度失败率项权重；权重最大，确保算法首要目标是调度更多流
OBJ_W_DELAY   = 0.2   # 端到端时延比率权重（成功流的delay/deadline均值）

# 元启发式算法公共参数
# 函数评估总次数 FEs = epoch × pop_size = 30×100 = 3000次
DEFAULT_EPOCH    = 30    # 迭代轮次；30轮在150流规模下约需15-30s，平衡精度与运行时间
DEFAULT_POP_SIZE = 100   # 种群大小；100个粒子

# PSO标准参数（对比基线）
# c1=认知加速度（个体经验），c2=社会加速度（群体经验）；c1+c2≈3.0是经验值
# w=0.6固定惯性权重；相比IPSO的自适应w，平衡全局/局部探索能力较弱
PSO_PARAMS = {
    'epoch':    DEFAULT_EPOCH,
    'pop_size': DEFAULT_POP_SIZE,
    'c1': 1.4,   # 认知加速度：粒子向自身历史最优位置运动的步长系数
    'c2': 1.6,   # 社会加速度：粒子向全局最优位置运动的步长系数
    'w':  0.6,   # 惯性权重（固定）：控制粒子保留当前速度的比例
}

# IPSO改进参数
# 改进1：自适应粒子初始化，位置按各流周期边界初始化，速度边界由 eta·(ub-lb) 确定
# 改进2：动态惯性权重，w = w_min + (w_max-w_min)·cos(pi·t/(2T))，由全局探索平滑过渡到局部搜索
# 改进3：综合学习策略，社会学习目标在全局最优 p_g 与随机粒子历史最优 p_j 之间切换
IPSO_PARAMS = {
    'epoch':    DEFAULT_EPOCH,
    'pop_size': DEFAULT_POP_SIZE,
    'c1':    1.2,   # 个体认知加速系数
    'c2':    2.0,   # 综合学习加速系数
    'w_min': 0.2,   # 惯性权重下限（迭代末期精细搜索）
    'w_max': 0.7,   # 惯性权重上限（迭代初期广域探索）
    'eta':   0.1,   # 速度边界缩放系数，v_max = eta·(ub-lb)
}

# GSKA参数（Gaining-Sharing Knowledge Algorithm）
# pb：知识分享概率，kr：学习比率；GSKA模拟人类知识获取与传播行为
GSKA_PARAMS = {
    'epoch':    DEFAULT_EPOCH,
    'pop_size': DEFAULT_POP_SIZE,
    'pb': 0.4,   # 初级知识分享概率（个体向优秀个体学习的概率）
    'kr': 0.6,   # 知识比率（从种群中汇聚知识的比例）
}

# IGWO参数（Improved Grey Wolf Optimizer）
# a从a_max→a_min衰减，控制探索/开发平衡；tabu_size防止重复访问已搜索区域
IGWO_PARAMS = {
    'epoch':     DEFAULT_EPOCH,
    'pop_size':  DEFAULT_POP_SIZE,
    'a_min':    0.02,   # 控制参数a下限（接近0时完全开发局部区域）
    'a_max':    2.2,    # 控制参数a上限（=2时全局随机探索，略大于标准GWO的2.0）
    'tabu_size': 10,    # 禁忌列表长度（记录近期访问解，避免震荡）
}

# ── 在线调度参数（Chapter 4）────────────────────────────────────
# PPO核心超参数
RL_GAMMA      = 0.99   # 折扣因子；接近1表示Agent重视长期奖励（适合序列调度任务）
RL_LAMBDA_GAE = 0.95   # GAE优势估计衰减；λ=0.95在偏差与方差间取得平衡
RL_EPSILON    = 0.2    # PPO裁剪范围；策略更新步长限制在[1-ε, 1+ε]内防止策略崩溃
RL_BETA1      = 0.5    # 价值函数损失权重（Actor-Critic中Critic的相对重要性）
RL_BETA2      = 0.01   # 熵奖励权重；鼓励策略保持探索多样性，防止过早收敛
RL_LR         = 3e-4   # Adam优化器学习率；3e-4是PPO类算法的经验推荐值
RL_BATCH_SIZE = 64     # 每次梯度更新的样本数
RL_LAMBDA_DELAY = 0.3  # 奖励函数中时延惩罚项系数（奖励 = 成功奖励 - λ×归一化时延）

# 动作空间参数
K_PATHS   = 3    # 候选路径数；3条能覆盖主路径+2条备选，再多收益递减且状态空间爆炸
PHI_FIXED = 100  # 时隙偏移离散化数量；100个等分超周期，粒度=LCM/100=2ms（150flows典型）
ACTION_DIM = K_PATHS * PHI_FIXED   # 动作空间总维度 = 3×100 = 300（路径选择×偏移选择）

# 状态空间维度（S = S_res ⊕ S_topo ⊕ S_dep，总维度=245）
RES_DIM   = 200   # GCL资源位图维度：200个时隙，覆盖超周期内的资源占用情况
TOPO_DIM  = 25    # 拓扑特征维度：25节点网络中每个节点的归一化活跃链路数（故障感知）
DEP_DIM   = 20    # 依赖特征维度：前3位为顺序/逆序/协作依赖比例，其余备用扩展位
EMBED_DIM = 64    # GAT-PPO图注意力网络的节点嵌入维度（仅GAT-PPO基线使用）

# 奖励常数
R_SUCCESS = 1.0    # 调度成功基础奖励
R_FAIL    = -1.0   # 调度失败惩罚

DELTA_COLLAB_US = 100   # 在线协作流同步时窗（μs）；对应离线的0.1ms
CH4_DYNAMIC_TT_RATIO = 0.8       # burst场景中TT突发流比例
CH4_DYNAMIC_BE_RATIO = 0.2       # burst场景中BE突发流比例
CH4_FAILURE_LINK_RATIO = 0.7     # failure场景中链路故障比例
CH4_FAILURE_NODE_RATIO = 0.3     # failure场景中节点故障比例

# ── 实验规模配置 ─────────────────────────────────────────────────
# data_generator.py的setup_all_datasets()和实验脚本会自动适配
# Formal setting:
# CH3_FLOW_SIZES = [50, 100, 150, 200, 250, 300]
# CH3_N_REPEAT = 5
# Quick verification setting:
CH3_FLOW_SIZES = [50, 100]
CH3_N_REPEAT = 1

# Ch3算法分组（用于实验脚本和可视化）
# 直接基线：无RACFP预处理，对全量流一次性优化
CH3_DIRECT_METHODS = ['IPSO', 'PSO', 'GSKA', 'IGWO', 'LB-KPR+GA']
# RACFP融合：RACFP链流划分后逐组顺序优化（运行时间含RACFP）
CH3_RACFP_METHODS  = ['RACFP+IPSO', 'RACFP+PSO', 'RACFP+GSKA', 'RACFP+IGWO']
CH3_PROPOSED       = 'RACFP+IPSO'   # Proposed offline method used in plots

CH4_N_TRAIN_EPOCHS  = 2000   # RL训练轮次；2000轮在64步/轮下约12.8万次环境交互
CH4_STEPS_PER_EPOCH = 64     # 每轮训练步数（环境交互次数）
CH4_N_STATIC_FLOWS  = 100    # 背景静态流数量（初始化SlotMatrix的基础负载）
CH4_N_TEST_EVENTS   = 200    # 每次测试的动态事件数（突发流+故障）
CH4_N_RUNS          = 5      # 独立运行次数（用于统计均值和标准差）

# 第四章继承第三章调度结果的JSON路径。
# 留空时，ch4_online_exp.py会使用随机/缓存静态流；填写后会读取第三章导出的
# ch4_initial_state_*.json。若同时设置环境变量CH4_INITIAL_STATE，则环境变量优先。
CH4_INITIAL_STATE_PATH = ""

# ── 消融实验配置（Chapter 3：IPSO参数消融）──────────────────────
# 用法示例：
#   from config import ABLATION_CONFIGS, IPSO_PARAMS
#   IPSO_PARAMS.update(ABLATION_CONFIGS['no_adaptive_w'])
#   然后正常运行ch3_offline_exp.py
ABLATION_CONFIGS = {
    'baseline': {                              # 基准：完整IPSO
        'epoch': 30, 'pop_size': 100,
        'c1': 1.2, 'c2': 2.0, 'w_min': 0.2, 'w_max': 0.7, 'eta': 0.1,
    },
    'no_adaptive_w': {                         # 消融1：去掉自适应w，验证自适应惯性权重的贡献
        'epoch': 30, 'pop_size': 100,
        'c1': 1.2, 'c2': 2.0, 'w_min': 0.5, 'w_max': 0.5, 'eta': 0.1,  # w固定=0.5
    },
    'no_perturbation': {                       # 消融2：去掉扰动机制，验证eta的防早熟作用
        'epoch': 30, 'pop_size': 100,
        'c1': 1.2, 'c2': 2.0, 'w_min': 0.2, 'w_max': 0.7, 'eta': 0.0,  # eta=0无扰动
    },
    'standard_pso': {                          # 消融3：退化为标准PSO参数，验证整体改进
        'epoch': 30, 'pop_size': 100,
        'c1': 2.0, 'c2': 2.0, 'w_min': 0.6, 'w_max': 0.6, 'eta': 0.0,
    },
    'small_pop': {                             # 消融4：小种群（30个），验证种群大小影响
        'epoch': 30, 'pop_size': 30,
        'c1': 1.2, 'c2': 2.0, 'w_min': 0.2, 'w_max': 0.7, 'eta': 0.1,
    },
    'large_pop': {                             # 消融5：大种群多代（200个×50轮），验证计算预算影响
        'epoch': 50, 'pop_size': 200,
        'c1': 1.2, 'c2': 2.0, 'w_min': 0.2, 'w_max': 0.7, 'eta': 0.1,
    },
}

# ── 消融实验配置（Chapter 4：DA-MPPO组件消融）────────────────────
ABLATION_CONFIGS_CH4 = {
    'baseline': {                              # 基准：完整DA-MPPO（所有组件开启）
        'use_da_mask': True, 'use_dep_state': True,
        'k_paths': 3, 'lr': 3e-4, 'gamma': 0.99,
    },
    'no_da_mask': {                            # 消融1：关闭DA-Mask，验证约束掩码的作用
        'use_da_mask': False, 'use_dep_state': True,   # 无掩码时Agent可能选择不可行动作
        'k_paths': 3, 'lr': 3e-4, 'gamma': 0.99,
    },
    'no_dep_state': {                          # 消融2：关闭依赖状态特征，验证S_dep的贡献
        'use_da_mask': True, 'use_dep_state': False,   # 状态只含S_res+S_topo
        'k_paths': 3, 'lr': 3e-4, 'gamma': 0.99,
    },
    'single_path': {                           # 消融3：K=1单路径，验证多路径候选的必要性
        'use_da_mask': True, 'use_dep_state': True,
        'k_paths': 1, 'lr': 3e-4, 'gamma': 0.99,      # 无路径选择自由度
    },
}
