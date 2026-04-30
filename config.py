"""
全局配置参数
车载TSN路由与调度系统

单位约定：
  离线调度 (Chapter 3): 毫秒 (ms)
  在线调度 (Chapter 4): 微秒 (μs)
"""

# ── 网络物理参数 ─────────────────────────────────────────────────
# 链路带宽（bps）
BW_BACKBONE_BPS   = 1_000_000_000   # 骨干链路 1 Gbps（VCC-ZCU, ZCU-SW, SW-SW）
BW_ACCESS_BPS     = 1_000_000_000   # 接入链路 1 Gbps（SW-设备）

# 传播延迟（μs/m，铜缆光速约0.5c）
PROP_DELAY_US_PER_M = 0.005         # 5ns/m ≈ 0.005μs/m

# 典型车内链路长度（m）
CABLE_LENGTH_BACKBONE_M = 5.0       # 骨干链路约5m
CABLE_LENGTH_ACCESS_M   = 1.0       # 接入链路约1m

# 交换机转发处理延迟（μs）
SW_PROC_DELAY_US = 2.0              # 典型车规级TSN交换机 ~2μs

# 以太网帧开销（bytes）
ETH_HEADER_BYTES = 14               # 目的MAC(6) + 源MAC(6) + 类型(2)
VLAN_TAG_BYTES   = 4                # 802.1Q VLAN标签（含优先级位）
ETH_FCS_BYTES    = 4                # 帧校验序列
ETH_IFG_BYTES    = 12               # 帧间隙 96bit@1Gbps = 12B
ETH_OVERHEAD_BYTES = ETH_HEADER_BYTES + VLAN_TAG_BYTES + ETH_FCS_BYTES + ETH_IFG_BYTES  # = 34B

ETH_MIN_PAYLOAD  = 46               # 最小有效载荷（总最小64B）
ETH_MAX_PAYLOAD  = 1500             # 最大有效载荷

# ── TSN协议参数 ──────────────────────────────────────────────────
N_QUEUES         = 8                # IEEE 802.1Q 优先级队列数（0-7）
GCL_SLOT_US      = 1.0              # GCL时隙粒度（μs）
GUARD_BAND_US    = 1.0              # 保护带宽（防止跨越时隙边界的帧）

# 超周期计算：流周期的最小公倍数（ms）
# 典型周期集合：5, 10, 20, 100, 200 ms → LCM = 200 ms
TYPICAL_PERIODS_MS = [5, 10, 20, 100, 200]

# ── 离线调度参数（Chapter 3）────────────────────────────────────
OFFLINE_BANDWIDTH_BPS = BW_BACKBONE_BPS

# RACFP链流划分
RACFP_LAMBDA       = 0.5            # 协作流选择比例
RACFP_W1           = 0.4            # 优先级权重
RACFP_W2           = 0.4            # 帧大小权重
RACFP_W3           = 0.2            # 截止时间权重

# 协作约束同步时窗（ms）
DELTA_COLLAB_MS    = 0.1            # 协作流到达时间差上限

# 目标函数权重
OBJ_W_PENALTY      = 0.3
OBJ_W_FAILURE      = 0.5
OBJ_W_DELAY        = 0.2

# 元启发式算法默认参数
DEFAULT_EPOCH      = 30
DEFAULT_POP_SIZE   = 100

PSO_PARAMS = {'epoch': DEFAULT_EPOCH, 'pop_size': DEFAULT_POP_SIZE,
              'c1': 1.4, 'c2': 1.6, 'w': 0.6}

IPSO_PARAMS = {'epoch': DEFAULT_EPOCH, 'pop_size': DEFAULT_POP_SIZE,
               'c1': 1.2, 'c2': 2.0, 'w_min': 0.2, 'w_max': 0.7, 'eta': 0.1}

GSKA_PARAMS = {'epoch': DEFAULT_EPOCH, 'pop_size': DEFAULT_POP_SIZE,
               'pb': 0.4, 'kr': 0.6}

IGWO_PARAMS = {'epoch': DEFAULT_EPOCH, 'pop_size': DEFAULT_POP_SIZE,
               'a_min': 0.02, 'a_max': 2.2, 'tabu_size': 10}

# ── 在线调度参数（Chapter 4）────────────────────────────────────
# RL超参数
RL_GAMMA        = 0.99
RL_LAMBDA_GAE   = 0.95
RL_EPSILON      = 0.2               # PPO裁剪范围
RL_BETA1        = 0.5               # 价值损失权重
RL_BETA2        = 0.01              # 熵奖励权重
RL_LR           = 3e-4
RL_BATCH_SIZE   = 64
RL_LAMBDA_DELAY = 0.3               # 时延惩罚系数

K_PATHS         = 3                 # K最短路径候选数
PHI_FIXED       = 100               # 时隙偏移候选数（统一维度）
ACTION_DIM      = K_PATHS * PHI_FIXED  # = 300

# 状态维度
RES_DIM         = 200               # GCL资源位图维度
TOPO_DIM        = 25                # 拓扑节点数（与实际拓扑一致）
DEP_DIM         = 20                # 依赖特征维度

EMBED_DIM       = 64                # 状态嵌入维度

# 奖励值
R_SUCCESS       = 1.0
R_FAIL          = -1.0

# 在线协作约束时窗（μs）
DELTA_COLLAB_US = 100               # 协作流到达时间差上限

# ── 实验配置 ─────────────────────────────────────────────────────
# Chapter 3
CH3_FLOW_SIZES      = [50, 100, 150, 200, 250]   # 实验流规模
CH3_N_REPEAT        = 5                           # 独立重复次数

# Chapter 4
CH4_N_TRAIN_EPOCHS  = 2000
CH4_STEPS_PER_EPOCH = 64
CH4_N_STATIC_FLOWS  = 100
CH4_N_TEST_EVENTS   = 200
CH4_N_RUNS          = 5
