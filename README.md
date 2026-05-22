# 车载 TSN 调度优化实验代码说明

本文档用于说明本项目代码与论文方法之间的对应关系，便于按照论文第 3 章、第 4 章以及补充 OMNeT++ 仿真验证部分讲解整体实现逻辑。

## 目录

- [1. 项目整体思路](#1-项目整体思路)
- [2. 代码目录结构](#2-代码目录结构)
- [3. 第 3 章：离线 GCL 调度优化](#3-第-3-章离线-gcl-调度优化)
- [4. 第 4 章：在线动态调度](#4-第-4-章在线动态调度)
- [5. OMNeT++ 补充仿真验证](#5-omnet-补充仿真验证)
- [6. 实验运行方式](#6-实验运行方式)
- [7. 讲解代码顺序](#7-讲解代码顺序)

## 1. 项目整体思路

本项目围绕车载时间敏感网络（Time-Sensitive Networking, TSN）中的业务流调度问题展开，主要对应论文中的两个部分：

1. 第 3 章提出 **RACFP+IPSO 离线调度方法**。该部分先根据业务流之间的依赖关系进行链流划分，再通过改进粒子群算法搜索门控控制列表（Gate Control List, GCL）的时间偏移量。
2. 第 4 章提出 **DA-MPPO 在线动态调度方法**。该部分面向突发业务流和链路故障场景，通过依赖感知、多路径动作选择和动作掩码机制，实现动态调度决策。

此外，为回应通信网络仿真工具方面的要求，项目中补充了 **OMNeT++ 离散事件仿真验证**。该部分将第 3 章算法输出的流配置、路由路径和 GCL 表导入 OMNeT++，在事件级网络模型中验证调度表的可执行性。

## 2. 代码目录结构

主要代码位于当前目录下，各模块作用如下：

| 路径 | 作用 |
| --- | --- |
| [config.py](config.py) | 全局实验参数、算法参数、流规模、目标函数权重等配置 |
| [network/](network/) | 车载 TSN 拓扑、业务流模型、TSN 协议基础模型 |
| [data/](data/) | 数据集生成与拓扑/流表导出 |
| [scheduling/offline/](scheduling/offline/) | 第 3 章离线调度算法，包括 DEP、RACFP、GCL 优化器和基线算法 |
| [scheduling/online/](scheduling/online/) | 第 4 章在线调度算法，包括状态构造、DA-Mask 和 DA-MPPO 等方法 |
| [experiments/](experiments/) | 第 3 章和第 4 章实验入口 |
| [utils/](utils/) | 指标统计、结果汇总和可视化绘图 |
| [scripts/](scripts/) | OMNeT++ 输入导出和 OMNeT++ 工程脚手架生成 |
| [tests/](tests/) | 关键流程与论文约束的自动化检查 |

其中，论文实验主要从 [experiments/ch3_offline_exp.py](experiments/ch3_offline_exp.py) 和 [experiments/ch4_online_exp.py](experiments/ch4_online_exp.py) 两个入口运行。

## 3. 第 3 章：离线 GCL 调度优化

第 3 章的目标是在给定静态业务流集合的情况下，生成满足 TSN 时间约束的 GCL 调度表。代码实现主要分为以下几个步骤。

### 3.1 车载拓扑与业务流建模

车载网络拓扑在 [network/topology.py](network/topology.py) 中构建。该拓扑包含 VCC、ZCU、交换机和端系统节点，整体对应论文中的车载分层通信结构。

业务流模型在 [network/flow_model.py](network/flow_model.py) 中定义。每条流包含源节点、目的节点、周期、报文大小、截止时间、优先级和业务类型等字段。实验中使用的随机业务流由 [data/data_generator.py](data/data_generator.py) 生成，并缓存到 `data/generated/` 目录。

### 3.2 依赖矩阵 DEP

业务流依赖关系由 [scheduling/offline/dep_matrix.py](scheduling/offline/dep_matrix.py) 生成。依赖矩阵用于描述流之间的三类关系：

- `1`：顺序依赖，表示前序流应先于后续流完成；
- `-1`：反向顺序依赖；
- `2`：协作依赖，表示两条流需要在较接近的时间内完成；
- `0`：无显式依赖。

这一步对应论文中对业务流关联关系的建模，为后续 RACFP 链流划分提供输入。

### 3.3 RACFP 链流划分

RACFP 算法位于 [scheduling/offline/racfp.py](scheduling/offline/racfp.py)。其作用是根据 DEP 矩阵识别具有依赖关系的业务链，并结合业务优先级、报文大小和截止时间计算调度优先级。

RACFP 输出的 `scheduling_order` 表示实际调度顺序。第 3 章提出方法并不是一次性把所有流交给优化器，而是按 RACFP 结果进行链式顺序调度。这样可以降低优化空间规模，并使具有依赖关系的流优先得到处理。

### 3.4 GCL 优化目标

GCL 优化器位于 [scheduling/offline/gcl_optimizer.py](scheduling/offline/gcl_optimizer.py)。该模块负责计算端到端时延、生成 GCL 表，并构造优化器使用的目标函数。

论文第 3 章的目标函数在代码中对应为：

```text
F = w1 * 5 * P_norm + w2 * (1 - SR)^0.5 + w3 * D_ratio
```

其中：

- `P_norm` 表示约束违反惩罚，包括链路冲突、顺序依赖和协作依赖；
- `SR` 表示调度成功率；
- `D_ratio` 表示端到端时延比率，即成功调度流的 `total_delay / deadline` 平均值。

因此，端到端时延比率不仅是实验分析中的指标，也直接参与第 3 章优化目标。这样可以避免算法只追求调度成功数量，而忽略业务流相对于截止期的时延裕量。

### 3.5 RACFP+IPSO 与对比方法

离线算法注册在 [scheduling/offline/algorithms/](scheduling/offline/algorithms/) 中。第 3 章对比方法包括：

- `RACFP+IPSO`：论文提出方法；
- `RACFP+PSO`、`RACFP+GSKA`、`RACFP+IGWO`：验证 RACFP 与不同优化器结合的效果；
- `IPSO`、`PSO`、`GSKA`、`IGWO`：不使用 RACFP 的直接优化基线；
- `LB-KPR+GA`：用于对比的论文复现基线。

具体实验流程在 [experiments/ch3_offline_exp.py](experiments/ch3_offline_exp.py) 中实现。对于 `RACFP+` 方法，实验先执行 RACFP，再对每个链流分组依次调用优化器。每一组生成的 GCL 会继承前面链流已经占用的链路时间窗口，从而避免跨链冲突。

第 3 章主要关注的实验指标为：

- 调度成功率；
- 算法运行时间；
- 端到端时延比率与平均端到端时延。

## 4. 第 4 章：在线动态调度

第 4 章面向动态场景，重点解决突发业务流到达和链路故障后的在线重调度问题。对应代码位于 [scheduling/online/](scheduling/online/) 和 [experiments/ch4_online_exp.py](experiments/ch4_online_exp.py)。

### 4.1 状态表示

状态构造在 [scheduling/online/state_builder.py](scheduling/online/state_builder.py) 中实现。状态由三部分组成：

- `S_res`：链路 GCL 资源占用状态；
- `S_topo`：当前拓扑状态，用于反映链路故障等变化；
- `S_dep`：业务流依赖关系统计。

这种状态设计使智能体在决策时不仅考虑剩余资源，也考虑网络拓扑变化和业务依赖关系。

### 4.2 动作空间与 DA-Mask

在线调度动作由路径选择和时间偏移选择组成。代码中动作空间为：

```text
K_PATHS × PHI_FIXED
```

也就是从候选路径中选择一条路径，并选择该路径上的发送时间偏移。动作掩码由 [scheduling/online/da_mask.py](scheduling/online/da_mask.py) 生成，用于提前过滤违反约束的动作，减少无效探索。

### 4.3 DA-MPPO 算法

DA-MPPO 及其对比算法位于 [scheduling/online/algorithms/](scheduling/online/algorithms/) 中。在线算法统一通过注册表调用，便于在实验中对比：

- `DA-MPPO`：论文提出方法；
- `PPO`；
- `GAT-PPO`；
- `Q-TAS`；
- `IPSO`。

第 4 章主要关注的实验指标为：

- 动态调度成功率；
- 平均端到端时延；
- 链路故障恢复时间；
- 在线推理时间。

## 5. OMNeT++ 补充仿真验证

OMNeT++ 部分用于对第 3 章算法生成的调度结果进行事件级验证。该部分不是重新设计调度算法，而是把 Python 算法输出的结果导入 OMNeT++，检查路由路径和 GCL 门控表在网络事件模型中的执行情况。

### 5.1 Python 到 OMNeT++ 的数据导出

导出脚本为 [scripts/export_omnet_inputs.py](scripts/export_omnet_inputs.py)。该脚本读取第 3 章实验生成的初始状态文件，并导出：

- `flows.csv`：业务流参数；
- `routes.csv`：每条流的逐跳路由；
- `gcl.csv`：每条流在各链路上的 GCL 时间窗口；
- `topology_nodes.csv`、`topology_edges.csv`：节点和链路信息。

这些文件会被放入 OMNeT++ 工程的 `input/` 目录。

### 5.2 OMNeT++ 工程生成

OMNeT++ 工程脚手架由 [scripts/scaffold_omnet_replay.py](scripts/scaffold_omnet_replay.py) 生成。默认工程位置为：

```text
F:\00_ROOT\02_Work_Project\02_Project_TSN\omnet_vehicle_tsn\VehicleTSNReplay
```

生成后的关键文件包括：

- `src/TsnReplayNode.h`
- `src/TsnReplayNode.cc`
- `src/CsvReplayController.cc`
- `src/VehicleTsnReplay.ned`
- `simulations/omnetpp.ini`

### 5.3 轻量 TSN 事件仿真模型

当前 OMNeT++ 模型显式包含以下行为：

1. `CsvReplayController` 读取 `flows.csv`、`routes.csv` 和 `gcl.csv`；
2. 每条业务流按照源节点注入一个 `cPacket`；
3. 节点收到 packet 后，根据下一跳选择输出端口；
4. 每个输出端口维护 8 个优先级队列；
5. packet 根据优先级进入对应队列；
6. 端口调度器检查 GCL 窗口；
7. 只有 GCL 窗口打开时，packet 才能出队并通过链路发送；
8. OMNeT++ 按链路速率产生传输事件，并最终统计端到端到达时间。

这部分的主要作用是说明补充仿真已经从简单公式计算扩展到离散事件网络模型，能够体现节点、包、链路、端口队列和 GCL 门控行为。


## 6. 实验运行方式

### 6.1 生成数据集

```bash
cd Code/Routing_Scheduling
python data/data_generator.py
```

### 6.2 运行第 3 章离线实验

```bash
python experiments/ch3_offline_exp.py
```

结果会保存到：

```text
experiments/results/ch3/YYYY_MM_DD_HH_MM/
```

### 6.3 运行第 4 章在线实验

```bash
python experiments/ch4_online_exp.py
```

结果会保存到：

```text
experiments/results/ch4/YYYY_MM_DD_HH_MM/
```

### 6.4 导出 OMNeT++ 输入文件

```bash
python scripts/export_omnet_inputs.py
```

### 6.5 生成或更新 OMNeT++ 工程文件

```bash
python scripts/scaffold_omnet_replay.py
```

然后在 OMNeT++ IDE 中打开：

```text
F:\00_ROOT\02_Work_Project\02_Project_TSN\omnet_vehicle_tsn\VehicleTSNReplay
```

选择 `simulations/omnetpp.ini` 中的 `General` 配置运行即可。

## 7. 讲解代码顺序

按照论文方法展开：

1. 先从 [network/topology.py](network/topology.py) 和 [network/flow_model.py](network/flow_model.py) 说明车载 TSN 拓扑和业务流建模；
2. 再讲 [scheduling/offline/dep_matrix.py](scheduling/offline/dep_matrix.py)，说明 DEP 矩阵如何描述流间依赖；
3. 接着讲 [scheduling/offline/racfp.py](scheduling/offline/racfp.py)，说明 RACFP 如何把业务流划分为链流并确定调度顺序；
4. 然后讲 [scheduling/offline/gcl_optimizer.py](scheduling/offline/gcl_optimizer.py)，重点说明目标函数中的调度惩罚、成功率和端到端时延比率；
5. 再进入 [experiments/ch3_offline_exp.py](experiments/ch3_offline_exp.py)，说明 9 种算法如何统一运行和对比；
6. 第 4 章从 [scheduling/online/state_builder.py](scheduling/online/state_builder.py)、[scheduling/online/da_mask.py](scheduling/online/da_mask.py) 和 [scheduling/online/algorithms/](scheduling/online/algorithms/) 说明 DA-MPPO 的状态、动作和约束过滤；
7. 最后用 [scripts/export_omnet_inputs.py](scripts/export_omnet_inputs.py) 和 [scripts/scaffold_omnet_replay.py](scripts/scaffold_omnet_replay.py) 说明 OMNeT++ 补充仿真如何验证第 3 章输出的路由和 GCL。

按照这个顺序讲，逻辑上与论文结构一致：先说明网络和业务模型，再说明离线优化方法，然后说明在线动态调度，最后说明补充仿真验证。
