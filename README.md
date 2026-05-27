# 车载 TSN 路由与调度实验代码说明

本文档说明本项目的代码结构、实验流程和关键模块作用，便于按照“网络模型 - 离线路由与调度 - 在线路由与调度 - OMNeT++ 验证”的顺序讲解整体实现。

## 目录

- [1. 项目目标](#1-项目目标)
- [2. 目录结构](#2-目录结构)
- [3. 第三章离线调度流程](#3-第三章离线调度流程)
- [4. LB-KPR+GA 补充对比实验](#4-lb-kprga-补充对比实验)
- [5. 第四章在线动态调度流程](#5-第四章在线动态调度流程)
- [6. OMNeT++ 网络事件验证](#6-omnet-网络事件验证)
- [7. 常用运行命令](#7-常用运行命令)
- [8. 讲解代码顺序](#8-讲解代码顺序)

## 1. 项目目标

本项目围绕车载时间敏感网络（Time-Sensitive Networking, TSN）的业务流路由与调度问题展开，主要包含三部分：

1. **离线 GCL 调度优化**：根据业务流依赖关系进行链流划分，并在每个调度单元上搜索发送时隙偏移量，生成 GCL 调度表。
2. **在线动态调度**：面向突发业务流和链路故障场景，利用状态表示、动作掩码和多路径选择机制进行增量调度。
3. **OMNeT++ 事件验证**：将离线算法输出的流、路径和 GCL 导入 OMNeT++，通过事件级网络仿真验证调度表的可执行性。

代码中所有实验入口都位于 `experiments/` 目录，算法实现主要位于 `scheduling/`，网络与业务模型位于 `network/`。

## 2. 目录结构

| 路径 | 作用 |
| --- | --- |
| [config.py](config.py) | 全局参数配置，包括链路带宽、目标函数权重、算法参数和实验规模 |
| [network/topology.py](network/topology.py) | 构建 25 节点车载 TSN 拓扑 |
| [network/flow_model.py](network/flow_model.py) | 定义业务流数据结构和随机流生成逻辑 |
| [network/tsn_protocol.py](network/tsn_protocol.py) | TSN 帧、队列、GCL 和链路传输时间等基础模型 |
| [data/data_generator.py](data/data_generator.py) | 生成并缓存不同规模的业务流数据集 |
| [scheduling/offline/dep_matrix.py](scheduling/offline/dep_matrix.py) | 生成业务流依赖矩阵 DEP |
| [scheduling/offline/racfp.py](scheduling/offline/racfp.py) | RACFP 链流划分与调度单元排序 |
| [scheduling/offline/gcl_optimizer.py](scheduling/offline/gcl_optimizer.py) | GCL 生成、约束校验、目标函数和指标计算 |
| [scheduling/offline/algorithms/](scheduling/offline/algorithms/) | 第三章离线调度优化算法与对比算法 |
| [scheduling/online/](scheduling/online/) | 第四章在线调度状态、动作掩码和在线算法 |
| [experiments/ch3_offline_exp.py](experiments/ch3_offline_exp.py) | 第三章主实验入口 |
| [experiments/ch3_lbkprga_ablation.py](experiments/ch3_lbkprga_ablation.py) | LB-KPR+GA 补充对比实验入口 |
| [experiments/ch4_online_exp.py](experiments/ch4_online_exp.py) | 第四章在线动态调度实验入口 |
| [scripts/export_omnet_inputs.py](scripts/export_omnet_inputs.py) | 导出 OMNeT++ 输入 CSV |
| [scripts/scaffold_omnet_replay.py](scripts/scaffold_omnet_replay.py) | 生成或更新 OMNeT++ replay 工程 |
| [tests/](tests/) | 关键流程的自动化检查 |

## 3. 第三章离线调度流程

第三章代码的核心目标是：给定静态业务流集合，生成满足链路资源、截止时间、依赖关系和协作同步约束的 GCL 调度表。

### 3.1 数据加载

实验入口 [experiments/ch3_offline_exp.py](experiments/ch3_offline_exp.py) 通过 `_load_flows(n, seed)` 读取数据：

- 若 `data/generated/{n}flows/1_flowset.csv` 已存在，则直接读取缓存数据；
- 若缓存不存在，则调用 [data/data_generator.py](data/data_generator.py) 生成对应规模的业务流；
- 依赖矩阵由 [scheduling/offline/dep_matrix.py](scheduling/offline/dep_matrix.py) 根据当前流表和 seed 生成。

因此，业务流数据集是固定缓存的，重复实验主要改变依赖矩阵和优化器随机搜索过程。

### 3.2 DEP 依赖矩阵

DEP 矩阵用于描述业务流之间的关系：

| 值 | 含义 |
| --- | --- |
| `0` | 无显式依赖 |
| `1` | 顺序依赖，前序流应先完成 |
| `-1` | 反向顺序依赖 |
| `2` | 协作依赖，两条流需要在接近时间内完成 |

DEP 矩阵是 RACFP 链流划分、目标函数惩罚项和最终 GCL 约束校验的共同输入。

### 3.3 RACFP 链流划分

[scheduling/offline/racfp.py](scheduling/offline/racfp.py) 完成两件事：

1. 根据 DEP 矩阵用 DFS 找到存在依赖关系的链流组；
2. 将链流组和孤立流统一视为调度单元，按优先级、报文大小和截止时间紧迫度进行排序。

输出字段中最重要的是 `scheduling_order`。后续 RACFP+ 方法会按该顺序逐组调度，每一组调度时继承前序组已经占用的链路时隙。

### 3.4 GCL 生成与约束校验

[scheduling/offline/gcl_optimizer.py](scheduling/offline/gcl_optimizer.py) 是第三章指标计算的核心模块，包含：

- `calc_transmission_delay_ms()`：计算单跳传输时延；
- `calculate_delay()`：计算每条流的端到端时延；
- `generate_gcl()`：根据发送偏移量生成每条链路上的 GCL 时间窗口；
- `validate_gcl_constraints()`：在调度结束后校验最终 GCL；
- `make_objective_function()`：构建优化器使用的目标函数。

目标函数与论文第 3.2.4 小节一致：

```text
F = W_D·D_ratio + W_F·Failure_rate + W_P·Penalty
```

其中，`D_ratio` 为成功调度流的平均端到端时延比率，`Failure_rate = sqrt(1 - SR)`，`Penalty` 为周期性/链路资源冲突、顺序依赖和协作同步三类约束违反惩罚分别归一化后的综合结果。

当前成功率采用严格校验口径。某条流只有同时满足以下条件，才计入成功调度：

1. 超周期内所有周期实例均完整进入 GCL；
2. 端到端时延不超过 deadline；
3. 同一链路上的 GCL 窗口不发生重叠；
4. 顺序依赖约束满足；
5. 协作同步约束满足。

因此，实验结果中同时输出：

| 指标 | 含义 |
| --- | --- |
| `n_raw_scheduled` | 原始 GCL 中出现过的流数量 |
| `n_scheduled` | 通过最终约束校验的流数量 |
| `n_invalid_incomplete` | 周期实例不完整的流数量 |
| `n_invalid_deadline` | deadline 违反数量 |
| `n_invalid_resource` | 链路资源冲突数量 |
| `n_invalid_dependency` | 顺序依赖违反数量 |
| `n_invalid_collaboration` | 协作同步违反数量 |

### 3.5 算法注册与实验对比

离线算法统一注册在 [scheduling/offline/algorithms/__init__.py](scheduling/offline/algorithms/__init__.py)。当前包括：

| 方法 | 说明 |
| --- | --- |
| `IPSO` | 改进粒子群优化器 |
| `PSO` | 标准粒子群基线 |
| `GSKA` | 知识共享型群智能优化器 |
| `IGWO` | 改进灰狼优化器 |
| `LB-KPR+GA` | 负载均衡 K 最短路径路由 + GA 调度 |

主实验中，`RACFP+IPSO`、`RACFP+PSO`、`RACFP+GSKA` 和 `RACFP+IGWO` 是先执行 RACFP，再对调度单元逐组优化；无 RACFP 的直接基线则对全量业务流一次性优化。

## 4. LB-KPR+GA 补充对比实验

[experiments/ch3_lbkprga_ablation.py](experiments/ch3_lbkprga_ablation.py) 是独立补充实验。它比较两种方法：

1. `LB-KPR+GA`：先执行 LB-KPR 负载均衡路由，再用 GA 全局优化时隙偏移；
2. `RACFP+LB-KPR+GA`：先执行 LB-KPR 路由，再执行 RACFP 分组顺序调度。

LB-KPR 路由逻辑在 [scheduling/offline/algorithms/lbkprga.py](scheduling/offline/algorithms/lbkprga.py)：

- 对每条流取 `K=3` 条候选最短路径；
- 计算 `cost = path_length + current_link_load`；
- 选择 cost 最小的路径；
- 选定后更新链路负载，影响后续流的路径选择。

该补充脚本支持通过环境变量临时指定流规模和重复次数，不需要修改 [config.py](config.py)：

```powershell
$env:LBKPRGA_FLOW_SIZES='50,100,150,200,250,300'
$env:LBKPRGA_N_REPEAT='5'
python -B experiments\ch3_lbkprga_ablation.py
```

结果保存到：

```text
experiments/results/ch3_lbkprga/YYYY_MM_DD_HH_MM/
```

重点查看：

- `lbkprga_racfp_ablation_detail.csv`
- `lbkprga_racfp_ablation_summary.csv`

## 5. 第四章在线动态调度流程

第四章入口为 [experiments/ch4_online_exp.py](experiments/ch4_online_exp.py)，用于突发业务流和链路故障场景下的在线调度。

核心模块如下：

| 模块 | 作用 |
| --- | --- |
| [scheduling/online/slot_matrix.py](scheduling/online/slot_matrix.py) | 维护链路时隙占用情况 |
| [scheduling/online/state_builder.py](scheduling/online/state_builder.py) | 构造智能体状态向量 |
| [scheduling/online/da_mask.py](scheduling/online/da_mask.py) | 根据资源、deadline 和依赖约束生成动作掩码 |
| [scheduling/online/time_offset.py](scheduling/online/time_offset.py) | 将离散动作映射为实际时间偏移 |
| [scheduling/online/algorithms/](scheduling/online/algorithms/) | DA-MPPO 及在线对比算法 |

状态向量由三部分组成：

| 状态 | 含义 |
| --- | --- |
| `S_res` | GCL 资源占用状态 |
| `S_topo` | 拓扑活跃度和故障状态 |
| `S_dep` | 依赖关系统计特征 |

动作空间由路径选择和时间偏移选择组成，即 `K_PATHS * PHI_FIXED`。

## 6. OMNeT++ 网络事件验证

OMNeT++ 部分用于验证第三章输出的路径和 GCL 是否可以在事件级网络模型中执行。

流程如下：

1. 第三章实验生成 `ch4_initial_state_*.json` 或调度结果；
2. [scripts/export_omnet_inputs.py](scripts/export_omnet_inputs.py) 导出 `flows.csv`、`routes.csv`、`gcl.csv`、`topology_nodes.csv` 和 `topology_edges.csv`；
3. [scripts/scaffold_omnet_replay.py](scripts/scaffold_omnet_replay.py) 生成或更新 OMNeT++ 工程；
4. OMNeT++ 中的 `CsvReplayController` 注入数据包；
5. `TsnReplayNode` 按路由逐跳转发，并根据端口队列和 GCL 门控出队；
6. 结果由 OMNeT++ 的统计文件输出。

该验证模型包含节点、链路、数据包、端口队列、优先级分类、GCL 门控出队和链路传输时延统计。

## 7. 常用运行命令

以下命令均在项目目录执行：

```powershell
cd F:\00_ROOT\02_Work_Project\02_Project_TSN\experiment\Code\Routing_Scheduling
```

### 7.1 生成数据集

```powershell
python -B data\data_generator.py
```

### 7.2 运行第三章主实验

```powershell
python -B experiments\ch3_offline_exp.py
```

当前 [config.py](config.py) 中保留的是快速验证配置：

```python
CH3_FLOW_SIZES = [50, 100]
CH3_N_REPEAT = 1
```

正式统计时可改为：

```python
CH3_FLOW_SIZES = [50, 100, 150, 200, 250, 300]
CH3_N_REPEAT = 5
```

### 7.3 运行 LB-KPR+GA 补充实验

```powershell
$env:LBKPRGA_FLOW_SIZES='50,100,150,200,250,300'
$env:LBKPRGA_N_REPEAT='5'
python -B experiments\ch3_lbkprga_ablation.py
```

### 7.4 运行第四章在线实验

```powershell
python -B experiments\ch4_online_exp.py
```

### 7.5 导出 OMNeT++ 输入并更新工程

```powershell
python -B scripts\export_omnet_inputs.py
python -B scripts\scaffold_omnet_replay.py
```

OMNeT++ 工程默认位于：

```text
F:\00_ROOT\02_Work_Project\02_Project_TSN\omnet_vehicle_tsn\VehicleTSNReplay
```

## 8. 讲解代码顺序

1. [config.py](config.py)：说明实验规模、带宽、目标函数权重和算法参数；
2. [network/topology.py](network/topology.py)：说明车载 TSN 拓扑节点和链路；
3. [network/flow_model.py](network/flow_model.py) 与 [data/data_generator.py](data/data_generator.py)：说明业务流字段和数据集生成；
4. [scheduling/offline/dep_matrix.py](scheduling/offline/dep_matrix.py)：说明依赖矩阵如何表示顺序和协作关系；
5. [scheduling/offline/racfp.py](scheduling/offline/racfp.py)：说明链流划分和调度单元排序；
6. [scheduling/offline/gcl_optimizer.py](scheduling/offline/gcl_optimizer.py)：说明 GCL 生成、最终约束校验和目标函数；
7. [scheduling/offline/algorithms/](scheduling/offline/algorithms/)：说明各优化器如何统一接入；
8. [experiments/ch3_offline_exp.py](experiments/ch3_offline_exp.py)：说明第三章主实验如何组织所有算法；
9. [experiments/ch3_lbkprga_ablation.py](experiments/ch3_lbkprga_ablation.py)：说明新增对比算法实验；
10. [scheduling/online/](scheduling/online/) 与 [experiments/ch4_online_exp.py](experiments/ch4_online_exp.py)：说明第四章在线调度；
11. [scripts/](scripts/)：说明 OMNeT++ 输入导出和工程生成。


这些路径已经在 [.gitignore](.gitignore) 中配置为忽略项，正式提交或展示代码时可以只保留核心源码和说明文档。
