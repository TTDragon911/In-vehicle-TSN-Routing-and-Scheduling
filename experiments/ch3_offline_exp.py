"""
第三章实验：RACFP链流顺序调度 vs 直接调度对比

算法分组：
  RACFP+* (顺序调度): RACFP先划分链流优先级 → 各优化器逐链调度；运行时间含RACFP
    RACFP+IPSO ← 论文提出算法
    RACFP+PSO / RACFP+GSKA / RACFP+IGWO ← 融合对比（验证IPSO在RACFP框架下的优势）

  直接基线 (无RACFP): 全量流一次性优化，满足约束即可
    IPSO / PSO / GSKA / IGWO ← 验证RACFP的贡献
    LB-KPR+GA ← 补充对比算法（不同路由策略+GA调度）

指标：调度成功率、平均E2E时延比率、目标函数值、运行时间

运行方式：
  cd Code/Routing_Scheduling
  python experiments/ch3_offline_exp.py

结果保存在 experiments/results/ch3/<YYYY_MM_DD_HH_MM>/
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import time
import json
import ast
from datetime import datetime
from pathlib import Path

from network.topology import build_invehicle_topology
from scheduling.offline.dep_matrix import generate_dep_matrix
from scheduling.offline.racfp import RACFP
from scheduling.offline.gcl_optimizer import (
    make_objective_function, generate_gcl,
    calculate_success_rate, calculate_average_delay, calculate_delay, compute_lcm,
    calc_transmission_delay_ms, validate_gcl_constraints,
)
from scheduling.offline.algorithms import ALGORITHM_REGISTRY
from data.data_generator import generate_flowset_csv
from utils.visualization import (plot_success_rate, plot_average_delay,
                                  plot_runtime, plot_convergence,
                                  plot_jitter, plot_bw_util, plot_deadline_viol)
from config import (CH3_FLOW_SIZES, CH3_N_REPEAT, CH3_DIRECT_METHODS,
                    CH3_RACFP_METHODS, CH3_PROPOSED,
                    OFFLINE_BANDWIDTH_BPS, DEFAULT_EPOCH, DEFAULT_POP_SIZE,
                    RACFP_CRITICAL_SINGLETON_GROUP_SIZE,
                    RACFP_SINGLETON_DELAY_RATIO_THRESHOLD,
                    RACFP_CRITICAL_SINGLETON_PRIORITY,
                    RACFP_CRITICAL_SINGLETON_DEADLINE_MS,
                    RACFP_CRITICAL_SINGLETON_MIN_HOPS,
                    RACFP_CRITICAL_SINGLETON_SIZE_BYTES,
                    RACFP_RESTARTS_BY_FLOW_SIZE, RACFP_DEFAULT_RESTARTS)

_TIMESTAMP   = datetime.now().strftime('%Y_%m_%d_%H_%M')
_BASE_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ch3')
RESULTS_DIR  = os.path.join(_BASE_DIR, _TIMESTAMP)
os.makedirs(RESULTS_DIR, exist_ok=True)
INCREMENTAL_CSV = os.path.join(RESULTS_DIR, 'incremental_runs.csv')
PROGRESS_LOG = os.path.join(RESULTS_DIR, 'progress.log')

# RACFP+* 方法与其底层优化器的映射
_RACFP_OPTIMIZER_MAP = {
    'RACFP+IPSO': 'IPSO',
    'RACFP+PSO':  'PSO',
    'RACFP+GSKA': 'GSKA',
    'RACFP+IGWO': 'IGWO',
}

# 实验中出现的全部方法名（保持固定顺序便于图表对比）
ALL_METHODS = CH3_RACFP_METHODS + CH3_DIRECT_METHODS


def _log_progress(message: str) -> None:
    """把长时间实验的关键进度同步写入文件，避免控制台缓冲时看不到进展。"""
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with open(PROGRESS_LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def _append_incremental_result(n: int, seed: int, method: str, metrics: dict) -> None:
    """
    每个方法完成后立即落盘一行结果。
    完整汇总仍由 save_and_plot() 负责；这里主要用于长跑实验的断点观察和后续整理。
    """
    row = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'n_flows': n,
        'seed': seed,
        'method': method,
    }
    for key, value in metrics.items():
        if key == 'history':
            continue
        row[key] = value
    pd.DataFrame([row]).to_csv(
        INCREMENTAL_CSV,
        mode='a',
        header=not os.path.exists(INCREMENTAL_CSV),
        index=False,
    )


# ── 数据加载 ─────────────────────────────────────────────────────

def _stable_seed(*parts) -> int:
    """根据实验维度生成稳定随机种子，保证不同算法和规模可复现。"""

    text = "|".join(str(part) for part in parts)
    value = 2166136261
    for ch in text:
        value ^= ord(ch)
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def _racfp_restarts_for_scale(n_flows: int) -> int:
    """按流规模读取 RACFP+ 优化器重启次数配置。"""

    return int(RACFP_RESTARTS_BY_FLOW_SIZE.get(
        int(n_flows), RACFP_DEFAULT_RESTARTS))


def _load_flows(n: int, seed: int) -> tuple:
    """加载或生成指定规模的第三章静态流数据及其 DEP 矩阵。"""

    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             'data', 'generated', f'{n}flows')
    csv_path = os.path.join(data_dir, '1_flowset.csv')
    if not os.path.exists(csv_path):
        print(f"  生成{n}flows数据集...")
        generate_flowset_csv(n, data_dir, seed=seed)

    flows_df = pd.read_csv(csv_path)
    if 'flow_id' not in flows_df.columns:
        flows_df.insert(0, 'flow_id', range(len(flows_df)))

    rel_mat = generate_dep_matrix(flows_df, seed=seed)
    return flows_df, rel_mat


# ── 辅助指标计算 ─────────────────────────────────────────────────

def _calc_bw_util(gcl: list, flows_df: pd.DataFrame, lcm_ms: float) -> float:
    """链路带宽利用率：各链路已占用时间窗口之和 / (超周期 × 链路数)"""
    if not gcl or lcm_ms <= 0:
        return 0.0
    # 使用GCL条目的时间窗口宽度（end_time_ms - start_time_ms）而非size_bytes
    total_trans_ms = sum(
        e['end_time_ms'] - e['start_time_ms']
        for e in gcl
        if e.get('end_time_ms') is not None and e.get('start_time_ms') is not None
    )
    link_set = {(e.get('start_segment'), e.get('end_segment'))
                for e in gcl if e.get('start_segment') is not None}
    return min(total_trans_ms / (lcm_ms * max(len(link_set), 1)), 1.0)


def _collect_metrics(gcl: list, sol: list, flows_df: pd.DataFrame,
                     flow_index: dict, fitness: float, runtime: float,
                     lcm_ms: float, rel_mat=None) -> dict:
    """从GCL和solution中计算所有评估指标，返回统一格式的结果字典。"""
    valid_gcl, validation = validate_gcl_constraints(
        gcl, sol, flows_df, flow_index, rel_mat, lcm_ms,
        bandwidth_bps=OFFLINE_BANDWIDTH_BPS)
    sr          = calculate_success_rate(valid_gcl, len(flows_df))
    avg_delay   = calculate_average_delay(sol, flows_df, flow_index, valid_gcl,
                                          OFFLINE_BANDWIDTH_BPS)
    scheduled_ids = {e['flow_id'] for e in valid_gcl}

    # 时延抖动：已调度流端到端时延的标准差
    delays_info = calculate_delay(sol, flows_df, flow_index, OFFLINE_BANDWIDTH_BPS)
    delay_vals  = [d['total_delay_ms'] for d in delays_info
                   if d['flow_id'] in scheduled_ids]
    jitter_ms   = float(np.std(delay_vals)) if len(delay_vals) > 1 else 0.0
    delay_ratios = [
        d['total_delay_ms'] / max(d['deadline_ms'], 1e-9)
        for d in delays_info if d['flow_id'] in scheduled_ids
    ]
    avg_delay_ratio = float(np.mean(delay_ratios)) if delay_ratios else 1.0

    # 截止时间违反率：已调度但超时延deadline的流数 / 总流数
    viol = sum(1 for d in delays_info
               if d['flow_id'] in scheduled_ids
               and d['total_delay_ms'] > d['deadline_ms'])
    deadline_viol = viol / max(len(flows_df), 1)

    return {
        'success_rate':  sr,
        'avg_delay_ms':  avg_delay,
        'avg_delay_ratio': avg_delay_ratio,
        'jitter_ms':     jitter_ms,
        'bw_util':       _calc_bw_util(valid_gcl, flows_df, lcm_ms),
        'deadline_viol': deadline_viol,
        'fitness':       fitness,
        'runtime_s':     runtime,
        'n_scheduled':   len(scheduled_ids),
        'n_raw_scheduled': validation['raw_scheduled'],
        'n_invalid_incomplete': validation['incomplete_flows'],
        'n_invalid_deadline': validation['deadline_invalid'],
        'n_invalid_resource': validation['resource_invalid'],
        'n_invalid_dependency': validation['dependency_invalid'],
        'n_invalid_collaboration': validation['collaboration_invalid'],
    }


def export_ch4_initial_state(
    flows_df: pd.DataFrame,
    gcl: list,
    rel_mat,
    output_dir,
    filename: str = "ch4_initial_state.json",
) -> Path:
    """
    导出第四章需要继承的初始状态。
    第三章调度成功的流形成 S0/L0；调度失败的流不丢弃，，供第四章在动态事件之外继续尝试增量接入。
    这里保存的是结构化 JSON，第四章可以直接读取。
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scheduled_flow_ids = sorted({int(e["flow_id"]) for e in gcl})
    scheduled_set = set(scheduled_flow_ids)
    degraded_ids = [
        int(row["flow_id"])
        for _, row in flows_df.iterrows()
        if int(row["flow_id"]) not in scheduled_set
    ]

    flows = []
    for _, row in flows_df.iterrows():
        path = row.get("path", "[]")
        if isinstance(path, str):
            try:
                path = ast.literal_eval(path)
            except Exception:
                path = []
        flow_id = int(row["flow_id"])
        flows.append(
            {
                "flow_id": flow_id,
                "type": "BE" if flow_id in degraded_ids else "TT",
                "src": int(row["src"]),
                "dst": int(row["dst"]),
                "size_bytes": int(row["size"]),
                "period_us": int(float(row["period"]) * 1000),
                "deadline_us": None if flow_id in degraded_ids else int(float(row["deadline"]) * 1000),
                "priority": int(row.get("priority", 1)),
                "service_type": str(row.get("service_type", "be")),
                "path": path,
                "degraded_from_ch3_failure": flow_id in degraded_ids,
            }
        )

    payload = {
        "scheduled_flow_ids": scheduled_flow_ids,
        "degraded_be_flow_ids": degraded_ids,
        "flows": flows,
        "dep_matrix": rel_mat.tolist() if hasattr(rel_mat, "tolist") else rel_mat,
        "gcl": gcl,
    }
    out_path = out_dir / filename
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


# ── RACFP顺序调度 ─────────────────────────────────────────────────

def _merge_new_link_schedule(global_link_schedule: dict, returned_schedule: dict) -> None:
    """
    将本链新增时隙合并到全局占用表。

    generate_gcl(..., initial_link_schedule=global_link_schedule) 返回的是
    “初始占用 + 本链新增占用”的完整表。如果直接 extend，会把前序链的占用
    在每个调度单元后重复复制，导致后续冲突检测越来越慢。
    """
    for key, intervals in returned_schedule.items():
        existing = global_link_schedule.setdefault(key, [])
        existing_set = set(existing)
        for interval in intervals:
            if interval not in existing_set:
                existing.append(interval)
                existing_set.add(interval)


def _candidate_singleton_offsets(row: pd.Series, global_link_schedule: dict,
                                 lcm_ms: float) -> list:
    """为单流直接插入生成确定性的候选发送偏移量。"""
    path = row['path']
    if isinstance(path, str):
        path = ast.literal_eval(path)
    size = int(row['size'])
    period_ms = float(row['period'])
    hop_delay_ms = calc_transmission_delay_ms(size, OFFLINE_BANDWIDTH_BPS)

    candidates = {0.0}
    for hop_idx, (u, v) in enumerate(zip(path[:-1], path[1:])):
        for _, occupied_end in global_link_schedule.get((u, v), []):
            # 若第 hop_idx 跳需要避开已有占用区间，则整条流的发送偏移量
            # 需要扣除该跳之前已经经历的逐跳传输时间。
            offset = (occupied_end - hop_idx * hop_delay_ms) % period_ms
            candidates.add(round(max(0.0, min(offset, period_ms)), 6))

    return sorted(c for c in candidates if 0.0 <= c < min(period_ms, lcm_ms))


def _flow_subset_in_order(flows_df: pd.DataFrame, flow_ids: list) -> pd.DataFrame:
    """按 RACFP 调度顺序提取流子集，保持局部优化变量顺序稳定。"""

    rows = []
    for fid in flow_ids:
        match = flows_df[flows_df['flow_id'] == fid]
        if not match.empty:
            rows.append(match.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def _insert_singleton_flow_earliest(chain_df: pd.DataFrame,
                                    chain_flow_index: dict,
                                    global_link_schedule: dict,
                                    lcm_ms: float) -> tuple:
    """
    对单流 RACFP 调度单元执行最早可行插入。

    RACFP 划分后可能产生大量无依赖的孤立流。若对每个孤立流都调用完整的
    IPSO/PSO/GSKA/IGWO 搜索预算，会显著增加运行时间，也不符合 RACFP 通过
    分解调度降低复杂度的设计目标。因此，对于普通单流单元，仅在已累积的
    全局 GCL 占用基础上寻找最早可行发送偏移量。
    """
    row = chain_df.iloc[0]
    fid = int(row['flow_id'])
    sol = [-1.0] * len(chain_df)

    for candidate in _candidate_singleton_offsets(row, global_link_schedule, lcm_ms):
        trial_sol = [candidate]
        trial_gcl, trial_schedule = generate_gcl(
            trial_sol, chain_df, chain_flow_index,
            OFFLINE_BANDWIDTH_BPS, lcm_ms,
            initial_link_schedule=global_link_schedule)
        if any(int(entry['flow_id']) == fid for entry in trial_gcl):
            sol[0] = candidate
            return sol, trial_gcl, trial_schedule

    return sol, [], {}


def _singleton_delay_ratio(row: pd.Series, sol: list) -> float:
    """估计单流贪心插入后的端到端时延与 deadline 比值。"""

    if not sol or sol[0] < 0:
        return float("inf")
    path = row['path']
    if isinstance(path, str):
        path = ast.literal_eval(path)
    hop_delay_ms = calc_transmission_delay_ms(int(row['size']), OFFLINE_BANDWIDTH_BPS)
    n_hops = max(len(path) - 1, 1)
    offset_residue = sol[0] % max(hop_delay_ms, 1e-9)
    total_delay_ms = hop_delay_ms * n_hops + offset_residue
    return total_delay_ms / max(float(row['deadline']), 1e-9)


def _is_static_critical_singleton(row: pd.Series) -> bool:
    """判断孤立流是否需要进入小批量优化而非直接贪心插入。"""

    path = row['path']
    if isinstance(path, str):
        path = ast.literal_eval(path)
    risk = 0
    if float(row.get('priority', 0)) >= RACFP_CRITICAL_SINGLETON_PRIORITY:
        risk += 1
    if float(row.get('deadline', float("inf"))) <= RACFP_CRITICAL_SINGLETON_DEADLINE_MS:
        risk += 1
    if max(len(path) - 1, 1) >= RACFP_CRITICAL_SINGLETON_MIN_HOPS:
        risk += 1
    if int(row.get('size', 0)) >= RACFP_CRITICAL_SINGLETON_SIZE_BYTES:
        risk += 1
    return risk >= 2


def _empty_singleton_stats() -> dict:
    """初始化 RACFP 孤立流处理策略的统计字段。"""

    return {
        'n_singleton_greedy': 0,
        'n_singleton_optimized': 0,
        'n_singleton_fallback': 0,
        'n_pseudo_singleton_groups': 0,
        'racfp_optimizer_calls': 0,
        'racfp_total_search_budget': 0,
    }


def _racfp_chain_optimizer_kwargs(chain_size: int) -> dict:
    """
    Scale the optimizer budget to the RACFP subproblem dimension.

    Direct baselines use the full 30x100 budget for one N-flow problem. RACFP
    decomposes that problem; using the same full budget for every small chain
    makes runtime dominated by repeated optimizer startup rather than reduced
    search dimension. These tiers keep meta-heuristic search for true chain
    groups while matching the intended RACFP complexity reduction.
    """
    if chain_size <= 3:
        epoch, pop_size = 12, 40
    elif chain_size <= 8:
        epoch, pop_size = 18, 60
    elif chain_size <= 16:
        epoch, pop_size = 24, 80
    else:
        epoch, pop_size = DEFAULT_EPOCH, DEFAULT_POP_SIZE

    return {
        'epoch': min(epoch, DEFAULT_EPOCH),
        'pop_size': min(pop_size, DEFAULT_POP_SIZE),
    }


def _run_racfp_sequential_legacy_unused(
    optimizer_name: str,
    racfp_result: dict,
    flows_df: pd.DataFrame,
    flow_index: dict,
    rel_mat: np.ndarray,
    lcm_ms: float,
    racfp_time_s: float,
    Problem,
    FloatVar,
    rng_seed: int = 42,
) -> tuple:
    """
    RACFP顺序调度核心函数。

    RACFP已将流按优先级排列为 scheduling_order（链流组 + 孤立流）。
    本函数按此顺序逐组运行 optimizer_name 对应的优化器，
    每组调度时感知前序链已占用的链路时隙，避免跨链冲突。

    Args:
        optimizer_name: 'IPSO'/'PSO'/'GSKA'/'IGWO'，从ALGORITHM_REGISTRY取
        racfp_result:   RACFP.run()的返回值，含scheduling_order
        flow_index:     全局 {flow_id: 在flows_df中的行索引}，用于重建全局solution
        racfp_time_s:   RACFP运行时间（已测量），计入总运行时间

    Returns:
        (global_gcl, fitness_history, total_runtime_s, global_sol)
        global_sol: 与 flow_index 对齐的全局solution向量（每流的调度偏移ms）
        total_runtime_s 包含 racfp_time_s
    """
    global_gcl:           list  = []
    global_link_schedule: dict  = {}   # 累积各链已占用的时隙
    fitness_history:      list  = []
    opt_time = 0.0

    # 全局solution向量（按原始flow_index顺序），用于事后计算delay/jitter等指标
    global_sol = [0.0] * len(flows_df)

    for chain in racfp_result['scheduling_order']:
        # 提取本链的流子集
        chain_df = flows_df[flows_df['flow_id'].isin(chain)].reset_index(drop=True)
        if chain_df.empty:
            continue

        chain_flow_index = {int(row['flow_id']): idx
                            for idx, row in chain_df.iterrows()}

        if len(chain) == 1:
            sol, chain_gcl, chain_link_sched = _insert_singleton_flow_earliest(
                chain_df, chain_flow_index, global_link_schedule, lcm_ms)
            fid = int(chain_df.iloc[0]['flow_id'])
            global_idx = flow_index.get(fid)
            if global_idx is not None:
                global_sol[global_idx] = sol[0]
            global_gcl.extend(chain_gcl)
            _merge_new_link_schedule(global_link_schedule, chain_link_sched)
            continue

        # 构建本链目标函数；initial_link_schedule使优化器感知前序链占用
        obj_fn = make_objective_function(
            chain_df, rel_mat, chain_flow_index, lcm_ms,
            OFFLINE_BANDWIDTH_BPS,
            initial_link_schedule=global_link_schedule)

        bounds  = [FloatVar(lb=0.0, ub=float(row['period']))
                   for _, row in chain_df.iterrows()]
        problem = Problem(obj_func=obj_fn, bounds=bounds, minmax='min', log_to='none')

        scheduler = ALGORITHM_REGISTRY[optimizer_name](
            **_racfp_chain_optimizer_kwargs(len(chain)))
        t0 = time.time()
        sol, fitness, _ = scheduler.solve(problem)
        opt_time += time.time() - t0
        fitness_history.extend(scheduler.get_fitness_history())

        # 将本链solution写回全局solution（按原始flow_index对齐）
        for fid, local_idx in chain_flow_index.items():
            global_idx = flow_index.get(fid)
            if global_idx is not None:
                global_sol[global_idx] = sol[local_idx]

        # 生成本链GCL；用global_link_schedule做冲突检测（与objective一致）
        chain_gcl, chain_link_sched = generate_gcl(
            sol, chain_df, chain_flow_index,
            OFFLINE_BANDWIDTH_BPS, lcm_ms,
            initial_link_schedule=global_link_schedule)

        global_gcl.extend(chain_gcl)
        # 将本链占用合并到全局占用表，供下一链使用
        _merge_new_link_schedule(global_link_schedule, chain_link_sched)

    total_runtime = racfp_time_s + opt_time   # RACFP时间计入总时间
    return global_gcl, fitness_history, total_runtime, global_sol


# ── 单规模实验 ────────────────────────────────────────────────────

def _run_racfp_sequential(
    optimizer_name: str,
    racfp_result: dict,
    flows_df: pd.DataFrame,
    flow_index: dict,
    rel_mat: np.ndarray,
    lcm_ms: float,
    racfp_time_s: float,
    Problem,
    FloatVar,
    rng_seed: int = 42,
) -> tuple:
    """按 RACFP 调度顺序逐单元调度，并对孤立流采用贪心与小批量优化结合的策略。"""
    global_gcl: list = []
    global_link_schedule: dict = {}
    fitness_history: list = []
    opt_time = 0.0
    singleton_stats = _empty_singleton_stats()
    pending_singletons = []
    global_sol = [0.0] * len(flows_df)

    def optimize_unit(chain, is_singleton_group=False, fallback_count=0):
        """
        对一个 RACFP 调度单元执行局部优化并合并到全局 GCL。

        chain 可以是真实依赖链，也可以是若干关键孤立流组成的伪组。局部优化时
        传入 global_link_schedule，确保后续单元不会占用前序单元已经使用的时隙。
        """

        nonlocal opt_time
        chain_df = _flow_subset_in_order(flows_df, chain)
        if chain_df.empty:
            return

        chain_flow_index = {
            int(row['flow_id']): idx for idx, row in chain_df.iterrows()
        }
        obj_fn = make_objective_function(
            chain_df, rel_mat, chain_flow_index, lcm_ms,
            OFFLINE_BANDWIDTH_BPS,
            initial_link_schedule=global_link_schedule)

        bounds = [FloatVar(lb=0.0, ub=float(row['period']))
                  for _, row in chain_df.iterrows()]
        problem = Problem(obj_func=obj_fn, bounds=bounds, minmax='min', log_to='none')

        opt_kwargs = _racfp_chain_optimizer_kwargs(len(chain))
        scheduler = ALGORITHM_REGISTRY[optimizer_name](**opt_kwargs)
        singleton_stats['racfp_optimizer_calls'] += 1
        singleton_stats['racfp_total_search_budget'] += (
            int(opt_kwargs.get('epoch', 0)) * int(opt_kwargs.get('pop_size', 0))
        )
        np.random.seed(int(rng_seed))
        t0 = time.time()
        sol, _, _ = scheduler.solve(problem)
        opt_time += time.time() - t0
        fitness_history.extend(scheduler.get_fitness_history())

        for fid, local_idx in chain_flow_index.items():
            global_idx = flow_index.get(fid)
            if global_idx is not None:
                global_sol[global_idx] = sol[local_idx]

        chain_gcl, chain_link_sched = generate_gcl(
            sol, chain_df, chain_flow_index,
            OFFLINE_BANDWIDTH_BPS, lcm_ms,
            initial_link_schedule=global_link_schedule)

        global_gcl.extend(chain_gcl)
        _merge_new_link_schedule(global_link_schedule, chain_link_sched)

        if is_singleton_group:
            singleton_stats['n_singleton_optimized'] += len(chain)
            singleton_stats['n_singleton_fallback'] += fallback_count
            singleton_stats['n_pseudo_singleton_groups'] += 1

    def flush_pending_singletons():
        """将已缓存的关键孤立流作为一个伪调度单元批量优化。"""

        if not pending_singletons:
            return
        unit = [item['flow_id'] for item in pending_singletons]
        fallback_count = sum(1 for item in pending_singletons if item['fallback'])
        optimize_unit(unit, is_singleton_group=True, fallback_count=fallback_count)
        pending_singletons.clear()

    def buffer_singleton(fid: int, fallback: bool = False):
        """缓存关键孤立流，达到阈值后触发批量优化。"""

        pending_singletons.append({'flow_id': fid, 'fallback': fallback})
        if len(pending_singletons) >= RACFP_CRITICAL_SINGLETON_GROUP_SIZE:
            flush_pending_singletons()

    for chain in racfp_result['scheduling_order']:
        if len(chain) == 1:
            chain_df = _flow_subset_in_order(flows_df, chain)
            if chain_df.empty:
                continue
            row = chain_df.iloc[0]
            fid = int(row['flow_id'])

            if _is_static_critical_singleton(row):
                buffer_singleton(fid)
                continue

            chain_flow_index = {fid: 0}
            sol, chain_gcl, chain_link_sched = _insert_singleton_flow_earliest(
                chain_df, chain_flow_index, global_link_schedule, lcm_ms)

            greedy_ok = any(int(entry['flow_id']) == fid for entry in chain_gcl)
            delay_ratio = _singleton_delay_ratio(row, sol)
            if greedy_ok and delay_ratio <= RACFP_SINGLETON_DELAY_RATIO_THRESHOLD:
                flush_pending_singletons()
                global_idx = flow_index.get(fid)
                if global_idx is not None:
                    global_sol[global_idx] = sol[0]
                global_gcl.extend(chain_gcl)
                _merge_new_link_schedule(global_link_schedule, chain_link_sched)
                singleton_stats['n_singleton_greedy'] += 1
            else:
                buffer_singleton(fid, fallback=not greedy_ok)
            continue

        flush_pending_singletons()
        optimize_unit(chain)

    flush_pending_singletons()
    total_runtime = racfp_time_s + opt_time
    return global_gcl, fitness_history, total_runtime, global_sol, singleton_stats


def _run_racfp_restarted(
    optimizer_name: str,
    racfp_result: dict,
    flows_df: pd.DataFrame,
    flow_index: dict,
    rel_mat: np.ndarray,
    lcm_ms: float,
    racfp_time_s: float,
    Problem,
    FloatVar,
    obj_fn,
    rng_seed: int,
    n_restarts: int,
) -> tuple:
    """
    对 RACFP+ 方法执行多次顺序调度重启并选择最优结果。

    重启只改变元启发式搜索随机性，不改变 RACFP 的链划分结果。选择准则优先考虑
    成功率，其次比较目标函数和平均时延比。
    """

    best = None
    total_runtime = 0.0
    total_calls = 0
    total_budget = 0
    for attempt in range(max(int(n_restarts), 1)):
        attempt_seed = int(rng_seed) + attempt
        gcl, history, runtime, global_sol, singleton_stats = _run_racfp_sequential(
            optimizer_name, racfp_result, flows_df, flow_index, rel_mat, lcm_ms,
            racfp_time_s, Problem, FloatVar, rng_seed=attempt_seed)
        total_runtime += runtime
        total_calls += int(singleton_stats.get('racfp_optimizer_calls', 0))
        total_budget += int(singleton_stats.get('racfp_total_search_budget', 0))
        fitness = obj_fn(global_sol)
        metrics = _collect_metrics(gcl, global_sol, flows_df, flow_index,
                                   fitness, runtime, lcm_ms, rel_mat)
        key = (metrics['success_rate'], -metrics['fitness'],
               -metrics['avg_delay_ratio'])
        if best is None or key > best['key']:
            best = {
                'key': key,
                'gcl': gcl,
                'history': history,
                'global_sol': global_sol,
                'singleton_stats': singleton_stats,
                'seed': attempt_seed,
            }

    best_stats = dict(best['singleton_stats'])
    best_stats['racfp_optimizer_calls'] = total_calls
    best_stats['racfp_total_search_budget'] = total_budget

    return (
        best['gcl'],
        best['history'],
        total_runtime,
        best['global_sol'],
        best_stats,
        best['seed'],
    )


def run_single_scale(n: int, seed: int = 42) -> dict:
    """
    执行一个流规模和一个随机种子的完整第三章实验。

    该函数同时运行直接优化基线和 RACFP+ 顺序调度方法，并为提出算法导出第四章
    可直接读取的初始状态文件。
    """

    _log_progress(f"[ScaleStart] N={n} seed={seed}")
    print(f"\n{'='*50}")
    print(f"流规模 N={n} (seed={seed})")
    print('='*50)

    flows_df, rel_mat = _load_flows(n, seed)
    flow_index = {int(row['flow_id']): idx for idx, row in flows_df.iterrows()}
    periods    = [int(p) for p in flows_df['period'].unique()]
    lcm_ms     = float(compute_lcm(periods))
    _log_progress(f"[ScaleInfo] N={n} seed={seed} LCM={lcm_ms}ms")
    print(f"  超周期 LCM = {lcm_ms} ms")

    # 加载mealpy
    try:
        mealpy_path = os.path.normpath(os.path.join(
            os.path.dirname(__file__), '..', '..', 'run', 'mealpy-3.0.1'))
        sys.path.insert(0, mealpy_path)
        from mealpy.utils.problem import Problem
        from mealpy.utils.space import FloatVar
    except ImportError:
        print("[ERROR] mealpy未找到，请检查路径: Code/run/mealpy-3.0.1/")
        return {}

    # RACFP划分（测量运行时间，计入RACFP+*算法的总时间）
    t_racfp = time.time()
    racfp        = RACFP()
    racfp_result = racfp.run(flows_df, rel_mat)
    racfp_time_s = time.time() - t_racfp
    _log_progress(
        f"[RACFP] N={n} seed={seed} chains={racfp_result['n_chains']} "
        f"unrelated={racfp_result['n_unrelated']} time_ms={racfp_time_s*1000:.1f}"
    )
    print(f"  RACFP: {racfp_result['n_chains']}个链流组, "
          f"{racfp_result['n_unrelated']}条孤立流 "
          f"(耗时={racfp_time_s*1000:.1f}ms)")

    # 全局问题（直接基线使用）
    obj_fn  = make_objective_function(flows_df, rel_mat, flow_index,
                                      lcm_ms, OFFLINE_BANDWIDTH_BPS)
    bounds  = [FloatVar(lb=0.0, ub=float(row['period']))
               for _, row in flows_df.iterrows()]
    problem = Problem(obj_func=obj_fn, bounds=bounds, minmax='min', log_to='none')

    G = build_invehicle_topology()   # LB-KPR+GA需要拓扑图

    results: dict = {}

    # ── 直接基线：无RACFP，全量流一次性优化 ──────────────────────
    for method_name in CH3_DIRECT_METHODS:
        _log_progress(f"[MethodStart] N={n} seed={seed} method={method_name}")
        print(f"\n  [{method_name}] 直接调度...")

        if method_name == 'LB-KPR+GA':
            scheduler = ALGORITHM_REGISTRY[method_name](
                flows_df=flows_df, G=G,
                rel_mat=rel_mat, flow_index=flow_index, lcm_ms=lcm_ms)
        else:
            scheduler = ALGORITHM_REGISTRY[method_name]()

        np.random.seed(_stable_seed('direct', method_name, n, seed))
        sol, fitness, runtime = scheduler.solve(problem)

        eff_df = getattr(scheduler, 'get_modified_flows_df', lambda: flows_df)()
        gcl, _ = generate_gcl(sol, eff_df, flow_index,
                               OFFLINE_BANDWIDTH_BPS, lcm_ms)

        metrics = _collect_metrics(gcl, sol, eff_df, flow_index,
                                   fitness, runtime, lcm_ms, rel_mat)
        metrics['history'] = scheduler.get_fitness_history()
        _append_incremental_result(n, seed, method_name, metrics)
        _log_progress(
            f"[MethodDone] N={n} seed={seed} method={method_name} "
            f"success={metrics['success_rate']:.3f} delay_ms={metrics['avg_delay_ms']:.4f} "
            f"fitness={fitness:.6f} runtime_s={runtime:.1f}"
        )

        print(f"    成功率={metrics['success_rate']:.3f} | "
              f"时延={metrics['avg_delay_ms']:.4f}ms | "
              f"目标值={fitness:.6f} | 运行={runtime:.1f}s")
        results[method_name] = metrics

    # ── RACFP+优化器：顺序链流调度 ───────────────────────────────
    for racfp_method, base_opt in _RACFP_OPTIMIZER_MAP.items():
        _log_progress(f"[MethodStart] N={n} seed={seed} method={racfp_method}")
        print(f"\n  [{racfp_method}] RACFP顺序调度...")

        n_restarts = _racfp_restarts_for_scale(n)
        gcl, history, runtime, global_sol, singleton_stats, best_seed = _run_racfp_restarted(
            base_opt, racfp_result, flows_df, flow_index, rel_mat, lcm_ms,
            racfp_time_s, Problem, FloatVar, obj_fn, rng_seed=seed,
            n_restarts=n_restarts)

        # 使用与直接基线相同的全局目标函数计算 fitness，
        # 保证第三章所有方法的 fitness 指标具有可比性。
        fitness_approx = obj_fn(global_sol)

        # 使用按原始 flow_index 对齐的全局解向量计算时延和抖动指标。
        metrics = _collect_metrics(gcl, global_sol, flows_df, flow_index,
                                   fitness_approx, runtime, lcm_ms, rel_mat)
        metrics['history'] = history
        metrics.update(singleton_stats)
        metrics['racfp_restarts'] = n_restarts
        metrics['racfp_best_seed'] = best_seed

        if racfp_method == CH3_PROPOSED:
            init_path = export_ch4_initial_state(
                flows_df,
                gcl,
                rel_mat,
                os.path.join(RESULTS_DIR, "ch4_initial_states"),
                filename=f"ch4_initial_state_{n}flows_seed{seed}.json",
            )
            metrics["ch4_initial_state"] = str(init_path)

        print(f"    成功率={metrics['success_rate']:.3f} | "
              f"时延={metrics['avg_delay_ms']:.4f}ms | "
              f"运行={runtime:.1f}s (含RACFP {racfp_time_s*1000:.1f}ms)")
        _append_incremental_result(n, seed, racfp_method, metrics)
        _log_progress(
            f"[MethodDone] N={n} seed={seed} method={racfp_method} "
            f"success={metrics['success_rate']:.3f} delay_ms={metrics['avg_delay_ms']:.4f} "
            f"runtime_s={runtime:.1f} racfp_ms={racfp_time_s*1000:.1f} "
            f"restarts={metrics.get('racfp_restarts', 1)} "
            f"search_budget={metrics.get('racfp_total_search_budget', 0)} "
            f"singleton_greedy={metrics.get('n_singleton_greedy', 0)} "
            f"singleton_opt={metrics.get('n_singleton_optimized', 0)}"
        )
        results[racfp_method] = metrics

    _log_progress(f"[ScaleDone] N={n} seed={seed}")
    return results


# ── 全规模重复实验 ────────────────────────────────────────────────

def run_all_scales(repeat: int = CH3_N_REPEAT) -> dict:
    """按 config 中定义的流规模和重复次数运行第三章主实验。"""

    all_results = {n: {m: [] for m in ALL_METHODS} for n in CH3_FLOW_SIZES}

    for run in range(repeat):
        seed = 42 + run * 13
        print(f"\n{'#'*60}")
        print(f"# 重复 {run+1}/{repeat}  seed={seed}")
        print('#'*60)
        for n in CH3_FLOW_SIZES:
            scale_res = run_single_scale(n, seed=seed)
            for m in ALL_METHODS:
                if m in scale_res:
                    all_results[n][m].append(scale_res[m])

    return all_results


# ── 保存与可视化 ──────────────────────────────────────────────────

def save_and_plot(all_results: dict) -> None:
    """保存第三章结果表、配置快照和所有可视化图表。"""

    print(f"\n\n保存实验结果 → {RESULTS_DIR}")

    metrics_cols = [
        ('success_rate',  '成功率'),
        ('avg_delay_ms',  '平均时延(ms)'),
        ('avg_delay_ratio', '端到端时延比率'),
        ('jitter_ms',     '时延抖动(ms)'),
        ('bw_util',       '带宽利用率'),
        ('deadline_viol', '截止时间违反率'),
        ('fitness',       '目标函数值'),
        ('runtime_s',     '运行时间(s)'),
    ]
    for metric, _ in metrics_cols:
        rows = []
        for n in CH3_FLOW_SIZES:
            row = {'n_flows': n}
            for m in ALL_METHODS:
                vals = [r[metric] for r in all_results[n][m] if metric in r]
                row[f'{m}_mean'] = round(np.mean(vals), 4) if vals else 0.0
                row[f'{m}_std']  = round(np.std(vals),  4) if vals else 0.0
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, f'{metric}.csv'), index=False)

    # 逐次运行详细数据
    detail_rows = []
    for n in CH3_FLOW_SIZES:
        for m in ALL_METHODS:
            for run_i, r in enumerate(all_results[n][m]):
                row = {'n_flows': n, 'method': m, 'run': run_i + 1}
                row.update({k: v for k, v in r.items() if k != 'history'})
                detail_rows.append(row)
    pd.DataFrame(detail_rows).to_csv(
        os.path.join(RESULTS_DIR, 'all_runs_detail.csv'), index=False)

    # 收敛曲线（取150条流规模的最后一次运行，覆盖所有方法）
    ref_n = min(150, max(CH3_FLOW_SIZES))
    conv_data = {}
    for m in ALL_METHODS:
        runs = all_results.get(ref_n, {}).get(m, [])
        if runs and runs[-1].get('history'):
            conv_data[m] = runs[-1]['history']
    if conv_data:
        max_ep = max(len(h) for h in conv_data.values())
        conv_rows = [{'epoch': ep + 1,
                      **{m: (h[ep] if ep < len(h) else None)
                         for m, h in conv_data.items()}}
                     for ep in range(max_ep)]
        pd.DataFrame(conv_rows).to_csv(
            os.path.join(RESULTS_DIR, f'convergence_{ref_n}flows.csv'), index=False)

    # 配置快照
    cfg_snap = {
        'timestamp':      _TIMESTAMP,
        'flow_sizes':     CH3_FLOW_SIZES,
        'n_repeat':       CH3_N_REPEAT,
        'direct_methods': CH3_DIRECT_METHODS,
        'racfp_methods':  CH3_RACFP_METHODS,
        'proposed':       CH3_PROPOSED,
    }
    with open(os.path.join(RESULTS_DIR, 'config_snapshot.json'), 'w',
              encoding='utf-8') as f:
        json.dump(cfg_snap, f, ensure_ascii=False, indent=2)

    # 可视化（ALL_METHODS作为完整方法列表）
    try:
        plot_success_rate(all_results, ALL_METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        plot_average_delay(all_results, ALL_METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        plot_runtime(all_results, ALL_METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        plot_jitter(all_results, ALL_METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        plot_bw_util(all_results, ALL_METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        plot_deadline_viol(all_results, ALL_METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        if conv_data:
            plot_convergence(conv_data, RESULTS_DIR)
        print(f"  图表已保存至 {RESULTS_DIR}")
    except Exception as e:
        print(f"  [WARNING] 可视化失败：{e}")

    # 控制台汇总表
    print("\n" + "="*78)
    print(f"实验结果汇总（N={ref_n}流，时间戳={_TIMESTAMP}）")
    print("="*78)
    print(f"{'算法':<14}{'成功率':>8}{'时延(ms)':>12}{'抖动(ms)':>12}"
          f"{'带宽利用':>10}{'目标值':>12}{'时间(s)':>10}")
    print("-"*78)
    for m in ALL_METHODS:
        runs = all_results.get(ref_n, {}).get(m, [])
        if not runs:
            continue
        sr  = np.mean([r['success_rate']  for r in runs])
        dl  = np.mean([r['avg_delay_ms']  for r in runs])
        jt  = np.mean([r['jitter_ms']     for r in runs])
        bw  = np.mean([r['bw_util']       for r in runs])
        fit = np.mean([r['fitness']        for r in runs])
        rt  = np.mean([r['runtime_s']      for r in runs])
        mark = " < proposed" if m == CH3_PROPOSED else ""
        print(f"{m:<14}{sr:>8.3f}{dl:>12.4f}{jt:>12.4f}"
              f"{bw:>10.3f}{fit:>12.6f}{rt:>10.1f}{mark}")


if __name__ == '__main__':
    all_results = run_all_scales(repeat=CH3_N_REPEAT)
    save_and_plot(all_results)
