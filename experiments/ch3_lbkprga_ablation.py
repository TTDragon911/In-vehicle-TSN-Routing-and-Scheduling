"""
第三章LB-KPR+GA补充对比实验脚本。

该脚本与ch3_offline_exp.py保持独立，避免影响第三章主实验入口。
实验内容包括：

  1. LB-KPR+GA直接联合路由与调度
  2. RACFP+LB-KPR+GA顺序链流调度

实验结果保存在experiments/results/ch3_lbkprga/<时间戳>/目录下。
"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network.topology import build_invehicle_topology
from scheduling.offline.racfp import RACFP
from scheduling.offline.gcl_optimizer import (
    make_objective_function,
    generate_gcl,
    compute_lcm,
)
from scheduling.offline.algorithms.lbkprga import LBKPRGAScheduler
from config import (
    CH3_FLOW_SIZES,
    CH3_N_REPEAT,
    OFFLINE_BANDWIDTH_BPS,
)

import experiments.ch3_offline_exp as ch3


_TIMESTAMP = datetime.now().strftime("%Y_%m_%d_%H_%M")
_BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "results", "ch3_lbkprga")
RESULTS_DIR = os.path.join(_BASE_DIR, _TIMESTAMP)
os.makedirs(RESULTS_DIR, exist_ok=True)

DETAIL_CSV = os.path.join(RESULTS_DIR, "lbkprga_racfp_ablation_detail.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "lbkprga_racfp_ablation_summary.csv")


def _configured_flow_sizes():
    """读取实验流规模；若未设置环境变量，则使用config.py中的配置。"""
    raw = os.environ.get("LBKPRGA_FLOW_SIZES", "").strip()
    if not raw:
        return list(CH3_FLOW_SIZES)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _configured_repeat():
    """读取重复实验次数；若未设置环境变量，则使用config.py中的配置。"""
    raw = os.environ.get("LBKPRGA_N_REPEAT", "").strip()
    if not raw:
        return int(CH3_N_REPEAT)
    return int(raw)


def _load_mealpy():
    """从本地依赖目录加载mealpy的Problem和FloatVar类。"""
    mealpy_path = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "..", "run", "mealpy-3.0.1"))
    sys.path.insert(0, mealpy_path)
    from mealpy.utils.problem import Problem
    from mealpy.utils.space import FloatVar
    return Problem, FloatVar


def _make_problem(flows_df, rel_mat, flow_index, lcm_ms, Problem, FloatVar,
                  initial_link_schedule=None):
    """根据业务流子集和已有占用表构造mealpy优化问题。"""
    obj_fn = make_objective_function(
        flows_df, rel_mat, flow_index, lcm_ms, OFFLINE_BANDWIDTH_BPS,
        initial_link_schedule=initial_link_schedule)
    bounds = [FloatVar(lb=0.0, ub=float(row["period"]))
              for _, row in flows_df.iterrows()]
    return obj_fn, Problem(obj_func=obj_fn, bounds=bounds,
                           minmax="min", log_to="none")


def _merge_link_schedule(global_link_schedule, returned_schedule):
    """将新生成的链路占用合并到全局链路占用表。"""
    for key, intervals in returned_schedule.items():
        existing = global_link_schedule.setdefault(key, [])
        existing_set = set(existing)
        for interval in intervals:
            if interval not in existing_set:
                existing.append(interval)
                existing_set.add(interval)


def _flow_subset_in_order(flows_df, flow_ids):
    """按给定flow_id顺序提取业务流子表。"""
    rows = []
    for fid in flow_ids:
        match = flows_df[flows_df["flow_id"] == fid]
        if not match.empty:
            rows.append(match.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def _run_direct_lbkprga(flows_df, rel_mat, flow_index, lcm_ms, G, Problem,
                        FloatVar, seed):
    """执行LB-KPR选路，并在全局业务流集合上运行一次GA调度。"""
    obj_fn, problem = _make_problem(flows_df, rel_mat, flow_index, lcm_ms,
                                    Problem, FloatVar)
    scheduler = LBKPRGAScheduler(
        flows_df=flows_df, G=G, rel_mat=rel_mat,
        flow_index=flow_index, lcm_ms=lcm_ms)
    np.random.seed(ch3._stable_seed("lbkprga-direct", len(flows_df), seed))
    sol, fitness, runtime = scheduler.solve(problem)
    eff_df = scheduler.get_modified_flows_df()
    gcl, _ = generate_gcl(sol, eff_df, flow_index,
                          OFFLINE_BANDWIDTH_BPS, lcm_ms)
    metrics = ch3._collect_metrics(gcl, sol, eff_df, flow_index,
                                   fitness, runtime, lcm_ms, rel_mat)
    metrics.update({
        "method": "LB-KPR+GA",
        "use_racfp": False,
        "racfp_chains": 0,
        "racfp_unrelated": 0,
        "racfp_optimizer_calls": 1,
        "racfp_total_search_budget": 30 * 100,
    })
    return metrics


def _run_racfp_lbkprga_once(flows_df, rel_mat, flow_index, lcm_ms, G, Problem,
                            FloatVar, seed):
    """执行一次RACFP+LB-KPR+GA调度，并返回经过约束校验的指标。"""
    t_route = time.time()
    routed_flows_df = LBKPRGAScheduler(flows_df=flows_df, G=G)._lbkpr_routing()
    route_time_s = time.time() - t_route

    t_racfp = time.time()
    racfp_result = RACFP().run(routed_flows_df, rel_mat)
    racfp_time_s = time.time() - t_racfp

    global_gcl = []
    global_link_schedule = {}
    global_sol = [0.0] * len(flows_df)
    opt_time = 0.0
    singleton_stats = ch3._empty_singleton_stats()
    pending_singletons = []

    def optimize_unit(unit, is_singleton_group=False, fallback_count=0):
        """对 LB-KPR 改路由后的一个 RACFP 调度单元执行 GA 局部优化。"""

        nonlocal opt_time
        unit_df = _flow_subset_in_order(routed_flows_df, unit)
        if unit_df.empty:
            return

        unit_flow_index = {
            int(row["flow_id"]): idx for idx, row in unit_df.iterrows()
        }
        _, problem = _make_problem(
            unit_df, rel_mat, unit_flow_index, lcm_ms,
            Problem, FloatVar,
            initial_link_schedule=global_link_schedule)

        opt_kwargs = ch3._racfp_chain_optimizer_kwargs(len(unit))
        scheduler = LBKPRGAScheduler(**opt_kwargs)
        singleton_stats["racfp_optimizer_calls"] += 1
        singleton_stats["racfp_total_search_budget"] += (
            int(opt_kwargs.get("epoch", 0)) * int(opt_kwargs.get("pop_size", 0))
        )
        np.random.seed(ch3._stable_seed("racfp-lbkprga", len(flows_df),
                                        seed, tuple(unit)))
        sol, _, runtime = scheduler.solve(problem)
        opt_time += runtime

        for fid, local_idx in unit_flow_index.items():
            global_idx = flow_index.get(fid)
            if global_idx is not None:
                global_sol[global_idx] = sol[local_idx]

        unit_gcl, unit_link_schedule = generate_gcl(
            sol, unit_df, unit_flow_index,
            OFFLINE_BANDWIDTH_BPS, lcm_ms,
            initial_link_schedule=global_link_schedule)
        global_gcl.extend(unit_gcl)
        _merge_link_schedule(global_link_schedule, unit_link_schedule)

        if is_singleton_group:
            singleton_stats["n_singleton_optimized"] += len(unit)
            singleton_stats["n_singleton_fallback"] += fallback_count
            singleton_stats["n_pseudo_singleton_groups"] += 1

    def flush_pending_singletons():
        """将缓存的关键孤立流批量提交给优化器。"""

        if not pending_singletons:
            return
        unit = [item["flow_id"] for item in pending_singletons]
        fallback_count = sum(1 for item in pending_singletons
                             if item["fallback"])
        optimize_unit(unit, is_singleton_group=True,
                      fallback_count=fallback_count)
        pending_singletons.clear()

    def buffer_singleton(fid, fallback=False):
        """缓存需要优化处理的孤立流，并在达到阈值时刷新。"""

        pending_singletons.append({"flow_id": fid, "fallback": fallback})
        from config import RACFP_CRITICAL_SINGLETON_GROUP_SIZE
        if len(pending_singletons) >= RACFP_CRITICAL_SINGLETON_GROUP_SIZE:
            flush_pending_singletons()

    for unit in racfp_result["scheduling_order"]:
        if len(unit) == 1:
            unit_df = _flow_subset_in_order(routed_flows_df, unit)
            if unit_df.empty:
                continue
            row = unit_df.iloc[0]
            fid = int(row["flow_id"])

            if ch3._is_static_critical_singleton(row):
                buffer_singleton(fid)
                continue

            unit_flow_index = {fid: 0}
            sol, unit_gcl, unit_link_schedule = ch3._insert_singleton_flow_earliest(
                unit_df, unit_flow_index, global_link_schedule, lcm_ms)
            greedy_ok = any(int(entry["flow_id"]) == fid for entry in unit_gcl)
            delay_ratio = ch3._singleton_delay_ratio(row, sol)
            from config import RACFP_SINGLETON_DELAY_RATIO_THRESHOLD
            if greedy_ok and delay_ratio <= RACFP_SINGLETON_DELAY_RATIO_THRESHOLD:
                flush_pending_singletons()
                global_idx = flow_index.get(fid)
                if global_idx is not None:
                    global_sol[global_idx] = sol[0]
                global_gcl.extend(unit_gcl)
                _merge_link_schedule(global_link_schedule, unit_link_schedule)
                singleton_stats["n_singleton_greedy"] += 1
            else:
                buffer_singleton(fid, fallback=not greedy_ok)
            continue

        flush_pending_singletons()
        optimize_unit(unit)

    flush_pending_singletons()

    total_runtime = route_time_s + racfp_time_s + opt_time
    obj_fn = make_objective_function(routed_flows_df, rel_mat, flow_index,
                                     lcm_ms, OFFLINE_BANDWIDTH_BPS)
    fitness = obj_fn(global_sol)
    metrics = ch3._collect_metrics(global_gcl, global_sol, routed_flows_df,
                                   flow_index, fitness, total_runtime, lcm_ms,
                                   rel_mat)
    metrics.update({
        "method": "RACFP+LB-KPR+GA",
        "use_racfp": True,
        "racfp_chains": racfp_result["n_chains"],
        "racfp_unrelated": racfp_result["n_unrelated"],
        "racfp_time_s": racfp_time_s,
        "lbkpr_route_time_s": route_time_s,
    })
    metrics.update(singleton_stats)
    return metrics


def _run_racfp_lbkprga(flows_df, rel_mat, flow_index, lcm_ms, G, Problem,
                       FloatVar, seed):
    """多次运行RACFP+LB-KPR+GA，并保留综合表现最优的一次结果。"""
    n_restarts = ch3._racfp_restarts_for_scale(len(flows_df))
    best = None
    total_runtime = 0.0
    total_calls = 0
    total_budget = 0

    for attempt in range(max(int(n_restarts), 1)):
        attempt_seed = int(seed) + attempt
        metrics = _run_racfp_lbkprga_once(
            flows_df, rel_mat, flow_index, lcm_ms, G, Problem, FloatVar,
            attempt_seed)
        total_runtime += float(metrics.get("runtime_s", 0.0))
        total_calls += int(metrics.get("racfp_optimizer_calls", 0))
        total_budget += int(metrics.get("racfp_total_search_budget", 0))

        key = (
            float(metrics.get("success_rate", 0.0)),
            -float(metrics.get("fitness", float("inf"))),
            -float(metrics.get("avg_delay_ratio", float("inf"))),
        )
        if best is None or key > best["key"]:
            best = {"key": key, "metrics": metrics, "seed": attempt_seed}

    result = dict(best["metrics"])
    result["runtime_s"] = total_runtime
    result["racfp_optimizer_calls"] = total_calls
    result["racfp_total_search_budget"] = total_budget
    result["racfp_restarts"] = n_restarts
    result["racfp_best_seed"] = best["seed"]
    return result


def run_one(n_flows, seed, Problem, FloatVar):
    """在指定流规模和随机种子下运行两种LB-KPR+GA实验形式。"""
    flows_df, rel_mat = ch3._load_flows(n_flows, seed)
    flow_index = {int(row["flow_id"]): idx
                  for idx, row in flows_df.iterrows()}
    lcm_ms = float(compute_lcm([int(p) for p in flows_df["period"].unique()]))
    G = build_invehicle_topology()

    rows = []
    rows.append(_run_direct_lbkprga(
        flows_df, rel_mat, flow_index, lcm_ms, G, Problem, FloatVar, seed))
    rows.append(_run_racfp_lbkprga(
        flows_df, rel_mat, flow_index, lcm_ms, G, Problem, FloatVar, seed))

    for row in rows:
        row.update({
            "n_flows": n_flows,
            "seed": seed,
            "lcm_ms": lcm_ms,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
    return rows


def save_summary(detail_df):
    """将逐次实验明细聚合为均值和标准差统计表。"""
    metric_cols = [
        "success_rate",
        "avg_delay_ratio",
        "avg_delay_ms",
        "jitter_ms",
        "deadline_viol",
        "runtime_s",
        "fitness",
        "n_scheduled",
        "n_raw_scheduled",
        "n_invalid_incomplete",
        "n_invalid_deadline",
        "n_invalid_resource",
        "n_invalid_dependency",
        "n_invalid_collaboration",
        "racfp_optimizer_calls",
        "racfp_total_search_budget",
    ]
    rows = []
    for (n_flows, method), group in detail_df.groupby(["n_flows", "method"]):
        row = {"n_flows": n_flows, "method": method}
        for metric in metric_cols:
            vals = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=0))
        rows.append(row)
    pd.DataFrame(rows).sort_values(["n_flows", "method"]).to_csv(
        SUMMARY_CSV, index=False)


def main():
    """命令行入口函数。"""
    Problem, FloatVar = _load_mealpy()
    flow_sizes = _configured_flow_sizes()
    n_repeat = _configured_repeat()
    all_rows = []
    print(f"LB-KPR+GA supplement experiment: sizes={flow_sizes}, repeats={n_repeat}")
    for run in range(n_repeat):
        seed = 42 + run * 13
        for n_flows in flow_sizes:
            print(f"\n[LB-KPR+GA] n={n_flows}, seed={seed}", flush=True)
            rows = run_one(n_flows, seed, Problem, FloatVar)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(DETAIL_CSV, index=False)
            for row in rows:
                print(
                    f"  {row['method']}: success={row['success_rate']:.3f}, "
                    f"delay_ratio={row['avg_delay_ratio']:.5f}, "
                    f"runtime={row['runtime_s']:.1f}s",
                    flush=True)

    detail_df = pd.DataFrame(all_rows)
    detail_df.to_csv(DETAIL_CSV, index=False)
    save_summary(detail_df)
    print(f"\nSaved detail: {DETAIL_CSV}")
    print(f"Saved summary: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
