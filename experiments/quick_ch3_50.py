"""Quick Chapter 3 run for the OMNeT++ GCL replay closed loop.

This script only runs the thesis proposed method:
    50 flows + RACFP + IPSO + ch4_initial_state export

It is intentionally separate from ch3_offline_exp.py, because the full
experiment runs all Chapter 3 comparison methods and all flow scales.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scheduling.offline.racfp import RACFP
from scheduling.offline.gcl_optimizer import calculate_success_rate, compute_lcm

from experiments import ch3_offline_exp as ch3


def _load_mealpy_classes():
    """Load the bundled mealpy classes used by the Chapter 3 optimizers."""
    root = Path(__file__).resolve().parents[2]
    mealpy_path = root.parent / "run" / "mealpy-3.0.1"
    if str(mealpy_path) not in sys.path:
        sys.path.insert(0, str(mealpy_path))

    from mealpy.utils.problem import Problem
    from mealpy.utils.space import FloatVar

    return Problem, FloatVar


def main() -> None:
    n_flows = 50
    seed = 42

    Problem, FloatVar = _load_mealpy_classes()

    print("=" * 78)
    print("Quick Chapter 3: 50 flows, RACFP+IPSO only")
    print("=" * 78)

    flows_df, rel_mat = ch3._load_flows(n_flows, seed)
    flow_index = {int(row["flow_id"]): idx for idx, row in flows_df.iterrows()}
    lcm_ms = float(compute_lcm([int(p) for p in flows_df["period"].unique()]))
    print(f"LCM = {lcm_ms:.1f} ms")

    t0 = time.time()
    racfp = RACFP()
    racfp_result = racfp.run(flows_df, rel_mat)
    racfp_time_s = time.time() - t0
    print(
        f"RACFP: chains={racfp_result['n_chains']}, "
        f"unrelated={racfp_result['n_unrelated']}, "
        f"time={racfp_time_s * 1000:.1f} ms"
    )

    gcl, history, runtime_s, global_sol = ch3._run_racfp_sequential(
        "IPSO",
        racfp_result,
        flows_df,
        flow_index,
        rel_mat,
        lcm_ms,
        racfp_time_s,
        Problem,
        FloatVar,
    )

    success_rate = calculate_success_rate(gcl, len(flows_df))
    fitness_approx = (1.0 - success_rate) ** 0.5
    metrics = ch3._collect_metrics(
        gcl,
        global_sol,
        flows_df,
        flow_index,
        fitness_approx,
        runtime_s,
        lcm_ms,
    )
    metrics["history"] = history

    init_path = ch3.export_ch4_initial_state(
        flows_df,
        gcl,
        rel_mat,
        os.path.join(ch3.RESULTS_DIR, "ch4_initial_states"),
        filename=f"ch4_initial_state_{n_flows}flows_seed{seed}.json",
    )
    metrics["ch4_initial_state"] = str(init_path)

    pd.DataFrame(
        [
            {
                "n_flows": n_flows,
                "seed": seed,
                "method": "RACFP+IPSO",
                **{k: v for k, v in metrics.items() if k != "history"},
            }
        ]
    ).to_csv(os.path.join(ch3.RESULTS_DIR, "quick_ch3_50_summary.csv"), index=False)

    with open(os.path.join(ch3.RESULTS_DIR, "quick_ch3_50_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_flows": n_flows,
                "seed": seed,
                "method": "RACFP+IPSO",
                "results_dir": ch3.RESULTS_DIR,
                "ch4_initial_state": str(init_path),
                "metrics": {k: v for k, v in metrics.items() if k != "history"},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("-" * 78)
    print(f"success_rate      = {metrics['success_rate']:.3f}")
    print(f"avg_delay_ms      = {metrics['avg_delay_ms']:.4f}")
    print(f"jitter_ms         = {metrics['jitter_ms']:.4f}")
    print(f"deadline_viol     = {metrics['deadline_viol']:.3f}")
    print(f"runtime_s         = {runtime_s:.1f}")
    print(f"ch4_initial_state = {init_path}")
    print(f"RESULTS_DIR       = {ch3.RESULTS_DIR}")


if __name__ == "__main__":
    main()
