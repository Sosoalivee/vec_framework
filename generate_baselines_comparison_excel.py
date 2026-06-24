import os
import pandas as pd

from config import TASK_COUNTS, EVAL_SEEDS
from b1_ngto import run_ngto
from b3_random import run_random
from b4_fcfs import run_fcfs


def _append_rows(rows, alg, seed, num_tasks, delays, energies, successes):
    # expects already aggregated (single value each)
    rows.append({
        "Seed": seed,
        "Algorithm": alg,
        "Num_Tasks": num_tasks,
        "Avg_Delay_s": delays,
        "Task_Success_Rate_%": successes,
        "Avg_Energy_J": energies,
    })


def main():
    out_path = os.path.join("outputs", "MADDPG_Comparison_Tasks_Seeds_Baselines.xlsx")

    algorithms = {
        "NGTO": run_ngto,
        "Random": run_random,
        "FCFS": run_fcfs,
    }

    rows = []

    for num_tasks in TASK_COUNTS:
        for seed in EVAL_SEEDS:
            for alg_name, runner in algorithms.items():
                # episodes=1 matches existing baseline summaries style (single rollout)
                res = runner(num_tasks=num_tasks, episodes=1, verbose=False, current_seed=seed)

                avg_delay = float(res["delays"][-1])
                avg_energy = float(res["energies"][-1])
                success_rate = float(res["success"][-1]) * 100.0

                _append_rows(rows, alg_name, seed, num_tasks, avg_delay, avg_energy, success_rate)

    df = pd.DataFrame(rows)

    # Match schema used by plot.py (it expects these exact column names)
    df = df.rename(columns={
        "Num_Tasks": "# Tasks",
        "Task_Success_Rate_%": "Success Rate (%)",
        "Avg_Delay_s": "Avg Delay (s)",
        "Avg_Energy_J": "Avg Energy (J)",
    })

    # Keep column order stable
    ordered = ["# Tasks", "Algorithm", "Success Rate (%)", "Avg Delay (s)", "Avg Energy (J)", "Seed"]
    df = df[[c for c in ordered if c in df.columns]]

    os.makedirs("outputs", exist_ok=True)
    df.to_excel(out_path, index=False)
    print(f"✅ Wrote: {out_path} (rows={len(df)})")


if __name__ == "__main__":
    main()

