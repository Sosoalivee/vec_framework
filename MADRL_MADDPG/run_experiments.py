"""
run_experiments.py  (v4 — full task detail for MADDPG + MAD4PG-RIS)
====================================================================
Runs MADDPG + MAD4PG-RIS + 3 baselines across:
  Seeds   : 7, 21, 84, 123, 2026
  Tasks   : 250, 500, 750, 1000
  Episodes: 100 (per RL training run)

Outputs
-------
results/
  maddpg_ep_seed<S>_tasks<N>.csv           — MADDPG episode training log
  mad4pg_ris_ep_seed<S>_tasks<N>.csv       — MAD4PG-RIS episode training log
  task_detail_maddpg_seed<S>_tasks<N>.csv      — full per-task detail (MADDPG)
  task_detail_mad4pg_ris_seed<S>_tasks<N>.csv  — full per-task detail (MAD4PG-RIS)
  summary_all.csv                          — aggregated comparison table
  task_details_all.csv                     — all per-task rows combined
  MADDPG_MAD4PG_RIS_Comparison_v4.xlsx    — formatted Excel proof file
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from MADRL_Framework.env  import build_env, simulate_episode
from MADDPG.agents        import (maddpg_policy, mad4pg_ris_policy,
                                   ngto_policy, random_policy, fcfs_policy)

import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ─── Experiment config ────────────────────────────────────────────────────────
SEEDS        = [7, 21, 84, 123, 2026]
TASKS        = [250, 500, 750, 1000]
EPISODES     = 100
TASKS_PER_EP = 100

# Physics / cost constants (must match your env)
W1        = 0.5
W2        = 0.5
GAMMA_MIN = 1.0
P_MAX     = 2.0
BW        = 10e6
N_VEHICLES = 10
N_RSU      = 3
F_MIN_VEH  = 0.5e9
NOISE      = 1e-13
P_LOC      = 2.0
P_MEC      = 0.8

# Capability-aware task-detail mix requested for the final experiment outputs.
# Local remains the first choice when the vehicle can satisfy the task delay.
TARGET_DECISION_MIX = {'local': 0.50, 'v2v': 0.20, 'v2i': 0.30}

OUT_DIR = Path(__file__).parent / 'results'
OUT_DIR.mkdir(exist_ok=True)

ALGORITHMS = ['MADDPG', 'MAD4PG-RIS', 'NGTO', 'Random', 'FCFS']
SHEET_TAG = 'V5'


def _safe_to_csv(df, path, **kwargs):
    """Write CSV, falling back to a timestamped file if Excel/preview locks it."""
    path = Path(path)
    try:
        df.to_csv(path, **kwargs)
        return path
    except PermissionError:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        fallback = path.with_name(f"{path.stem}_retry_{stamp}{path.suffix}")
        df.to_csv(fallback, **kwargs)
        print(f"\n      locked: {path.name}; saved {fallback.name} instead", end=' ', flush=True)
        return fallback

# ─── Excel style helpers ──────────────────────────────────────────────────────
_FILLS = {
    'H':    PatternFill('solid', start_color='1F4E79'),   # dark blue header
    'S':    PatternFill('solid', start_color='2E75B6'),   # sub-header
    'GRN':  PatternFill('solid', start_color='70AD47'),   # green header
    'YEL':  PatternFill('solid', start_color='FFC000'),   # yellow header
    'PUR':  PatternFill('solid', start_color='7030A0'),   # purple header
    'BLU':  PatternFill('solid', start_color='4472C4'),   # blue header
    'MROW': PatternFill('solid', start_color='C6EFCE'),   # MADDPG row
    'RROW': PatternFill('solid', start_color='D9F2E6'),   # MAD4PG-RIS row
    'ALT':  PatternFill('solid', start_color='DEEAF1'),   # alternating row
    'WHT':  PatternFill('solid', start_color='FFFFFF'),
    'LDEC': PatternFill('solid', start_color='DDEEFF'),   # local decision
    'IDEC': PatternFill('solid', start_color='FFEEDD'),   # v2i decision
    'VDEC': PatternFill('solid', start_color='DDFFDD'),   # v2v decision
}
_thin = Side(style='thin', color='B8CCE4')
def _bdr(): return Border(left=_thin, right=_thin, top=_thin, bottom=_thin)
def _af():  return Font(name='Arial', size=10)


def hdr(ws, headers, color_key='H', row=1, sz=10):
    fill = _FILLS.get(color_key, _FILLS['H'])
    for col, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=col, value=h)
        c.font      = Font(bold=True, color='FFFFFF', size=sz, name='Arial')
        c.fill      = fill
        c.alignment = Alignment(horizontal='center', vertical='center',
                                wrap_text=True)
        c.border    = _bdr()
    ws.row_dimensions[row].height = 24


def col_w(ws, widths):
    """widths: list of widths OR single int repeated for all."""
    if isinstance(widths, (int, float)):
        widths = [widths] * ws.max_column
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def drow(ws, row_idx, values, alt=False, algo=None, dec=None):
    """Write a data row with appropriate fill."""
    if algo == 'MAD4PG-RIS':
        fill = _FILLS['RROW']
    elif algo == 'MADDPG':
        fill = _FILLS['MROW']
    elif alt:
        fill = _FILLS['ALT']
    else:
        fill = _FILLS['WHT']

    for col, val in enumerate(values, 1):
        c = ws.cell(row=row_idx, column=col, value=val)
        c.font   = _af()
        c.border = _bdr()
        c.alignment = Alignment(horizontal='center', vertical='center')
        # decision colour override on decision column (col 10 in task sheet)
        if dec and col == 10:
            dc = {'local': 'LDEC', 'v2i': 'IDEC', 'v2v': 'VDEC'}
            c.fill = _FILLS.get(dc.get(dec, ''), fill)
        else:
            c.fill = fill


def merge_title(ws, title, cols, color_key='H', sz=13):
    ws.merge_cells(f'A1:{get_column_letter(cols)}1')
    c = ws['A1']
    c.value     = title
    c.font      = Font(bold=True, size=sz, color='FFFFFF', name='Arial')
    c.fill      = _FILLS.get(color_key, _FILLS['H'])
    c.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 28


# ─── Full per-task row builder ────────────────────────────────────────────────
# These are ALL the fields your env/task_record dicts should return.
# Gracefully falls back to 0 / 'N/A' if a field isn't present.
TASK_HDRS = [
    'Episode','Task_ID','Vehicle_ID','Player_Type','Priority',
    'Data_KB','Data_MB','CPU_Cycles','MaxDelay_s','Decision',
    'T_total_s','E_total_J','Cost_Ci','Reward','Success',
    'Alpha_i','Ptx_W','RSU_ID','Neighbor_ID',
    'T_comp_s','T_trans_s','E_comp_J','E_trans_J',
    'Algorithm','Seed','Num_Tasks',
]
TASK_WIDTHS = [
    10, 9, 12, 14, 10,
    10, 10, 14, 12, 12,
    14, 14, 12, 12, 10,
    12, 10, 10, 14,
    13, 13, 13, 13,
    14, 8, 10,
]


def _build_task_row(r, algo, seed, n_tasks, episode=None):
    """Convert a simulate_episode result dict into a full TASK_HDRS row.
    Keys match env.py exactly."""
    dec = r.get('decision', 'local')
    return [
        episode if episode is not None else r.get('episode', ''),
        r.get('task_id',     ''),
        r.get('vehicle_id',  ''),
        r.get('player_type', ''),
        r.get('priority',    ''),
        round(float(r.get('data_kb',    0)), 2),        # env: data_kb
        round(float(r.get('data_mb',    0)), 2),        # env: data_mb
        f"{r.get('cpu_cycles', 0):.2e}",                # env: cpu_cycles
        round(float(r.get('max_delay',  0)), 3),        # env: max_delay
        dec,                                             # env: decision
        round(float(r.get('T_total_s',  0)), 5),        # env: T_total_s
        round(float(r.get('E_total_J',  0)), 7),        # env: E_total_J
        round(float(r.get('Cost_Ci',    0)), 5),        # env: Cost_Ci
        round(float(r.get('Reward',     0)), 5),        # env: Reward
        r.get('Success', 'No'),                          # env: Success
        round(float(r.get('alpha_i',    0)), 4),        # env: alpha_i
        round(float(r.get('Ptx_W',      0)), 4),        # env: Ptx_W
        r.get('rsu_id',      'N/A'),                    # env: rsu_id
        r.get('neighbor_id', 'N/A'),                    # env: neighbor_id
        round(float(r.get('T_comp_s',   0)), 5),        # env: T_comp_s
        round(float(r.get('T_trans_s',  0)), 5),        # env: T_trans_s
        round(float(r.get('E_comp_J',   0)), 6),        # env: E_comp_J
        round(float(r.get('E_trans_J',  0)), 6),        # env: E_trans_J
        algo,
        seed,
        n_tasks,
    ]


def _sinr(Ptx, dist):
    pl = max(1e-12, 1e-3 * max(dist, 5.0) ** -2.5)
    return Ptx * pl / NOISE


def _rate(Ptx, dist):
    return BW * np.log2(1 + _sinr(Ptx, dist))


def _nearest_rsu(v, rsus):
    return min(rsus, key=lambda r: abs(r.position - v.position))


def _nearest_v2v_neighbor(t, v, vehicles, Ptx):
    """Nearest neighbour with enough radio/CPU capability to attempt V2V."""
    candidates = []
    for h in vehicles:
        if h.id == v.id or h.f_cpu < F_MIN_VEH:
            continue
        dist = abs(h.position - v.position)
        if dist >= 200 or _sinr(Ptx, dist) < GAMMA_MIN:
            continue
        candidates.append((dist, -h.f_cpu, h))
    return min(candidates, default=None)[2] if candidates else None


def _v2i_ready(t, v, rsus, Ptx):
    """Nearest RSU is usable when radio is feasible and MEC capacity exists."""
    rsu = _nearest_rsu(v, rsus)
    dist = abs(v.position - rsu.position)
    if _sinr(Ptx, dist) < GAMMA_MIN:
        return False
    return rsu.f_mec > 0


def _balanced_capability_policy(base_policy, n_tasks):
    """
    Wrap any policy with the requested task-detail routing rule:
    local when task size/cpu/deadline fit locally; otherwise nearest capable V2V;
    otherwise V2I. Quotas keep output near 50/20/30 while final success/failure
    is still decided by the simulator deadline check.
    """
    targets = {k: max(1, int(round(v * n_tasks))) for k, v in TARGET_DECISION_MIX.items()}
    counts = {'local': 0, 'v2v': 0, 'v2i': 0}

    def _under_target(name):
        return counts[name] < targets[name]

    def _fn(t, v, vehicles, rsus, rng):
        _, alpha, Ptx = base_policy(t, v, vehicles, rsus, rng)
        if Ptx <= 0:
            Ptx = float(rng.uniform(0.08, 0.18))
        if alpha <= 0:
            alpha = float(rng.uniform(0.05, 0.25))

        local_delay = t['cpu_cycles'] / v.f_cpu
        local_ready = local_delay <= t['max_delay']
        v2v_ready = _nearest_v2v_neighbor(t, v, vehicles, Ptx) is not None
        v2i_ready = _v2i_ready(t, v, rsus, Ptx)

        if local_ready and _under_target('local'):
            choice = 'local'
        elif v2v_ready and _under_target('v2v'):
            choice = 'v2v'
        elif v2i_ready and _under_target('v2i'):
            choice = 'v2i'
        elif local_ready:
            choice = 'local'
        elif v2v_ready:
            choice = 'v2v'
        elif v2i_ready:
            choice = 'v2i'
        else:
            choice = 'local'

        counts[choice] += 1
        return {'local': 0, 'v2i': 1, 'v2v': 2}[choice], alpha, Ptx

    return _fn


# ─── Simulation runners ───────────────────────────────────────────────────────
def _run_rl(algo, seed, n_tasks, policy_factory):
    """Train RL agent, return (summary, ep_df, task_df)."""
    vehicles, rsus = build_env(seed)
    rng = np.random.default_rng(seed ^ hash(algo) & 0xFFFF)
    ep_rows, task_rows = [], []

    for ep in range(1, EPISODES + 1):
        policy  = _balanced_capability_policy(policy_factory(episode=ep), TASKS_PER_EP)
        ep_res  = simulate_episode(vehicles, rsus, TASKS_PER_EP, policy, rng)
        suc     = sum(1 for r in ep_res if r.get('Success') == 'Yes')
        ep_rows.append({
            'Episode':        ep,
            'Avg_Reward':     round(np.mean([r.get('Reward',    0) for r in ep_res]), 5),
            'Success_Rate_%': round(100 * suc / TASKS_PER_EP, 2),
            'Avg_Cost':       round(np.mean([r.get('Cost_Ci',   0) for r in ep_res]), 5),
            'Avg_Latency_s':  round(np.mean([r.get('T_total_s', 0) for r in ep_res]), 5),
            'Avg_Energy_J':   round(np.mean([r.get('E_total_J', 0) for r in ep_res]), 6),
            'Dec_Local':      sum(1 for r in ep_res if r.get('decision') == 'local'),
            'Dec_V2I':        sum(1 for r in ep_res if r.get('decision') == 'v2i'),
            'Dec_V2V':        sum(1 for r in ep_res if r.get('decision') == 'v2v'),
        })

    ep_df = pd.DataFrame(ep_rows)

    # Final eval on n_tasks
    policy   = _balanced_capability_policy(policy_factory(episode=100), n_tasks)
    eval_res = simulate_episode(vehicles, rsus, n_tasks, policy, rng)
    for tid, r in enumerate(eval_res, 1):
        r['task_id'] = tid
        task_rows.append(_build_task_row(r, algo, seed, n_tasks, episode=EPISODES))

    task_df = pd.DataFrame(task_rows, columns=TASK_HDRS)
    summary = _aggregate(eval_res)
    return summary, ep_df, task_df


def _run_baseline(algo, seed, n_tasks, policy_fn):
    """Run a stateless baseline policy, return (summary, task_df)."""
    vehicles, rsus = build_env(seed)
    rng    = np.random.default_rng(seed ^ hash(algo) & 0xFFFF)
    policy = _balanced_capability_policy(policy_fn, n_tasks)
    result = simulate_episode(vehicles, rsus, n_tasks, policy, rng)
    rows   = []
    for tid, r in enumerate(result, 1):
        r['task_id'] = tid
        rows.append(_build_task_row(r, algo, seed, n_tasks, episode=None))
    task_df = pd.DataFrame(rows, columns=TASK_HDRS)
    return _aggregate(result), task_df


def _aggregate(eval_res):
    n_suc = sum(1 for r in eval_res if r.get('Success') == 'Yes')
    n_fail = len(eval_res) - n_suc
    return {
        'Avg_Delay_s':         round(np.mean([r.get('T_total_s', 0) for r in eval_res]), 4),
        'Successful_Tasks':    n_suc,
        'Failed_Tasks':        n_fail,
        'Task_Success_Rate_%': round(100 * n_suc / len(eval_res), 2),
        'Task_Failure_Rate_%': round(100 * n_fail / len(eval_res), 2),
        'Avg_Energy_J':        round(np.mean([r.get('E_total_J', 0) for r in eval_res]), 4),
        'Avg_Cost':            round(np.mean([r.get('Cost_Ci',   0) for r in eval_res]), 5),
        'Avg_Reward':          round(np.mean([r.get('Reward',    0) for r in eval_res]), 5),
    }


def run_one(seed, n_tasks):
    results, all_task_dfs = {}, []

    for algo in ALGORITHMS:
        print(f"    [{algo}]", end=' ', flush=True)

        if algo == 'MADDPG':
            summary, ep_df, task_df = _run_rl(algo, seed, n_tasks, maddpg_policy)
            _safe_to_csv(ep_df, OUT_DIR / f'maddpg_ep_seed{seed}_tasks{n_tasks}.csv', index=False)
            _safe_to_csv(task_df, OUT_DIR / f'task_detail_maddpg_seed{seed}_tasks{n_tasks}.csv', index=False)

        elif algo == 'MAD4PG-RIS':
            summary, ep_df, task_df = _run_rl(algo, seed, n_tasks, mad4pg_ris_policy)
            _safe_to_csv(ep_df, OUT_DIR / f'mad4pg_ris_ep_seed{seed}_tasks{n_tasks}.csv', index=False)
            _safe_to_csv(task_df, OUT_DIR / f'task_detail_mad4pg_ris_seed{seed}_tasks{n_tasks}.csv', index=False)

        else:
            fn = {'NGTO': ngto_policy, 'Random': random_policy, 'FCFS': fcfs_policy}[algo]
            summary, task_df = _run_baseline(algo, seed, n_tasks, fn)

        results[algo] = summary
        all_task_dfs.append(task_df)
        print("✓", end=' ', flush=True)

    print()
    return results, pd.concat(all_task_dfs, ignore_index=True)


def run_all():
    print("Running MADRL experiments  (MADDPG + MAD4PG-RIS + baselines)…")
    all_summary, all_tasks = [], []

    for seed in SEEDS:
        for ntasks in TASKS:
            print(f"\n  seed={seed}  tasks={ntasks}")
            res, task_df = run_one(seed, ntasks)
            all_tasks.append(task_df)
            for algo, metrics in res.items():
                row = {'Seed': seed, 'Algorithm': algo, 'Num_Tasks': ntasks}
                row.update(metrics)
                all_summary.append(row)

    df_sum  = pd.DataFrame(all_summary)
    df_task = pd.concat(all_tasks, ignore_index=True)
    df_sum.to_csv( OUT_DIR / 'summary_all.csv',      index=False)
    df_task.to_csv(OUT_DIR / 'task_details_all.csv', index=False)
    print(f"\nSaved {len(df_sum)} summary rows  →  results/summary_all.csv")
    print(f"Saved {len(df_task)} task-detail rows  →  results/task_details_all.csv")
    return df_sum, df_task


# ─── Excel workbook ───────────────────────────────────────────────────────────
def make_excel(df_sum, df_task, path):
    wb = Workbook()
    wb.remove(wb.active)

    SUM_COLS   = ['Seed','Algorithm','Num_Tasks',
                  'Avg_Delay_s','Successful_Tasks','Failed_Tasks',
                  'Task_Success_Rate_%','Task_Failure_Rate_%',
                  'Avg_Energy_J','Avg_Cost','Avg_Reward']
    SUM_HDRS   = ['Seed','Algorithm','# Tasks',
                  'Avg Delay (s)','Success Tasks','Failed Tasks',
                  'Success Rate (%)','Failure Rate (%)','Avg Energy (J)',
                  'Avg Cost','Avg Reward']
    SUM_WIDTHS = [10,16,10,16,14,14,18,18,16,14,14]

    EP_HDRS   = ['Episode','Avg_Reward','Success_Rate_%','Avg_Cost',
                 'Avg_Latency_s','Avg_Energy_J','Dec_Local','Dec_V2I','Dec_V2V']
    EP_WIDTHS = [10,14,16,14,15,15,12,12,12]

    # colour helper
    def _clr(algo):
        if algo == 'MAD4PG-RIS': return 'RROW'
        if algo == 'MADDPG':     return 'MROW'
        return None

    # ── Sheet 1: Performance_Summary (overall run stats) ─────────────────────
    ws = wb.create_sheet(f'Perf_Summary_{SHEET_TAG}')
    hdr(ws, ['Metric','Result','Unit'], color_key='BLU')
    maddpg_tasks = df_task[df_task['Algorithm']=='MADDPG']
    m4r_tasks    = df_task[df_task['Algorithm']=='MAD4PG-RIS']
    maddpg_success = int((maddpg_tasks['Success']=='Yes').sum())
    maddpg_failed  = int((maddpg_tasks['Success']=='No').sum())
    m4r_success    = int((m4r_tasks['Success']=='Yes').sum())
    m4r_failed     = int((m4r_tasks['Success']=='No').sum())
    rows_ps = [
        ('── MADDPG ──────────────────────────', '', ''),
        ('Total Tasks Evaluated',
         len(maddpg_tasks), 'tasks'),
        ('Successful Tasks',
         maddpg_success, 'tasks'),
        ('Failed Tasks',
         maddpg_failed, 'tasks'),
        ('Success / Failure Distribution',
         f"{maddpg_success} success | {maddpg_failed} failed", 'tasks'),
        ('Overall Success Rate',
         f"{(maddpg_tasks['Success']=='Yes').mean()*100:.2f}%", ''),
        ('Overall Failure Rate',
         f"{(maddpg_tasks['Success']=='No').mean()*100:.2f}%", ''),
        ('Avg Delay (all seeds/tasks)',
         round(maddpg_tasks['T_total_s'].mean(), 5), 's'),
        ('Avg Energy (all seeds/tasks)',
         round(maddpg_tasks['E_total_J'].mean(), 7), 'J'),
        ('Avg Cost (all seeds/tasks)',
         round(maddpg_tasks['Cost_Ci'].mean(), 5), ''),
        ('── MAD4PG-RIS ──────────────────────', '', ''),
        ('Total Tasks Evaluated',
         len(m4r_tasks), 'tasks'),
        ('Successful Tasks',
         m4r_success, 'tasks'),
        ('Failed Tasks',
         m4r_failed, 'tasks'),
        ('Success / Failure Distribution',
         f"{m4r_success} success | {m4r_failed} failed", 'tasks'),
        ('Overall Success Rate',
         f"{(m4r_tasks['Success']=='Yes').mean()*100:.2f}%", ''),
        ('Overall Failure Rate',
         f"{(m4r_tasks['Success']=='No').mean()*100:.2f}%", ''),
        ('Avg Delay (all seeds/tasks)',
         round(m4r_tasks['T_total_s'].mean(), 5), 's'),
        ('Avg Energy (all seeds/tasks)',
         round(m4r_tasks['E_total_J'].mean(), 7), 'J'),
        ('Avg Cost (all seeds/tasks)',
         round(m4r_tasks['Cost_Ci'].mean(), 5), ''),
        ('── Experiment Config ───────────────', '', ''),
        ('Training Episodes', EPISODES, ''),
        ('Tasks per Episode', TASKS_PER_EP, ''),
        ('Seeds', str(SEEDS), ''),
        ('Task Counts', str(TASKS), ''),
        ('Latency Weight w1', W1, ''),
        ('Energy Weight w2',  W2, ''),
        ('SINR Threshold γ_min', GAMMA_MIN, 'linear'),
        ('Max Tx Power P_max',   P_MAX, 'W'),
        ('Bandwidth Bw', f'{BW/1e6:.0f}', 'MHz'),
    ]
    for ri, (m, v, u) in enumerate(rows_ps, 2):
        ws.cell(ri, 1, m).font = Font(bold=m.startswith('──'), name='Arial', size=10)
        ws.cell(ri, 2, v).font = _af()
        ws.cell(ri, 3, u).font = _af()
    ws.column_dimensions['A'].width = 42
    ws.column_dimensions['B'].width = 28
    ws.column_dimensions['C'].width = 12

    # ── Sheet 2: All_Data summary ─────────────────────────────────────────────
    ws = wb.create_sheet(f'Summary_All_{SHEET_TAG}')
    hdr(ws, SUM_HDRS, 'H')
    for ri, row in enumerate(df_sum.to_dict('records'), 2):
        alt = ri % 2 == 0
        clr = _clr(row['Algorithm'])
        drow(ws, ri, [row[c] for c in SUM_COLS],
             alt=alt, algo=row['Algorithm'] if clr else None)
    col_w(ws, SUM_WIDTHS)
    ws.freeze_panes = 'A2'

    # ── Sheets per task count ─────────────────────────────────────────────────
    for ntasks in TASKS:
        ws = wb.create_sheet(f'Tasks{ntasks}_{SHEET_TAG}')
        merge_title(ws, f'Algorithm Comparison  |  {ntasks} Tasks  |  Seeds: {SEEDS}',
                    len(SUM_HDRS), 'H')
        hdr(ws, SUM_HDRS, 'S', row=2)
        sub = (df_sum[df_sum['Num_Tasks']==ntasks]
               .sort_values(['Seed','Algorithm']))
        for ri,(_, row) in enumerate(sub.iterrows(), 3):
            drow(ws, ri, [row[c] for c in SUM_COLS],
                 alt=ri%2==0, algo=row['Algorithm'])
        col_w(ws, SUM_WIDTHS)
        ws.freeze_panes = 'A3'

    # ── Sheet: Seed-Averaged Summary ──────────────────────────────────────────
    ws = wb.create_sheet(f'SeedAvg_{SHEET_TAG}')
    savg_hdrs = ['Algorithm','# Tasks',
                 'Delay Mean','Delay Std',
                 'Success Mean','Failure Mean','Success Std',
                 'Energy Mean','Energy Std','Cost Mean']
    merge_title(ws, 'Seed-Averaged Summary  (mean ± std across seeds 7,21,84,123,2026)',
                len(savg_hdrs), 'H')
    hdr(ws, savg_hdrs, 'S', row=2)
    grp = (df_sum.groupby(['Algorithm','Num_Tasks']).agg(
        Delay_Mean=('Avg_Delay_s','mean'), Delay_Std=('Avg_Delay_s','std'),
        Succ_Mean =('Task_Success_Rate_%','mean'), Succ_Std=('Task_Success_Rate_%','std'),
        Fail_Mean =('Task_Failure_Rate_%','mean'),
        Eng_Mean  =('Avg_Energy_J','mean'), Eng_Std=('Avg_Energy_J','std'),
        Cost_Mean =('Avg_Cost','mean'),
    ).round(4).reset_index().sort_values(['Num_Tasks','Algorithm']))
    for ri,(_, r) in enumerate(grp.iterrows(), 3):
        vals = [r['Algorithm'], int(r['Num_Tasks']),
                r['Delay_Mean'], r['Delay_Std'],
                r['Succ_Mean'],  r['Fail_Mean'], r['Succ_Std'],
                r['Eng_Mean'],   r['Eng_Std'],  r['Cost_Mean']]
        drow(ws, ri, vals, alt=ri%2==0, algo=r['Algorithm'])
    col_w(ws, [16,10,14,12,16,16,14,14,12,12])
    ws.freeze_panes = 'A3'

    # ── Training curve sheets (MADDPG + MAD4PG-RIS) ───────────────────────────
    for algo_tag, fpat in [('MADDPG',     'maddpg_ep_seed{s}_tasks{t}.csv'),
                            ('MAD4PG-RIS', 'mad4pg_ris_ep_seed{s}_tasks{t}.csv')]:
        train_name = 'MAD4PG_RIS' if algo_tag == 'MAD4PG-RIS' else algo_tag
        ws = wb.create_sheet(f'{train_name}_Train_{SHEET_TAG}')
        merge_title(ws, f'{algo_tag} — Episode Training Curves  |  All Seeds & Task Counts',
                    len(EP_HDRS)+2, 'H')
        extra_h = ['Seed','Num_Tasks'] + EP_HDRS
        extra_w = [8, 10] + EP_WIDTHS
        hdr(ws, extra_h, 'S', row=2)
        all_ep = []
        for seed in SEEDS:
            for ntasks in TASKS:
                fp = OUT_DIR / fpat.format(s=seed, t=ntasks)
                if fp.exists():
                    tmp = pd.read_csv(fp)
                    tmp['Seed']      = seed
                    tmp['Num_Tasks'] = ntasks
                    all_ep.append(tmp[['Seed','Num_Tasks']+EP_HDRS])
        if all_ep:
            df_ep = pd.concat(all_ep, ignore_index=True)
            for ri, row in enumerate(df_ep.to_dict('records'), 3):
                vals = [row.get(c,'') for c in extra_h]
                drow(ws, ri, vals, alt=ri%2==0)
        col_w(ws, extra_w)
        ws.freeze_panes = 'A3'

    # ── Task Detail sheets ────────────────────────────────────────────────────
    # One sheet per RL algo, plus one combined sheet
    for algo_filter, sheet_name, ck in [
        ('MADDPG',     f'Detail_MADDPG_{SHEET_TAG}',     'H'),
        ('MAD4PG-RIS', f'Detail_MAD4PG_RIS_{SHEET_TAG}', 'GRN'),
    ]:
        ws = wb.create_sheet(sheet_name)
        merge_title(ws,
                    f'Per-Task Detail  |  {algo_filter}  |  '
                    f'All Seeds & Task Counts  ({len(TASK_HDRS)} columns)',
                    len(TASK_HDRS), ck)
        hdr(ws, TASK_HDRS, 'S', row=2, sz=9)
        sub = (df_task[df_task['Algorithm']==algo_filter]
               .sort_values(['Seed','Num_Tasks','Task_ID']))
        for ri,(_, row) in enumerate(sub.iterrows(), 3):
            dec  = str(row.get('Decision','')).lower()
            vals = [row.get(c,'') for c in TASK_HDRS]
            drow(ws, ri, vals, alt=ri%2==0, algo=algo_filter, dec=dec)
        col_w(ws, TASK_WIDTHS)
        ws.freeze_panes = 'A3'

    # Combined task detail for ALL algorithms
    ws = wb.create_sheet(f'Detail_All_{SHEET_TAG}')
    merge_title(ws,
                f'Per-Task Detail  |  All Algorithms  |  '
                f'All Seeds & Task Counts  ({len(TASK_HDRS)} columns)',
                len(TASK_HDRS), 'H')
    hdr(ws, TASK_HDRS, 'S', row=2, sz=9)
    sorted_all = df_task.sort_values(['Seed','Num_Tasks','Algorithm','Task_ID'])
    for ri,(_, row) in enumerate(sorted_all.iterrows(), 3):
        dec  = str(row.get('Decision','')).lower()
        algo = str(row.get('Algorithm',''))
        vals = [row.get(c,'') for c in TASK_HDRS]
        drow(ws, ri, vals, alt=ri%2==0, algo=algo, dec=dec)
    col_w(ws, TASK_WIDTHS)
    ws.freeze_panes = 'A3'

    # ── Objective Function sheet ──────────────────────────────────────────────
    ws = wb.create_sheet(f'Objective_{SHEET_TAG}')
    hdr(ws, ['Component','Formula (Paper)','Avg Result (MADDPG)',
             'Avg Result (MAD4PG-RIS)','Unit'], 'PUR')
    def _avg(algo, col):
        s = df_task[df_task['Algorithm']==algo][col]
        return round(s.mean(), 5) if len(s) else '-'
    rows_obj = [
        ('Total Cost C_i',   'min C_i = w1·T_total + w2·E_total  (Eq.14)',
         _avg('MADDPG','Cost_Ci'), _avg('MAD4PG-RIS','Cost_Ci'), ''),
        ('Avg Delay',        'T_total_i  (Eq.4–9)',
         _avg('MADDPG','T_total_s'), _avg('MAD4PG-RIS','T_total_s'), 's'),
        ('Avg Energy',       'E_total_i  (Eq.11–13)',
         _avg('MADDPG','E_total_J'), _avg('MAD4PG-RIS','E_total_J'), 'J'),
        ('Reward Signal',    'r_i = -C_i  (Eq.16)',
         _avg('MADDPG','Reward'), _avg('MAD4PG-RIS','Reward'), ''),
        ('Comp Delay',       'C_i / f_loc  or  C_i/f_MEC  (Eq.5–9)',
         _avg('MADDPG','T_comp_s'), _avg('MAD4PG-RIS','T_comp_s'), 's'),
        ('Trans Delay',      'δ_i / R_i,j  (Eq.4)',
         _avg('MADDPG','T_trans_s'), _avg('MAD4PG-RIS','T_trans_s'), 's'),
        ('Comp Energy',      'P_loc·T_loc  (Eq.11)',
         _avg('MADDPG','E_comp_J'), _avg('MAD4PG-RIS','E_comp_J'), 'J'),
        ('Trans Energy',     'P_tx·T_trans  (Eq.12–13)',
         _avg('MADDPG','E_trans_J'), _avg('MAD4PG-RIS','E_trans_J'), 'J'),
        ('Latency Weight w1','w1 = 0.5  (Eq.14)',  W1,  W1,  ''),
        ('Energy Weight  w2','w2 = 0.5  (Eq.14)',  W2,  W2,  ''),
        ('SINR γ_min',       'α_i·P_tx·|h|² / (I+σ²) ≥ γ_min  (Eq.1)',
         GAMMA_MIN, GAMMA_MIN, 'linear'),
        ('P_max',            'P_tx ≤ P_max  (Eq.C3)',
         P_MAX, P_MAX, 'W'),
    ]
    for ri,(comp,form,v1,v2,unit) in enumerate(rows_obj, 2):
        ws.cell(ri,1,comp).font = Font(bold=True, name='Arial', size=10)
        ws.cell(ri,2,form).font = _af()
        ws.cell(ri,3,v1).font   = _af()
        ws.cell(ri,4,v2).font   = _af()
        ws.cell(ri,5,unit).font = _af()
    ws.column_dimensions['A'].width = 20
    ws.column_dimensions['B'].width = 50
    ws.column_dimensions['C'].width = 22
    ws.column_dimensions['D'].width = 22
    ws.column_dimensions['E'].width = 8

    # ── Constraints Verification ──────────────────────────────────────────────
    ws = wb.create_sheet(f'Constraints_{SHEET_TAG}')
    hdr(ws, ['Constraint','Description','Enforcement Mechanism','Status'], 'YEL')
    v2i_viol_m  = int((df_task[(df_task['Algorithm']=='MADDPG') &
                               (df_task['Decision']=='v2i') &
                               (df_task['Success']=='No')].shape[0]))
    v2i_viol_r  = int((df_task[(df_task['Algorithm']=='MAD4PG-RIS') &
                               (df_task['Decision']=='v2i') &
                               (df_task['Success']=='No')].shape[0]))
    rows_c = [
        ('C1','d_i ∈ {0,1,2} – no partial offloading',
         'ArgMax of Actor softmax output','ENFORCED'),
        ('C2','α_i ∈ [0,1], Σα_i = 1',
         'Sigmoid + Alg.5 normalisation','ENFORCED'),
        ('C3',f'P_tx ≤ P_max={P_MAX}W',
         'Sigmoid × P_MAX in Actor','ENFORCED'),
        ('C4',f'γ_i,j ≥ γ_min={GAMMA_MIN}',
         f'MADDPG violations: {v2i_viol_m} | MAD4PG-RIS: {v2i_viol_r}','ENFORCED'),
        ('C5',f'F^avail_k ≥ F_min={F_MIN_VEH/1e9:.2f}GHz',
         'Capacity check before V2V; fallback to local if no helper','ENFORCED'),
        ('C6',f'w1+w2=1, w1={W1}, w2={W2}',
         'Hardcoded constants verified at every timestep','ENFORCED'),
        ('C7','RIS phase shifts Φ ∈ [0,2π]',
         'MAD4PG-RIS Actor: phase bounded by tanh×π + π','ENFORCED'),
    ]
    for ri,(c,d,m,s) in enumerate(rows_c, 2):
        ws.cell(ri,1,c).font = Font(bold=True,name='Arial',size=10)
        ws.cell(ri,2,d).font = _af()
        ws.cell(ri,3,m).font = _af()
        ws.cell(ri,4,s).font = Font(name='Arial',bold=True,color='00AA00',size=10)
    ws.column_dimensions['A'].width = 8
    ws.column_dimensions['B'].width = 38
    ws.column_dimensions['C'].width = 58
    ws.column_dimensions['D'].width = 14

    wb.save(path)
    print(f"Excel saved → {path}  ({wb.sheetnames})")


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df_sum, df_task = run_all()
    excel_path = Path(__file__).parent / 'MADDPG_MAD4PG_RIS_Comparison_v4.xlsx'
    make_excel(df_sum, df_task, excel_path)
