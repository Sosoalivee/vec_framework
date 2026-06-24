# b1_ngto.py — Baseline 1: Non-Cooperative Game Theory Offloading
# Paper: Hossain et al., Sensors 2022 — Algorithm 1 + Eq.13
# NO neural networks — pure math/game theory
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import math
import random
from config import *
from scenario import (build_vehicles, build_rsus, reset_vehicles, reset_rsus,
                      generate_tasks, channel_gain, compute_cost)


# ── Best-response offloading probability (Eq.13 from paper) ───────────────────

def best_response_pi(t_mec_val, t_cloud_val, t_max, rho, offload_probs, iota, vehicle_id):
    """
    Eq.13: p_i = (t_mec - t_cloud) / (2*rho*t_max*(1 - prod_{j≠i}(1 - iota_j*p_j)))
    Clipped to [0,1]
    """
    if t_max <= 0:
        return 0.0

    # product term: prod_{j≠i}(1 - iota_j * p_j)
    prod = 1.0
    for vid, p in offload_probs.items():
        if vid != vehicle_id:
            prod *= (1.0 - iota * p)

    denom = 2.0 * rho * t_max * (1.0 - prod)

    if abs(denom) < 1e-12:
        return 0.5   # default when denominator near zero

    pi = (t_mec_val - t_cloud_val) / denom
    return float(np.clip(pi, 0.0, 1.0))


# ── MEC & Cloud completion time (Eq.3–7 from paper) ──────────────────────────

def t_mec(task, vehicle, rsu):
    """Total MEC completion time = uplink + execution + downlink (simplified)"""
    d       = max(abs(vehicle['position'] - rsu['position']), 1.0)
    h       = channel_gain(d)
    R       = BW * math.log2(1 + vehicle['transmission_power'] * h / (SIGMA2 + 1e-30))
    t_up    = task['data_size'] / max(R, 1.0)
    u_mec   = rsu['current_load'] / max(rsu['capacity'], 1.0)
    t_exec  = task['data_size'] / max(rsu['capacity'] * (1 - u_mec), 1e6)
    t_down  = task['data_size'] * 0.01 / max(R, 1.0)   # result << input
    return t_up + t_exec + t_down


def t_cloud(task, vehicle):
    """Cloud offload time (via RSU path, simplified WAN model)"""
    t_prop  = 0.150            # 150 ms WAN propagation
    f_cloud = 75e9             # 75 GIPS cloud
    u_cloud = 0.30             # avg utilisation
    t_exec  = task['data_size'] / max(f_cloud * (1 - u_cloud), 1e6)
    t_up    = task['data_size'] / (50e6)   # 50 Mbps WAN uplink
    t_down  = task['data_size'] * 0.01 / (50e6)
    return t_up + t_exec + t_down + t_prop


# ── NGTO Algorithm 1 Core Engine ──────────────────────────────────────────────

def run_ngto(num_tasks=250, episodes=1, verbose=False, current_seed=None):
    """
    Run NGTO game-theoretic offloading evaluation.
    Accepts environmental seed overrides directly from the main master loop.
    Returns: dictionary containing aggregated step results.
    """
    # If a seed is passed from main.py, anchor the random state immediately
    if current_seed is not None:
        np.random.seed(current_seed)
        random.seed(current_seed)

    history = {'rewards':[], 'delays':[], 'energies':[], 'success':[]}

    for ep in range(episodes):
        # Inside run_ngto() / run_random() / run_fcfs():
        vehicles = build_vehicles(override_seed=current_seed)
        rsus     = build_rsus()
        reset_vehicles(vehicles); reset_rsus(rsus)

        ep_delays=[]; ep_energies=[]; ep_success=[]; ep_rewards=[]
        tasks_per_step = max(1, num_tasks // T_STEPS)

        # initialise offloading probabilities for each vehicle
        offload_probs = {v['id']: 0.5 for v in vehicles}

        for t in range(T_STEPS):
            task_batch = [generate_tasks(v['id'], v['player_type'],
                                         tasks_per_step)[0]
                          for v in vehicles]

            step_d=[]; step_e=[]; step_s=[]; step_r=[]

            for i, v in enumerate(vehicles):
                task    = task_batch[i]
                best_rsu= min(rsus, key=lambda r: abs(r['position']-v['position']))

                # compute game-theoretic variables
                tm  = t_mec(task, v, best_rsu)
                tc  = t_cloud(task, v)
                tmax= task['deadline']

                # update best-response probability (Eq.13) via paper specs
                p_i = best_response_pi(tm, tc, tmax,
                                       NGTO_RHO, offload_probs,
                                       NGTO_IOTA, v['id'])
                offload_probs[v['id']] = p_i

                # threshold 0.5 to binarise Nash action selection
                dec = 1 if p_i < 0.5 else 0   # 1=V2I/MEC offload, 0=local computation

                # compute actual cost trajectory using shared environment metrics
                alpha_i = 1.0 / max(N_VEHICLES, 1)
                p_tx    = v['transmission_power']
                active  = [v['id']] if dec == 1 else []
                h_dict  = {v['id']: channel_gain(abs(v['position']-best_rsu['position']))}

                cost, T, E, suc = compute_cost(
                    v, task, dec, alpha_i, p_tx,
                    best_rsu, None,
                    {v['id']: alpha_i}, {v['id']: p_tx},
                    h_dict, active)

                step_d.append(T); step_e.append(E)
                step_s.append(int(suc)); step_r.append(-cost)

                v['current_load'] = min(v['current_load']+task['cpu_cycles']*0.01,
                                        v['capacity'])
                v['tasks_assigned']  += 1
                if suc: v['tasks_completed'] += 1
                else:   v['tasks_failed']    += 1

            ep_delays.extend(step_d); ep_energies.extend(step_e)
            ep_success.extend(step_s); ep_rewards.append(float(np.mean(step_r)))

        history['rewards'].append(float(np.sum(ep_rewards)))
        history['delays'].append(float(np.mean(ep_delays)))
        history['energies'].append(float(np.mean(ep_energies)))
        history['success'].append(float(np.mean(ep_success)))

        if verbose:
            prefix = 'Evaluation' if episodes == 1 else f'Trial {ep+1:3d}/{episodes}'
            print(f'   [NGTO Engine] {prefix} | Seed={current_seed if current_seed else "Default"} | Tasks={num_tasks} | '
                  f'Delay={history["delays"][-1]:.4f}s | '
                  f'Energy={history["energies"][-1]:.4f}J | '
                  f'Success={history["success"][-1]*100:.1f}%')

    return history


if __name__ == '__main__':
    print('================─────────────────────────────────────────────')
    # Standalone verification script verifying multi-task / seed routing compatibility
    print('🧪 STANDALONE VERIFICATION: Simulating main.py Parameter Handovers...')
    print('================─────────────────────────────────────────────')
    TEST_TASKS = [250, 500, 750, 1000]
    TEST_SEEDS = [7, 21, 84, 123, 2026]
    
    for task_load in TEST_TASKS:
        print(f'\n📡 Routing Configuration Matrix: {task_load} Tasks Across Environment Seeds:')
        for seed in TEST_SEEDS:
            # Emulate the main.py calling signature structure perfectly
            res = run_ngto(num_tasks=task_load, episodes=1, verbose=False, current_seed=seed)
            print(f'   ↳ Seed {seed:<4} -> Avg Delay: {res["delays"][-1]:.4f}s | Avg Energy: {res["energies"][-1]:.4f}J | Success: {res["success"][-1]*100:.1f}%')