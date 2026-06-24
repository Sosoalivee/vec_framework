# b3_random.py — Baseline 3: Random Offloading
# Decision: uniformly random among {local, V2I, V2V} per task per timestep
# NO learning, NO optimization
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import random
from config import *
from scenario import (build_vehicles, build_rsus, reset_vehicles, reset_rsus,
                      generate_tasks, channel_gain, compute_cost)


def run_random(num_tasks=250, episodes=1, verbose=False, current_seed=None):
    """
    Random offloading baseline evaluation.
    Accepts environmental seed overrides directly from the main master loop.
    Returns: history dict matching ML methods format.
    """
    # Force environmental repeatability if a seed is provided
    if current_seed is not None:
        np.random.seed(current_seed)
        random.seed(current_seed)

    history = {'rewards':[], 'delays':[], 'energies':[], 'success':[]}

    for ep in range(episodes):
        vehicles = build_vehicles(override_seed=current_seed)
        rsus     = build_rsus()
        reset_vehicles(vehicles); reset_rsus(rsus)

        ep_delays=[]; ep_energies=[]; ep_success=[]; ep_rewards=[]
        tasks_per_step = max(1, num_tasks // T_STEPS)

        for t in range(T_STEPS):
            task_batch = [generate_tasks(v['id'], v['player_type'],
                                         tasks_per_step)[0]
                          for v in vehicles]
            step_d=[]; step_e=[]; step_s=[]; step_r=[]

            for i, v in enumerate(vehicles):
                task     = task_batch[i]
                dec      = random.randint(0, 2)   # random: 0=local, 1=V2I, 2=V2V
                best_rsu = min(rsus, key=lambda r: abs(r['position']-v['position']))
                nbrs     = [nv for nv in vehicles
                            if nv['id'] != v['id']
                            and abs(nv['position']-v['position']) < 200
                            and nv['capacity']-nv['current_load'] >= F_MIN_VEH]
                best_nbr = max(nbrs, key=lambda nv: nv['capacity']-nv['current_load']) \
                           if nbrs else None

                alpha_i  = 1.0 / max(N_VEHICLES, 1)
                p_tx     = v['transmission_power']
                active   = [v['id']] if dec == 1 else []
                h_dict   = {v['id']: channel_gain(abs(v['position']-best_rsu['position']))}

                cost, T, E, suc = compute_cost(
                    v, task, dec, alpha_i, p_tx,
                    best_rsu, best_nbr,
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
            print(f'   [RND Engine] {prefix} | Seed={current_seed if current_seed else "Default"} | Tasks={num_tasks} | '
                  f'Delay={history["delays"][-1]:.4f}s | '
                  f'Energy={history["energies"][-1]:.4f}J | '
                  f'Success={history["success"][-1]*100:.1f}%')

    return history


if __name__ == '__main__':
    print('================─────────────────────────────────────────────')
    print('🧪 STANDALONE VERIFICATION: Simulating Random Parameter Handovers...')
    print('================─────────────────────────────────────────────')
    TEST_TASKS = [250, 500, 750, 1000]
    TEST_SEEDS = [7, 21, 84, 123, 2026]
    
    for task_load in TEST_TASKS:
        print(f'\n📡 Routing Configuration Matrix: {task_load} Tasks Across Environment Seeds:')
        for seed in TEST_SEEDS:
            res = run_random(num_tasks=task_load, episodes=1, verbose=False, current_seed=seed)
            print(f'   ↳ Seed {seed:<4} -> Avg Delay: {res["delays"][-1]:.4f}s | Avg Energy: {res["energies"][-1]:.4f}J | Success: {res["success"][-1]*100:.1f}%')