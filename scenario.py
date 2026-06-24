# scenario.py — Shared scenario builder + physics (all methods use this)
import numpy as np
import random
import math
import json
from config import *

# ── Reproducible scenario ─────────────────────────────────────────────────────

def build_vehicles(override_seed=None):
    """30 vehicles: 8 aggressive | 15 moderate | 7 conservative"""
    active_seed = override_seed if override_seed is not None else SEED
    random.seed(active_seed)
    np.random.seed(active_seed)
    
    V = []
    
    # 1. Aggressive Vehicles (0 - 7)
    for i in range(8):
        # Inject seed-dependent variations to guarantee unique geometries across simulation seeds
        spatial_deviation = random.uniform(-30.0, 30.0)
        velocity_deviation = random.uniform(-6.0, 6.0)
        
        V.append({
            'id': i, 
            'position': (i * 100 + 30) + spatial_deviation, 
            'velocity': (55 + i * 3) + velocity_deviation,
            'capacity': 4.8e9 + i * 0.35e9, 
            'battery_level': random.randint(20, 100),
            'transmission_power': min((27 + i * 0.6) / 100 * P_MAX, P_MAX),
            'reputation_score': 0.88 + i * 0.015, 
            'player_type': 'aggressive',
            'current_load': 0.0
        })
        
    # 2. Moderate Vehicles (8 - 22)
    for i in range(15):
        spatial_deviation = random.uniform(-40.0, 40.0)
        velocity_deviation = random.uniform(-4.0, 4.0)
        
        V.append({
            'id': 8 + i, 
            'position': (150 + i * 65 + 20) + spatial_deviation, 
            'velocity': (45 + i * 1.8) + velocity_deviation,
            'capacity': 3.0e9 + i * 0.22e9, 
            'battery_level': random.randint(20, 100),
            'transmission_power': min((20 + i * 0.5) / 100 * P_MAX, P_MAX),
            'reputation_score': 0.75 + i * 0.012, 
            'player_type': 'moderate',
            'current_load': 0.0
        })
        
    # 3. Conservative Vehicles (23 - 29)
    for i in range(7):
        spatial_deviation = random.uniform(-25.0, 25.0)
        velocity_deviation = random.uniform(-5.0, 5.0)
        
        V.append({
            'id': 23 + i, 
            'position': (700 + i * 40) + spatial_deviation, 
            'velocity': (35 + i * 2.5) + velocity_deviation,
            'capacity': 1.6e9 + i * 0.18e9, 
            'battery_level': random.randint(20, 100),
            'transmission_power': min((14 + i * 0.7) / 100 * P_MAX, P_MAX),
            'reputation_score': 0.65 + i * 0.018, 
            'player_type': 'conservative',
            'current_load': 0.0
        })
        
    return V

def build_rsus():
    return [
        {'id': 0, 'position': 125, 'capacity': 25e9, 'pricing_strategy': 'dynamic',
         'current_load': 0.0, 'max_queue': 20e9, 'failure_rate': 0.03, 'service_quality': 0.85, 'num_bids': 0},
        {'id': 1, 'position': 375, 'capacity': 20e9, 'pricing_strategy': 'fixed',
         'current_load': 0.0, 'max_queue': 16e9, 'failure_rate': 0.04, 'service_quality': 0.80, 'num_bids': 0},
        {'id': 2, 'position': 625, 'capacity': 28e9, 'pricing_strategy': 'auction',
         'current_load': 0.0, 'max_queue': 22e9, 'failure_rate': 0.02, 'service_quality': 0.90, 'num_bids': 0},
        {'id': 3, 'position': 875, 'capacity': 18e9, 'pricing_strategy': 'dynamic',
         'current_load': 0.0, 'max_queue': 14e9, 'failure_rate': 0.05, 'service_quality': 0.75, 'num_bids': 0},
    ]

def reset_vehicles(vehicles):
    for v in vehicles:
        v['current_load'] = 0.0
        v['tasks_assigned']  = 0
        v['tasks_completed'] = 0
        v['tasks_failed']    = 0
        v['decision_dist']   = {'local': 0, 'v2i': 0, 'v2v': 0}
    return vehicles

def reset_rsus(rsus):
    for r in rsus:
        r['current_load'] = 0.0
        r['num_bids']     = 0
    return rsus

# ── Channel model ──────────────────────────────────────────────────────────────

def channel_gain(distance):
    d   = max(distance, 1.0)
    pl  = (d ** -3.5) * (10 ** -3.0) # Pathloss exponent 3.5
    fad = np.random.exponential(1.0) # Rayleigh fading
    return pl * fad

# ── Task generator ─────────────────────────────────────────────────────────────

def generate_tasks(vehicle_id, player_type, num_tasks=100, step_context=None):
    """Generates tasks with deterministic variations depending on step context."""
    if step_context is not None:
        random.seed(step_context + vehicle_id)
        np.random.seed(step_context + vehicle_id)

    if player_type == 'aggressive':
        ta, tm = int(num_tasks * 0.70), int(num_tasks * 0.20)
    elif player_type == 'moderate':
        ta, tm = int(num_tasks * 0.25), int(num_tasks * 0.50)
    else:
        ta, tm = int(num_tasks * 0.10), int(num_tasks * 0.20)
        
    tc = num_tasks - ta - tm
    tgts = {'aggressive': ta, 'moderate': tm, 'conservative': tc}
    cnts = {'aggressive': 0, 'moderate': 0, 'conservative': 0}
    tasks = []
    
    for j in range(num_tasks):
        tt = next((k for k in ['aggressive', 'moderate', 'conservative'] if cnts[k] < tgts[k]),
                  random.choice(['aggressive', 'moderate', 'conservative']))
        cnts[tt] += 1
        
        if tt == 'aggressive':
            deadline = random.choice([0.05, 0.1, 0.15, 0.2, 0.3, 0.5])
            data_size = random.choice([100e6, 250e6, 500e6])
            cpu_cycles = random.uniform(2e8, 5e8)
            value = random.uniform(7, 10)
        elif tt == 'moderate':
            deadline = random.choice([0.3, 0.5, 0.8, 1, 1.5, 2])
            data_size = random.choice([50e6, 100e6, 250e6])
            cpu_cycles = random.uniform(1e8, 3e8)
            value = random.uniform(4, 7.5)
        else:
            deadline = random.choice([1, 1.5, 2, 2.5, 3])
            data_size = random.choice([25e6, 50e6, 100e6])
            cpu_cycles = random.uniform(0.5e8, 2e8)
            value = random.uniform(1, 4.5)
            
        tasks.append({
            'id': j, 'vehicle_id': vehicle_id, 'task_type': tt,
            'deadline': deadline, 'data_size': data_size,
            'cpu_cycles': cpu_cycles, 'value': value
        })
    return tasks

# ── Shared cost computation ────────────────────────────────────────────────────

def compute_cost(v, task, dec, alpha_i, p_tx_i,
                 best_rsu, best_nbr,
                 all_alphas, all_ptx, all_h,
                 active_v2i, lam=1.0):
    """
    Returns: (cost, T_total, E_total, success)
    Objective: min C_i = W1*T + W2*E
    """
    C = task['cpu_cycles']
    delta = task['data_size']
    f_loc = max(v['capacity'] - v['current_load'], 1e6)

    if dec == 0:                                  # LOCAL
        T = C / f_loc
        E = P_LOC_VEH * T

    elif dec == 1 and best_rsu:                   # V2I → MEC
        I = sum(all_alphas.get(m, 0) * all_ptx.get(m, 0) * all_h.get(m, 0)
                for m in active_v2i if m != v['id'])
        h = all_h.get(v['id'], 1e-20)
        sinr = alpha_i * p_tx_i * h / (I + SIGMA2)
        
        if sinr >= GAMMA_MIN:
            R  = BW * math.log2(1 + sinr)
            Tt = delta / R
            Tm = C / best_rsu['capacity']
            T  = Tt + Tm
            E  = p_tx_i * Tt + P_MEC_RSU * Tm
        else:                                     # SINR fallback
            T = C / f_loc
            E = P_LOC_VEH * T

    elif dec == 2 and best_nbr:                   # V2V → Helper
        d  = abs(v['position'] - best_nbr['position'])
        h  = channel_gain(d)
        R  = BW * math.log2(1 + p_tx_i * h / (SIGMA2 + 1e-30))
        Tt = delta / R
        Tc = C / best_nbr['capacity']
        T  = Tt + Tc
        E  = p_tx_i * Tt + best_nbr['transmission_power'] * Tc

    else:                                         # Default Fallback
        T = C / f_loc
        E = P_LOC_VEH * T

    cost    = W1 * T + W2 * E
    success = (T <= task['deadline'])
    return cost, T, E, success

# ── Load / save scenario JSON ──────────────────────────────────────────────────

def load_scenario(path=DATASET_PATH):
    with open(path) as f:
        sc = json.load(f)
    return sc['vehicles'], sc['rsus']

def save_scenario(path=DATASET_PATH, override_seed=None):
    V = build_vehicles(override_seed=override_seed)
    R = build_rsus()
    sc = {
        'vehicles': V, 'rsus': R,
        'config': {'N_VEHICLES': N_VEHICLES, 'N_RSU': N_RSU, 'SEED': override_seed if override_seed else SEED,
                   'BW': BW, 'SIGMA2': SIGMA2, 'P_MAX': P_MAX, 'W1': W1, 'W2': W2}
    }
    with open(path, 'w') as f:
        json.dump(sc, f, indent=2)
    print(f'✅ Scenario saved: {path}')
    return V, R

if __name__ == '__main__':
    # Test checking variance across multiple simulation configurations
    print("Evaluating scenario variability across environmental seeds...")
    for test_seed in [7, 21, 84]:
        v_list = build_vehicles(override_seed=test_seed)
        print(f" -> Seed {test_seed:2d}: Vehicle 0 Position: {v_list[0]['position']:.2f} m | Velocity: {v_list[0]['velocity']:.2f} m/s")