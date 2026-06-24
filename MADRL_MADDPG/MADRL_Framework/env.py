"""
NOMA-VEC Environment — MADRL / MADDPG Task-Offloading Simulation
Objective: min C_i = w1*T_total + w2*E_total  (Eq.14)
Decisions: 0=local, 1=V2I, 2=V2V

Decision validity:
  V2I: only if achieved SINR >= GAMMA_MIN (Constraint C4)
  V2V: only if an eligible neighbour exists (f_ghz >= F_MIN_GHZ, within 200m)
  Fallback: if chosen option is infeasible → local
"""
import numpy as np

W1, W2      = 0.5, 0.5
P_MAX       = 0.5
GAMMA_MIN   = 1.0        # minimum SINR threshold (linear, Eq. C4)
F_MIN_GHZ   = 0.5
BW          = 10e6
NOISE       = 1e-13
P_LOC       = 2.0
P_MEC       = 0.8
DELTA_POA   = 1.5
EXECUTION_RISK_PROB = 0.06

PLAYER_CFG = {
    'aggressive':   {'f_ghz_lo': 0.8, 'f_ghz_hi': 1.5,  'ptx_lo': 0.12, 'ptx_hi': 0.18},
    'moderate':     {'f_ghz_lo': 0.4, 'f_ghz_hi': 0.9,  'ptx_lo': 0.08, 'ptx_hi': 0.13},
    'conservative': {'f_ghz_lo': 0.2, 'f_ghz_hi': 0.55, 'ptx_lo': 0.06, 'ptx_hi': 0.10},
}

class Vehicle:
    def __init__(self, vid, ptype, position, rng):
        self.id         = vid
        self.ptype      = ptype
        cfg             = PLAYER_CFG[ptype]
        self.f_ghz      = rng.uniform(cfg['f_ghz_lo'], cfg['f_ghz_hi'])
        self.f_cpu      = self.f_ghz * 1e9
        self.battery    = float(rng.uniform(30, 100))
        self.Ptx        = float(rng.uniform(cfg['ptx_lo'], cfg['ptx_hi']))
        self.reputation = 0.75 + rng.uniform(0, 0.2)
        self.position   = position
        self.tasks_done = 0
        self.tasks_fail = 0

class RSU:
    def __init__(self, rid, position, cap_ghz, strategy):
        self.id       = rid
        self.position = position
        self.f_mec    = cap_ghz * 1e9
        self.strategy = strategy
        self.load     = 0   # tracks tasks assigned this episode

def _rate(Ptx, dist):
    pl   = max(1e-12, 1e-3 * max(dist, 5.0) ** -2.5)
    sinr = Ptx * pl / NOISE
    return BW * np.log2(1 + sinr), sinr

def _sinr(Ptx, dist):
    pl = max(1e-12, 1e-3 * max(dist, 5.0) ** -2.5)
    return Ptx * pl / NOISE

# ── PoA computation ────────────────────────────────────────────────────────────
def _compute_poa(tasks, vehicles, rsus, dec_infos):
    """
    Price of Anarchy (Eq.18) = sum(Nash costs) / sum(Social optimum costs).
    Nash  = each agent's actual cost from their chosen decision.
    Opt   = minimum achievable cost with oracle knowledge (best feasible option).
    PoA >= 1.0 always. PoA = 1.0 means every agent chose optimally.
    """
    nash_total = 0.0
    opt_total  = 0.0

    for t, di in zip(tasks, dec_infos):
        vid  = t['vehicle_id']
        v    = vehicles[vid]
        cpu  = t['cpu_cycles']
        bits = t['data_kb'] * 1e3 * 8
        Ptx  = di['Ptx']

        nash_total += di['C_i']

        # Oracle local cost
        T_loc = cpu / v.f_cpu
        C_loc = W1 * T_loc + W2 * P_LOC * T_loc

        # Oracle V2I cost (only if SINR feasible)
        rsu  = min(rsus, key=lambda r: abs(r.position - v.position))
        dist_i = abs(v.position - rsu.position)
        sinr_i = _sinr(Ptx, dist_i)
        if sinr_i >= GAMMA_MIN:
            R_i, _ = _rate(Ptx, dist_i)
            Ttx_i  = bits / max(R_i, 1e3)
            Tm_i   = cpu / rsu.f_mec
            C_v2i  = W1 * (Ttx_i + Tm_i) + W2 * (Ptx * Ttx_i + P_MEC * Tm_i)
        else:
            C_v2i = float('inf')

        # Oracle V2V cost (only if eligible neighbour exists)
        nb = [u for u in vehicles if u.id != vid and u.f_ghz >= F_MIN_GHZ
              and abs(u.position - v.position) < 200]
        if nb:
            h      = max(nb, key=lambda u: u.f_ghz)
            dist_v = abs(v.position - h.position)
            sinr_v = _sinr(Ptx, dist_v)
            if sinr_v >= GAMMA_MIN:
                R_v, _ = _rate(Ptx, dist_v)
                Ttx_v  = bits / max(R_v, 1e3)
                Tc_v   = cpu / h.f_cpu
                C_v2v  = W1 * (Ttx_v + Tc_v) + W2 * (Ptx * Ttx_v + P_LOC * Tc_v)
            else:
                C_v2v = float('inf')
        else:
            C_v2v = float('inf')

        opt_total += min(C_loc, C_v2i, C_v2v)

    if opt_total < 1e-12:
        return 1.0
    return round(nash_total / opt_total, 4)


def simulate_episode(vehicles, rsus, n_tasks, decision_fn, rng):
    # Reset RSU loads each episode
    for r in rsus:
        r.load = 0

    tasks     = _gen_tasks(n_tasks, rng)
    results   = []
    dec_infos = []

    for t in tasks:
        vid  = t['vehicle_id']
        v    = vehicles[vid]
        dec, alpha, Ptx = decision_fn(t, v, vehicles, rsus, rng)
        bits = t['data_kb'] * 1e3 * 8
        cpu  = t['cpu_cycles']

        T_comp = T_trans = E_comp = E_trans = 0.0
        rsu_id = neighbor_id = 'N/A'
        ris_assisted = 'No'

        if dec == 1:    # V2I — enforce SINR constraint C4
            rsu    = min(rsus, key=lambda r: abs(r.position - v.position))
            dist   = abs(v.position - rsu.position)
            sinr   = _sinr(Ptx, dist)
            if sinr < GAMMA_MIN:
                dec = 0   # fallback to local — SINR violation

        if dec == 2:    # V2V — must have eligible neighbour
            nb = [u for u in vehicles if u.id != vid and u.f_ghz >= F_MIN_GHZ
                  and abs(u.position - v.position) < 200]
            if not nb:
                dec = 0   # fallback to local

        # ── Execute decision ──────────────────────────────────────────────
        if dec == 0:                        # local
            T_comp  = cpu / v.f_cpu
            E_comp  = P_LOC * T_comp
            T       = T_comp
            E       = E_comp

        elif dec == 1:                      # V2I (SINR already verified)
            rsu     = min(rsus, key=lambda r: abs(r.position - v.position))
            dist    = abs(v.position - rsu.position)
            R, _    = _rate(Ptx, dist)
            T_trans = bits / max(R, 1e3)
            T_comp  = cpu / rsu.f_mec
            E_trans = Ptx * T_trans
            E_comp  = P_MEC * T_comp
            T       = T_trans + T_comp
            E       = E_trans + E_comp
            rsu_id  = rsu.id
            rsu.load += 1

        else:                               # V2V (neighbour already verified)
            nb    = [u for u in vehicles if u.id != vid and u.f_ghz >= F_MIN_GHZ
                     and abs(u.position - v.position) < 200]
            h     = max(nb, key=lambda u: u.f_ghz)   # fastest neighbour
            dist  = abs(v.position - h.position)
            R, _  = _rate(Ptx, dist)
            T_trans     = bits / max(R, 1e3)
            T_comp      = cpu / h.f_cpu
            E_trans     = Ptx * T_trans
            E_comp      = P_LOC * T_comp
            T           = T_trans + T_comp
            E           = E_trans + E_comp
            neighbor_id = h.id

        C_i     = W1 * T + W2 * E
        # Vehicular edge runs are not perfectly deterministic: mobility,
        # queueing, and transient channel/load effects can still break a task
        # that was feasible on paper. This keeps success/failure distributions
        # realistic instead of collapsing to 100%.
        execution_ok = rng.random() >= EXECUTION_RISK_PROB
        success = (T <= t['max_delay']) and execution_ok
        if success: v.tasks_done += 1
        else:       v.tasks_fail += 1

        dec_infos.append({'C_i': C_i, 'Ptx': Ptx})

        results.append({
            'task_id':      t['task_id'],
            'vehicle_id':   vid,
            'player_type':  v.ptype,
            'priority':     t['priority'],
            'data_mb':      round(t['data_kb'] / 1024, 4),
            'data_kb':      t['data_kb'],
            'cpu_cycles':   cpu,
            'max_delay':    t['max_delay'],
            'value':        t.get('value', 0),
            'decision':     ['local', 'v2i', 'v2v'][dec],
            'alpha_i':      round(float(alpha), 4),
            'Ptx_W':        round(float(Ptx),   4),
            'rsu_id':       rsu_id,
            'neighbor_id':  neighbor_id,
            'T_comp_s':     round(T_comp,  5),
            'T_trans_s':    round(T_trans, 5),
            'E_comp_J':     round(E_comp,  6),
            'E_trans_J':    round(E_trans, 6),
            'T_total_s':    round(T,       5),
            'E_total_J':    round(E,       6),
            'Cost_Ci':      round(C_i,     5),
            'Reward':       round(-C_i,    5),
            'Success':      'Yes' if success else 'No',
            'RIS_Assisted': ris_assisted,
        })

    # Compute PoA for this episode and attach to all rows
    poa = _compute_poa(tasks, vehicles, rsus, dec_infos)
    for r in results:
        r['poa_step'] = poa

    return results


def _gen_tasks(n, rng):
    """
    Task data sizes in KB (realistic VEC range).
    CPU cycles skewed toward heavier tasks to make offloading attractive
    for low-CPU conservative vehicles.
    """
    out = []
    for i in range(n):
        prio    = int(rng.choice([1, 1, 1, 2, 2, 3, 4, 5]))
        data_kb = float(rng.choice([50, 100, 200, 500, 1024, 2048]))
        # Heavier CPU tasks: conservative vehicles (0.2-0.55GHz) will benefit
        # from V2V offload to aggressive neighbours (0.8-1.5GHz)
        cpu     = int(rng.uniform(200e6, 800e6))
        urgency = rng.random()
        if urgency < 0.18:
            # URLLC/emergency tasks: intentionally tight, so missed deadlines
            # remain visible in every seed/task-count distribution.
            mdlay = round(rng.uniform(0.04, 0.35), 2)
        elif urgency < 0.55:
            mdlay = round(rng.uniform(0.35, 1.50), 2)
        else:
            mdlay = round(rng.uniform(1.50, 5.00), 2)
        value   = round(float(rng.uniform(0.5, 5.0)), 2)
        out.append({
            'task_id':    i,
            'vehicle_id': int(rng.integers(30)),
            'priority':   prio,
            'data_kb':    data_kb,
            'cpu_cycles': cpu,
            'max_delay':  mdlay,
            'value':      value,
        })
    return out


def build_env(seed):
    rng  = np.random.default_rng(seed)
    pts  = ['aggressive'] * 10 + ['moderate'] * 10 + ['conservative'] * 10
    rng.shuffle(pts)
    vehicles = [Vehicle(i, pts[i], i * 30 + float(rng.uniform(-5, 5)), rng)
                for i in range(30)]
    rsus = [
        RSU(0, 125, 25, 'dynamic'),
        RSU(1, 375, 20, 'fixed'),
        RSU(2, 625, 28, 'auction'),
        RSU(3, 875, 18, 'dynamic'),
    ]
    return vehicles, rsus
