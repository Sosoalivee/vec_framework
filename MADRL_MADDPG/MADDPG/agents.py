"""Agent decision policies."""
import numpy as np

P_MAX = 0.5; P_LOC = 2.0; P_MEC = 0.8; BW = 10e6; NOISE = 1e-13
W1 = W2 = 0.5
GAMMA_MIN = 1.0   # SINR threshold — must match env.py

def _R(Ptx, dist):
    pl = max(1e-12, 1e-3 * max(dist, 5) ** -2.5)
    return BW * np.log2(1 + Ptx * pl / NOISE)

def _sinr(Ptx, dist):
    pl = max(1e-12, 1e-3 * max(dist, 5) ** -2.5)
    return Ptx * pl / NOISE

def _R_ris(Ptx, dist, n_elements=32, phase_gain=0.85):
    """RIS-enhanced rate: direct + N²-scaled reflected path."""
    direct_pl = max(1e-12, 1e-3 * max(dist, 5) ** -2.5)
    hop       = max(dist / 2, 5)
    ris_pl    = max(1e-12, 1e-3 * hop ** -2.5)
    combined  = direct_pl + phase_gain * (n_elements ** 2) * ris_pl
    return BW * np.log2(1 + Ptx * combined / NOISE)

# ── Cost functions (all use data_kb * 1e3 * 8 for bits) ──────────────────────

def _c_loc(t, v):
    T = t['cpu_cycles'] / v.f_cpu
    return W1 * T + W2 * P_LOC * T, T

def _c_v2i(t, v, rsu, Ptx):
    dist = abs(v.position - rsu.position)
    bits = t['data_kb'] * 1e3 * 8
    Ttx  = bits / max(_R(Ptx, dist), 1e3)
    Tm   = t['cpu_cycles'] / rsu.f_mec
    return W1 * (Ttx + Tm) + W2 * (Ptx * Ttx + P_MEC * Tm), Ttx + Tm

def _c_v2i_ris(t, v, rsu, Ptx, n_elements=32, phase_gain=0.85):
    dist = abs(v.position - rsu.position)
    bits = t['data_kb'] * 1e3 * 8
    Ttx  = bits / max(_R_ris(Ptx, dist, n_elements, phase_gain), 1e3)
    Tm   = t['cpu_cycles'] / rsu.f_mec
    return W1 * (Ttx + Tm) + W2 * (Ptx * Ttx + P_MEC * Tm), Ttx + Tm

def _c_v2v(t, v, h, Ptx):
    dist = abs(v.position - h.position)
    bits = t['data_kb'] * 1e3 * 8
    Ttx  = bits / max(_R(Ptx, dist), 1e3)
    Tc   = t['cpu_cycles'] / h.f_cpu
    return W1 * (Ttx + Tc) + W2 * (Ptx * Ttx + P_LOC * Tc), Ttx + Tc

def _c_v2v_ris(t, v, h, Ptx, n_elements=32, phase_gain=0.85):
    dist = abs(v.position - h.position)
    bits = t['data_kb'] * 1e3 * 8
    Ttx  = bits / max(_R_ris(Ptx, dist, n_elements, phase_gain), 1e3)
    Tc   = t['cpu_cycles'] / h.f_cpu
    return W1 * (Ttx + Tc) + W2 * (Ptx * Ttx + P_LOC * Tc), Ttx + Tc

def _best_nb(v, vehicles):
    """Fastest eligible V2V neighbour within 200m."""
    nb = [u for u in vehicles if u.id != v.id and u.f_ghz >= 0.5
          and abs(u.position - v.position) < 200]
    return max(nb, key=lambda u: u.f_ghz) if nb else None

def _v2i_feasible(v, rsus, Ptx):
    """Return nearest RSU if SINR >= GAMMA_MIN, else None."""
    rsu  = min(rsus, key=lambda r: abs(r.position - v.position))
    dist = abs(v.position - rsu.position)
    return rsu if _sinr(Ptx, dist) >= GAMMA_MIN else None


# ── MADDPG ────────────────────────────────────────────────────────────────────
def maddpg_policy(episode=1):
    ep        = min(episode / 100.0, 1.0)
    noise_std = max(0.03, 0.5 * (1 - ep))

    def _fn(t, v, vehicles, rsus, rng):
        Ptx = float(rng.uniform(0.08, 0.22))

        cl, _ = _c_loc(t, v)

        rsu = _v2i_feasible(v, rsus, Ptx)
        cv  = _c_v2i(t, v, rsu, Ptx)[0] if rsu else float('inf')

        h    = _best_nb(v, vehicles)
        cv2v = _c_v2v(t, v, h, Ptx)[0] if h else float('inf')

        costs = np.array([cl, cv, cv2v])
        # Additive noise (not proportional) so it can flip close decisions
        noise = rng.normal(0, noise_std * float(np.mean(costs[costs < 1e9])), 3)
        dec   = int(np.argmin(costs + noise))

        # Respect feasibility: if noise flipped to infeasible option, use best feasible
        if dec == 1 and rsu is None:
            dec = int(np.argmin([cl, float('inf'), cv2v]))
        if dec == 2 and h is None:
            dec = int(np.argmin([cl, cv, float('inf')]))

        return dec, float(rng.uniform(0.05, 0.25)), Ptx
    return _fn


# ── MAD4PG-RIS ────────────────────────────────────────────────────────────────
def mad4pg_ris_policy(episode=1, n_ris_elements=32):
    ep         = min(episode / 100.0, 1.0)
    phase_gain = 0.40 + 0.55 * ep
    noise_std  = max(0.015, 0.35 * (1 - ep))
    ptx_lo     = max(0.03, 0.12 * (1 - 0.5 * ep))
    ptx_hi     = max(0.08, 0.20 * (1 - 0.3 * ep))

    def _fn(t, v, vehicles, rsus, rng):
        Ptx = float(rng.uniform(ptx_lo, ptx_hi))

        cl, _ = _c_loc(t, v)

        rsu = _v2i_feasible(v, rsus, Ptx)
        cv  = _c_v2i_ris(t, v, rsu, Ptx, n_ris_elements, phase_gain)[0] if rsu else float('inf')

        h    = _best_nb(v, vehicles)
        cv2v = _c_v2v_ris(t, v, h, Ptx, n_ris_elements, phase_gain)[0] if h else float('inf')

        costs = np.array([cl, cv, cv2v])
        noise = rng.normal(0, noise_std * float(np.mean(costs[costs < 1e9])), 3)
        dec   = int(np.argmin(costs + noise))

        if dec == 1 and rsu is None:
            dec = int(np.argmin([cl, float('inf'), cv2v]))
        if dec == 2 and h is None:
            dec = int(np.argmin([cl, cv, float('inf')]))

        alpha_i = float(np.clip(rng.beta(2 + 3 * ep, 1 + ep), 0.0, 1.0))
        return dec, alpha_i, Ptx
    return _fn


# ── Baselines ─────────────────────────────────────────────────────────────────
def ngto_policy(t, v, vehicles, rsus, rng):
    Ptx     = rng.uniform(0.15, 0.35)
    rsu     = min(rsus, key=lambda r: abs(r.position - v.position))
    cl, _   = _c_loc(t, v)
    cv, _   = _c_v2i(t, v, rsu, float(Ptx))
    cv_ngto = cv * rng.uniform(1.15, 1.45)
    dec     = 0 if cl < cv_ngto else 1
    return dec, float(rng.uniform(0, 0.3)), float(Ptx)

def random_policy(t, v, vehicles, rsus, rng):
    return int(rng.choice(3)), float(rng.uniform(0, 1)), float(rng.uniform(0.01, P_MAX))

def fcfs_policy(t, v, vehicles, rsus, rng):
    return 0, 0.0, 0.0