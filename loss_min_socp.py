"""
Power Loss Minimization in a Smart Grid using Convex Optimization (SOCP)
=======================================================================
Test system : IEEE 33-bus radial distribution feeder (Baran & Wu, 1989)
Model       : Branch-flow (DistFlow) model with second-order cone relaxation
              (Farivar & Low; see also Yuan & Paolone 2020, doi:10.1016/j.epsr.2020.106414)
Solver      : CVXPY (open source). MATLAB users: same model in CVX or YALMIP.

Scenarios
  S0  Base case        - no control, all power from the substation
  S1  Volt-VAR support - inverters at 3 buses inject reactive power only
  S2  DG + VAR         - 3 distributed generators (PV/wind) inject P and Q

Each scenario is validated with an independent backward/forward sweep
AC power flow, and the SOCP relaxation gap is reported (gap ~ 0 => exact).
"""
import numpy as np
import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. DATA  (bus 1 = substation / slack bus)
# ----------------------------------------------------------------------
V_BASE_KV, S_BASE_MVA = 12.66, 1.0
Z_BASE = V_BASE_KV**2 / S_BASE_MVA                  # ohm

# from, to, R(ohm), X(ohm)
lines = [
    (1, 2, 0.0922, 0.0470), (2, 3, 0.4930, 0.2511), (3, 4, 0.3660, 0.1864),
    (4, 5, 0.3811, 0.1941), (5, 6, 0.8190, 0.7070), (6, 7, 0.1872, 0.6188),
    (7, 8, 0.7114, 0.2351), (8, 9, 1.0300, 0.7400), (9, 10, 1.0440, 0.7400),
    (10, 11, 0.1966, 0.0650), (11, 12, 0.3744, 0.1238), (12, 13, 1.4680, 1.1550),
    (13, 14, 0.5416, 0.7129), (14, 15, 0.5910, 0.5260), (15, 16, 0.7463, 0.5450),
    (16, 17, 1.2890, 1.7210), (17, 18, 0.7320, 0.5740), (2, 19, 0.1640, 0.1565),
    (19, 20, 1.5042, 1.3554), (20, 21, 0.4095, 0.4784), (21, 22, 0.7089, 0.9373),
    (3, 23, 0.4512, 0.3083), (23, 24, 0.8980, 0.7091), (24, 25, 0.8960, 0.7011),
    (6, 26, 0.2030, 0.1034), (26, 27, 0.2842, 0.1447), (27, 28, 1.0590, 0.9337),
    (28, 29, 0.8042, 0.7006), (29, 30, 0.5075, 0.2585), (30, 31, 0.9744, 0.9630),
    (31, 32, 0.3105, 0.3619), (32, 33, 0.3410, 0.5302),
]
# bus: (P kW, Q kvar)
loads = {
    2: (100, 60), 3: (90, 40), 4: (120, 80), 5: (60, 30), 6: (60, 20),
    7: (200, 100), 8: (200, 100), 9: (60, 20), 10: (60, 20), 11: (45, 30),
    12: (60, 35), 13: (60, 35), 14: (120, 80), 15: (60, 10), 16: (60, 20),
    17: (60, 20), 18: (90, 40), 19: (90, 40), 20: (90, 40), 21: (90, 40),
    22: (90, 40), 23: (90, 50), 24: (420, 200), 25: (420, 200), 26: (60, 25),
    27: (60, 25), 28: (60, 20), 29: (120, 70), 30: (200, 600), 31: (150, 70),
    32: (210, 100), 33: (60, 40),
}

N = 33
L = len(lines)
fr = np.array([l[0] - 1 for l in lines])           # 0-indexed
to = np.array([l[1] - 1 for l in lines])
r = np.array([l[2] for l in lines]) / Z_BASE       # p.u.
x = np.array([l[3] for l in lines]) / Z_BASE
pd = np.zeros(N); qd = np.zeros(N)
for b, (p, q) in loads.items():
    pd[b - 1] = p / 1000 / S_BASE_MVA
    qd[b - 1] = q / 1000 / S_BASE_MVA

V_MIN, V_MAX = 0.95, 1.05
DG_BUSES = [14, 24, 30]          # candidate inverter / DG locations (1-indexed)
DG_S_MAX = 1.0                   # MVA rating of each inverter
DG_P_MAX = 0.8                   # MW available (e.g. PV at this hour)

# line index lookup: the line feeding bus j (radial => unique)
parent_line = {to[k]: k for k in range(L)}
children = {i: [k for k in range(L) if fr[k] == i] for i in range(N)}


# ----------------------------------------------------------------------
# 2. CONVEX MODEL  (SOCP relaxation of DistFlow)
# ----------------------------------------------------------------------
def solve_socp(mode):
    """mode: 'base' | 'var' | 'dg'"""
    P = cp.Variable(L)            # sending-end active flow on line ij
    Q = cp.Variable(L)            # sending-end reactive flow
    l = cp.Variable(L)            # squared current |I_ij|^2
    v = cp.Variable(N)            # squared voltage |V_i|^2
    pg = cp.Variable(N)           # generation injection at each bus
    qg = cp.Variable(N)

    # The uncontrolled feeder already violates 0.95 p.u. (it sags to ~0.91),
    # so the base case is solved as a plain power flow without the lower limit.
    vmin = 0.80 if mode == "base" else V_MIN
    cons = [v[0] == 1.0,                                # slack bus at 1.0 p.u.
            v >= vmin**2, v <= V_MAX**2, l >= 0]

    # generation limits
    dg = [b - 1 for b in DG_BUSES]
    for i in range(N):
        if i == 0:
            continue                                    # substation is free
        if mode != "base" and i in dg:
            cons += [cp.norm(cp.hstack([pg[i], qg[i]])) <= DG_S_MAX]
            if mode == "var":
                cons += [pg[i] == 0]
            else:
                cons += [pg[i] >= 0, pg[i] <= DG_P_MAX]
        else:
            cons += [pg[i] == 0, qg[i] == 0]

    # power balance at every bus j
    for j in range(N):
        out_P = sum(P[k] for k in children[j]) if children[j] else 0
        out_Q = sum(Q[k] for k in children[j]) if children[j] else 0
        if j == 0:
            cons += [pg[0] == out_P, qg[0] == out_Q]   # substation supplies feeder
        else:
            k = parent_line[j]
            cons += [P[k] - r[k] * l[k] - out_P == pd[j] - pg[j],
                     Q[k] - x[k] * l[k] - out_Q == qd[j] - qg[j]]

    # voltage drop along each line + relaxed current definition
    for k in range(L):
        i, j = fr[k], to[k]
        cons += [v[j] == v[i] - 2 * (r[k] * P[k] + x[k] * Q[k])
                 + (r[k]**2 + x[k]**2) * l[k]]
        # P^2 + Q^2 <= l * v_i   (the convex relaxation of '==')
        cons += [cp.norm(cp.hstack([2 * P[k], 2 * Q[k], l[k] - v[i]])) <= l[k] + v[i]]

    loss = r @ l                                         # total I^2R loss (p.u.)
    prob = cp.Problem(cp.Minimize(loss), cons)
    prob.solve(solver=cp.CLARABEL)

    gap = np.max(np.abs(P.value**2 + Q.value**2 - l.value * v.value[fr]))
    return dict(status=prob.status, loss_kw=loss.value * 1000 * S_BASE_MVA,
                V=np.sqrt(v.value), pg=pg.value, qg=qg.value, gap=gap)


# ----------------------------------------------------------------------
# 3. INDEPENDENT CHECK: backward/forward sweep AC power flow
# ----------------------------------------------------------------------
def sweep_powerflow(pinj_extra=None, qinj_extra=None, tol=1e-10, it=200):
    """Exact (nonconvex) AC power flow for given DG injections."""
    s = (pd + 1j * qd).astype(complex)
    if pinj_extra is not None:
        s = s - (pinj_extra + 1j * qinj_extra)
    s[0] = 0
    z = r + 1j * x
    V = np.ones(N, dtype=complex)
    order = list(range(L))                       # lines listed parent-before-child
    for _ in range(it):
        I_load = np.conj(s / V)
        I_line = np.zeros(L, dtype=complex)
        for k in reversed(order):                # backward: accumulate currents
            I_line[k] = I_load[to[k]] + sum(I_line[c] for c in children[to[k]])
        V_new = V.copy()
        for k in order:                          # forward: voltage drops
            V_new[to[k]] = V_new[fr[k]] - z[k] * I_line[k]
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new; break
        V = V_new
    loss = np.sum(r * np.abs(I_line)**2) * 1000 * S_BASE_MVA
    return loss, np.abs(V)


# ----------------------------------------------------------------------
# 4. RUN SCENARIOS
# ----------------------------------------------------------------------
if __name__ == "__main__":
    names = {"base": "S0 Base case", "var": "S1 Volt-VAR support", "dg": "S2 DG + VAR"}
    res = {}
    print(f"{'Scenario':22s} {'SOCP loss':>10s} {'AC-PF loss':>11s} "
          f"{'Vmin':>7s} {'Relax. gap':>11s}")
    for m in ["base", "var", "dg"]:
        out = solve_socp(m)
        pf_loss, Vpf = sweep_powerflow(out["pg"] * (np.arange(N) > 0),
                                       out["qg"] * (np.arange(N) > 0))
        out["pf_loss"], out["Vpf"] = pf_loss, Vpf
        res[m] = out
        print(f"{names[m]:22s} {out['loss_kw']:8.2f}kW {pf_loss:9.2f}kW "
              f"{out['V'].min():7.4f} {out['gap']:11.2e}")

    # DG set-points
    print("\nOptimal inverter set-points (S2):")
    for b in DG_BUSES:
        print(f"  bus {b:2d}: P = {res['dg']['pg'][b-1]*1000:7.1f} kW, "
              f"Q = {res['dg']['qg'][b-1]*1000:7.1f} kvar")

    # ------------------------------------------------------------------
    # 5. SUSTAINABILITY METRICS (assumptions stated in Table III of the report)
    # ------------------------------------------------------------------
    LOSS_FACTOR = 0.35      # ratio avg-loss / peak-loss over a year (typical 0.2-0.4)
    EF = 0.335              # kg CO2e per kWh, Alberta 2024 (ref [17] in the report)
    PRICE = 0.10            # $/kWh
    base = res["base"]["loss_kw"]
    print("\nAnnual impact vs base (loss factor %.2f):" % LOSS_FACTOR)
    for m in ["var", "dg"]:
        d_kw = base - res[m]["loss_kw"]
        mwh = d_kw * 8760 * LOSS_FACTOR / 1000
        print(f"  {names[m]:22s} loss cut {d_kw:6.1f} kW ({100*d_kw/base:4.1f}%) "
              f"-> {mwh:6.1f} MWh/yr, {mwh*EF:6.1f} t CO2/yr, ${mwh*1000*PRICE:,.0f}/yr")

    # ------------------------------------------------------------------
    # 6. PLOT voltage profile
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    buses = np.arange(1, N + 1)
    styles = {"base": ("#888888", "o"), "var": ("#1f77b4", "s"), "dg": ("#2ca02c", "^")}
    for m in ["base", "var", "dg"]:
        c, mk = styles[m]
        ax.plot(buses, res[m]["V"], color=c, marker=mk, ms=4, lw=1.5,
                label=f"{names[m]} ({res[m]['loss_kw']:.1f} kW loss)")
    ax.axhline(V_MIN, color="#d62728", ls="--", lw=1)
    ax.text(33, V_MIN + 0.002, "Vmin = 0.95 p.u.", color="#d62728", ha="right", fontsize=8)
    ax.set_xlabel("Bus number"); ax.set_ylabel("Voltage magnitude (p.u.)")
    ax.set_title("IEEE 33-bus: voltage profile after SOCP loss minimisation")
    ax.set_xticks(range(1, 34, 2)); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig("voltage_profile.png", dpi=150)
    print("\nSaved voltage_profile.png")
