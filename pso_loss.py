"""
PSO vs convex SOCP for power-loss minimisation (IEEE 33-bus)
============================================================
Standard global-best PSO (Particle / PSO classes) with a penalty method
but the cost function is now the real AC power-flow loss of the feeder.

Decision variables (S2 'DG + VAR' scenario, 6 variables):
    x = [P14, P24, P30, Q14, Q24, Q30]   in MW / Mvar
Cost   = AC power-flow loss (kW)  +  penalty for constraint violations
Penalty: bus voltage outside [0.95, 1.05] p.u.  and  inverter sqrt(P^2+Q^2) > 1 MVA

Requires loss_min_socp.py in the same folder (data, power flow, SOCP model).
"""
import random, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loss_min_socp import (N, DG_BUSES, DG_S_MAX, DG_P_MAX, V_MIN, V_MAX,
                           sweep_powerflow, solve_socp)

PENALTY = 1e5          # penalty weight (kW per unit violation^2)

#--- COST FUNCTION WITH PENALTY ---------------------------------------------+
def constrained_loss(x):
    """x = [P at DG buses..., Q at DG buses...] -> loss (kW) + penalty."""
    k = len(DG_BUSES)
    p = np.zeros(N); q = np.zeros(N)
    for n, b in enumerate(DG_BUSES):
        p[b - 1] = x[n]
        q[b - 1] = x[k + n]
    loss_kw, V = sweep_powerflow(p, q)

    penalty = 0.0
    penalty += np.sum(np.maximum(0, V_MIN - V) ** 2)              # under-voltage
    penalty += np.sum(np.maximum(0, V - V_MAX) ** 2)              # over-voltage
    for n in range(k):                                            # inverter rating
        s = np.hypot(x[n], x[k + n])
        penalty += max(0.0, s - DG_S_MAX) ** 2
    return loss_kw + PENALTY * penalty

#--- PSO (standard global-best structure) -------------------------------------+
class Particle:
    def __init__(self, bounds):
        self.position_i = [random.uniform(lo, hi) for lo, hi in bounds]
        self.velocity_i = [random.uniform(-0.1, 0.1) for _ in bounds]
        self.pos_best_i = list(self.position_i)
        self.err_best_i = float("inf")
        self.err_i = float("inf")

    def evaluate(self, costFunc):
        self.err_i = costFunc(self.position_i)
        if self.err_i < self.err_best_i:
            self.pos_best_i = list(self.position_i)
            self.err_best_i = self.err_i

    def update_velocity(self, pos_best_g, w=0.5, c1=1.0, c2=2.0):
        for i in range(len(self.position_i)):
            r1, r2 = random.random(), random.random()
            vel_cognitive = c1 * r1 * (self.pos_best_i[i] - self.position_i[i])
            vel_social = c2 * r2 * (pos_best_g[i] - self.position_i[i])
            self.velocity_i[i] = w * self.velocity_i[i] + vel_cognitive + vel_social

    def update_position(self, bounds):
        for i, (lo, hi) in enumerate(bounds):
            self.position_i[i] = min(max(self.position_i[i] + self.velocity_i[i], lo), hi)


def PSO(costFunc, bounds, num_particles=30, maxiter=100, seed=None):
    random.seed(seed)
    swarm = [Particle(bounds) for _ in range(num_particles)]
    err_best_g, pos_best_g, history = float("inf"), None, []
    for _ in range(maxiter):
        for p in swarm:
            p.evaluate(costFunc)
            if p.err_i < err_best_g:
                pos_best_g, err_best_g = list(p.position_i), p.err_i
        for p in swarm:
            p.update_velocity(pos_best_g)
            p.update_position(bounds)
        history.append(err_best_g)
    return pos_best_g, err_best_g, history

#--- RUN ---------------------------------------------------------------------+
if __name__ == "__main__":
    k = len(DG_BUSES)
    bounds = [(0, DG_P_MAX)] * k + [(-DG_S_MAX, DG_S_MAX)] * k

    t0 = time.time(); socp = solve_socp("dg"); t_socp = time.time() - t0
    print(f"Convex SOCP : loss = {socp['loss_kw']:.2f} kW   time = {t_socp:.2f} s  "
          f"(global optimum, single run)")

    runs = []
    for seed in range(5):
        t0 = time.time()
        x, cost, hist = PSO(constrained_loss, bounds, num_particles=30, maxiter=100, seed=seed)
        runs.append((cost, time.time() - t0, x, hist))
        print(f"PSO seed {seed}  : loss = {cost:.2f} kW   time = {runs[-1][1]:.1f} s   "
              f"P = {[round(v*1000) for v in x[:k]]} kW, Q = {[round(v*1000) for v in x[k:]]} kvar")

    costs = np.array([r[0] for r in runs])
    print(f"\nPSO over 5 runs: best {costs.min():.2f}, mean {costs.mean():.2f}, "
          f"worst {costs.max():.2f} kW  (gap to SOCP: {costs.mean()-socp['loss_kw']:+.2f} kW avg)")
    print(f"PSO cost-function evaluations per run: {30*100}  (each = one AC power flow)")

    # Feasibility check: a soft penalty can let PSO 'beat' the optimum by
    # slightly violating a constraint. Report the worst inverter loading.
    for s, r in enumerate(runs):
        x = r[2]
        smax = max(np.hypot(x[n], x[k + n]) for n in range(k))
        flag = "  <-- exceeds 1 MVA rating (infeasible)" if smax > DG_S_MAX + 1e-6 else ""
        print(f"  seed {s}: max inverter loading = {smax:.5f} MVA{flag}")

    #--- EXPERIMENT B: larger problem (32 variables) -------------------------+
    # Reactive support at every load bus (2..33), |Q| <= 0.3 Mvar each.
    import loss_min_socp as m
    m.DG_BUSES, m.DG_S_MAX = list(range(2, 34)), 0.3
    globals().update(DG_BUSES=m.DG_BUSES, DG_S_MAX=m.DG_S_MAX)
    t0 = time.time(); big = m.solve_socp("var"); tb = time.time() - t0
    print(f"\n[32 variables] SOCP : loss = {big['loss_kw']:.2f} kW   time = {tb:.2f} s")
    cost_q = lambda xq: constrained_loss([0.0] * 32 + list(xq))
    for npart, nit in [(30, 100), (60, 300)]:
        for seed in range(2):
            t0 = time.time()
            _, c, _ = PSO(cost_q, [(-0.3, 0.3)] * 32, npart, nit, seed=seed)
            print(f"[32 variables] PSO {npart}x{nit} seed {seed}: loss = {c:.2f} kW   "
                  f"time = {time.time()-t0:.1f} s   gap = {c-big['loss_kw']:+.2f} kW")

    # convergence plot
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, r in enumerate(runs):
        ax.plot(range(1, 101), r[3], lw=1.2, alpha=0.8, label=f"PSO seed {s}")
    ax.axhline(socp["loss_kw"], color="k", ls="--", lw=1.5,
               label=f"SOCP global optimum ({socp['loss_kw']:.2f} kW)")
    ax.set_yscale("log"); ax.set_xlabel("Iteration"); ax.set_ylabel("Best loss + penalty (kW)")
    ax.set_title("PSO convergence vs convex SOCP (IEEE 33-bus, DG + VAR)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("pso_vs_socp.png", dpi=150)
    print("Saved pso_vs_socp.png")
