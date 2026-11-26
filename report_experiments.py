"""
All experiments for the loss-minimisation report:
  E1  SOCP loss minimisation, scenarios S0/S1/S2          (convex optimisation)
  E2  Newton-Raphson AC load flow validation               (Newton's method)
  E3  Exact non-convex NLP with SLSQP, multi-start         (constrained NLP)
  E4  KKT / Lagrange multipliers = marginal loss per bus   (KKT conditions)
  E5  Simplified (lossless) DistFlow quadratic program     (QP)
  E6  PSO with penalty (6 and 32 variables)                (metaheuristic)
  E7  Sustainability metrics (Alberta grid intensity)
Outputs: results.json + figures in ./fig
"""
import json, time, os, random
import numpy as np
import cvxpy as cp
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import loss_min_socp as M
from loss_min_socp import N, L, fr, to, r, x, pd, qd, children, parent_line, Z_BASE

os.makedirs("fig", exist_ok=True)
DG = [14, 24, 30]
DGi = [b - 1 for b in DG]
SMAX, PMAX, VMIN, VMAX = 1.0, 0.8, 0.95, 1.05
OUT = {}

# colour palette for the figures
C1, C2, C3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#6b6b66",
                     "axes.labelcolor": "#2b2b28", "xtick.color": "#4a4a46",
                     "ytick.color": "#4a4a46", "grid.color": "#e3e2dc", "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300})

# ----------------------------------------------------------------------------
# E1  SOCP model with named constraints (so we can read the multipliers)
# ----------------------------------------------------------------------------
def socp(mode, pd_vec=None, vmin=VMIN):
    pdv = pd if pd_vec is None else pd_vec
    P, Q, l, v = cp.Variable(L), cp.Variable(L), cp.Variable(L), cp.Variable(N)
    pg, qg = cp.Variable(N), cp.Variable(N)
    cons = [v[0] == 1, v >= vmin**2, v <= VMAX**2, l >= 0]
    for i in range(1, N):
        if mode != "base" and i in DGi:
            cons += [cp.norm(cp.hstack([pg[i], qg[i]])) <= SMAX]
            cons += [pg[i] == 0] if mode == "var" else [pg[i] >= 0, pg[i] <= PMAX]
        else:
            cons += [pg[i] == 0, qg[i] == 0]
    balP = {}
    for j in range(N):
        oP = sum(P[k] for k in children[j]) if children[j] else 0
        oQ = sum(Q[k] for k in children[j]) if children[j] else 0
        if j == 0:
            cons += [pg[0] == oP, qg[0] == oQ]
        else:
            k = parent_line[j]
            c = P[k] - r[k] * l[k] - oP == pdv[j] - pg[j]
            balP[j] = c
            cons += [c, Q[k] - x[k] * l[k] - oQ == qd[j] - qg[j]]
    for k in range(L):
        i, j = fr[k], to[k]
        cons += [v[j] == v[i] - 2 * (r[k] * P[k] + x[k] * Q[k]) + (r[k]**2 + x[k]**2) * l[k],
                 cp.norm(cp.hstack([2 * P[k], 2 * Q[k], l[k] - v[i]])) <= l[k] + v[i]]
    obj = r @ l
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time(); prob.solve(solver=cp.CLARABEL); t = time.time() - t0
    gap = np.max(np.abs(P.value**2 + Q.value**2 - l.value * v.value[fr]))
    lam = np.array([0.0] + [balP[j].dual_value for j in range(1, N)])
    return dict(loss=obj.value * 1000, V=np.sqrt(v.value), pg=pg.value, qg=qg.value,
                gap=gap, time=t, lam=lam, status=prob.status,
                P0=pg.value[0], Q0=qg.value[0],
                lbr=r * l.value * 1000, qloss=float(x @ l.value) * 1000)

# ----------------------------------------------------------------------------
# E2  Newton-Raphson AC load flow (polar, analytic Jacobian)
# ----------------------------------------------------------------------------
Y = np.zeros((N, N), dtype=complex)
for k in range(L):
    y = 1 / (r[k] + 1j * x[k]); i, j = fr[k], to[k]
    Y[i, i] += y; Y[j, j] += y; Y[i, j] -= y; Y[j, i] -= y

def newton_raphson(pinj, qinj, tol=1e-10, maxit=20):
    """pinj/qinj: generation at each bus (p.u.). Returns loss kW, |V|, iterations, mismatch history."""
    S = (pinj - pd) + 1j * (qinj - qd); S[0] = 0
    V = np.ones(N, dtype=complex)
    pq = np.arange(1, N)
    hist = []
    for it in range(maxit + 1):
        I = Y @ V
        mis = V * np.conj(I) - S
        F = np.r_[mis[pq].real, mis[pq].imag]
        hist.append(np.max(np.abs(F)))
        if hist[-1] < tol:
            break
        Vn = V / np.abs(V)
        dVm = np.diag(V) @ np.conj(Y @ np.diag(Vn)) + np.diag(np.conj(I)) @ np.diag(Vn)
        dVa = 1j * np.diag(V) @ np.conj(np.diag(I) - Y @ np.diag(V))
        J = np.block([[dVa[np.ix_(pq, pq)].real, dVm[np.ix_(pq, pq)].real],
                      [dVa[np.ix_(pq, pq)].imag, dVm[np.ix_(pq, pq)].imag]])
        dx = -np.linalg.solve(J, F)
        n = len(pq)
        Va = np.angle(V); Vm = np.abs(V)
        Va[pq] += dx[:n]; Vm[pq] += dx[n:]
        V = Vm * np.exp(1j * Va)
    Sinj = V * np.conj(Y @ V)
    loss = Sinj.sum().real * 1000
    return loss, np.abs(V), it, hist

# ----------------------------------------------------------------------------
# E3  Exact non-convex NLP (fmincon-equivalent: SciPy SLSQP), multi-start
# ----------------------------------------------------------------------------
# x = [P(L), Q(L), l(L), v(N), p(3), q(3)]
nP, nQ, nl, nv = 0, L, 2 * L, 3 * L
npg, nqg = 3 * L + N, 3 * L + N + 3
NX = 3 * L + N + 6
Aeq, beq = [], []
for j in range(1, N):
    k = parent_line[j]
    for (off, rx, dem, goff) in [(nP, r, pd, npg), (nQ, x, qd, nqg)]:
        row = np.zeros(NX); row[off + k] = 1; row[nl + k] = -rx[k]
        for c in children[j]: row[off + c] = -1
        if j in DGi: row[goff + DGi.index(j)] = 1
        Aeq.append(row); beq.append(dem[j])
for k in range(L):
    row = np.zeros(NX); i, j = fr[k], to[k]
    row[nv + j] = 1; row[nv + i] = -1; row[nP + k] = 2 * r[k]; row[nQ + k] = 2 * x[k]
    row[nl + k] = -(r[k]**2 + x[k]**2)
    Aeq.append(row); beq.append(0.0)
row = np.zeros(NX); row[nv] = 1; Aeq.append(row); beq.append(1.0)
Aeq, beq = np.array(Aeq), np.array(beq)

def nlp_eq(z):
    P, Q, l, v = z[nP:nP+L], z[nQ:nQ+L], z[nl:nl+L], z[nv:nv+N]
    return np.r_[Aeq @ z - beq, P**2 + Q**2 - l * v[fr]]
def nlp_eq_jac(z):
    P, Q, l, v = z[nP:nP+L], z[nQ:nQ+L], z[nl:nl+L], z[nv:nv+N]
    Jq = np.zeros((L, NX))
    for k in range(L):
        Jq[k, nP+k] = 2*P[k]; Jq[k, nQ+k] = 2*Q[k]; Jq[k, nl+k] = -v[fr[k]]; Jq[k, nv+fr[k]] = -l[k]
    return np.vstack([Aeq, Jq])
def nlp_ineq(z):
    p, q = z[npg:npg+3], z[nqg:nqg+3]
    return SMAX**2 - p**2 - q**2
def nlp_ineq_jac(z):
    J = np.zeros((3, NX))
    for n in range(3):
        J[n, npg+n] = -2*z[npg+n]; J[n, nqg+n] = -2*z[nqg+n]
    return J
cobj = np.zeros(NX); cobj[nl:nl+L] = r
bounds = ([(None, None)] * (2*L) + [(0, None)] * L + [(VMIN**2, VMAX**2)] * N
          + [(0, PMAX)] * 3 + [(-SMAX, SMAX)] * 3)

def solve_nlp(z0):
    t0 = time.time()
    res = minimize(lambda z: 1e3 * cobj @ z, z0, jac=lambda z: 1e3 * cobj, bounds=bounds, method="SLSQP",
                   constraints=[{"type": "eq", "fun": nlp_eq, "jac": nlp_eq_jac},
                                {"type": "ineq", "fun": nlp_ineq, "jac": nlp_ineq_jac}],
                   options={"maxiter": 1000, "ftol": 1e-12})
    feas = np.max(np.abs(nlp_eq(res.x))) < 1e-6 and np.min(nlp_ineq(res.x)) > -1e-6
    return dict(loss=res.fun, ok=bool(res.success and feas), time=time.time() - t0,
                nit=res.nit, z=res.x)

# ----------------------------------------------------------------------------
# E5  Simplified DistFlow QP (drop the loss terms, approximate l by P^2+Q^2)
# ----------------------------------------------------------------------------
def lindistflow_qp():
    P, Q, v, p, q = cp.Variable(L), cp.Variable(L), cp.Variable(N), cp.Variable(3), cp.Variable(3)
    cons = [v[0] == 1, v >= VMIN**2, v <= VMAX**2, p >= 0, p <= PMAX]
    cons += [cp.norm(cp.hstack([p[n], q[n]])) <= SMAX for n in range(3)]
    for j in range(1, N):
        k = parent_line[j]
        oP = sum(P[c] for c in children[j]) if children[j] else 0
        oQ = sum(Q[c] for c in children[j]) if children[j] else 0
        gp = p[DGi.index(j)] if j in DGi else 0
        gq = q[DGi.index(j)] if j in DGi else 0
        cons += [P[k] - oP == pd[j] - gp, Q[k] - oQ == qd[j] - gq]
    for k in range(L):
        cons += [v[to[k]] == v[fr[k]] - 2 * (r[k] * P[k] + x[k] * Q[k])]
    obj = cp.sum(cp.multiply(r, cp.square(P) + cp.square(Q)))
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time(); prob.solve(solver=cp.CLARABEL); t = time.time() - t0
    return dict(pred_loss=obj.value * 1000, p=p.value, q=q.value, time=t)

def dg_vectors(p, q):
    pv, qv = np.zeros(N), np.zeros(N)
    for n, i in enumerate(DGi): pv[i], qv[i] = p[n], q[n]
    return pv, qv

# ============================================================================
if __name__ == "__main__":
    # ---- E1 + E2 ------------------------------------------------------------
    sc = {}
    for m, vmin in [("base", 0.80), ("var", VMIN), ("dg", VMIN)]:
        s = socp(m, vmin=vmin)
        gp = s["pg"] * (np.arange(N) > 0); gq = s["qg"] * (np.arange(N) > 0)
        nr_loss, nr_V, nr_it, hist = newton_raphson(gp, gq)
        s.update(nr_loss=nr_loss, nr_V=nr_V, nr_it=nr_it, nr_hist=hist,
                 dV=np.max(np.abs(nr_V - s["V"])))
        sc[m] = s
        print(f"{m:5s} SOCP {s['loss']:8.3f} kW  NR {nr_loss:8.3f} kW  NR it {nr_it}  "
              f"Vmin {s['V'].min():.4f} (bus {np.argmin(s['V'])+1})  gap {s['gap']:.1e}  "
              f"max|dV| {s['dV']:.1e}  t {s['time']:.3f}s  P0 {s['P0']*1000:.1f} kW")
    print("NR mismatch history S0:", ["%.1e" % h for h in sc['base']['nr_hist']])
    for n, b in enumerate(DG):
        print(f"  bus {b}: S1 Q={sc['var']['qg'][b-1]*1000:.1f} kvar | "
              f"S2 P={sc['dg']['pg'][b-1]*1000:.1f} kW Q={sc['dg']['qg'][b-1]*1000:.1f} kvar")

    # ---- E4 KKT multipliers ---------------------------------------------------
    for m in ["base", "dg"]:
        lam = sc[m]["lam"]
        # finite-difference check at the weakest bus
        b = 17
        pd2 = pd.copy(); pd2[b] += 1e-3
        s2 = socp(m, pd_vec=pd2, vmin=0.80 if m == "base" else VMIN)
        fd = (s2["loss"] - sc[m]["loss"]) / 1.0      # kW per kW
        print(f"{m}: lambda bus18 = {lam[b]:+.4f}, finite diff = {fd:+.4f} kW/kW; "
              f"max lambda {np.max(np.abs(lam)):.4f} at bus {np.argmax(np.abs(lam))+1}")
    # make sure multipliers are reported as +d(loss)/d(load)
    for m in ["base", "dg"]:
        if np.mean(sc[m]["lam"][1:]) < 0: sc[m]["lam"] = -sc[m]["lam"]

    # ---- E3 non-convex NLP multistart ---------------------------------------------
    rng = np.random.default_rng(1)
    runs = []
    z0 = np.zeros(NX); z0[nv:nv+N] = 1.0                  # flat start
    starts = [("flat", z0)]
    for s in range(19):
        z = np.zeros(NX)
        z[nP:nP+L] = rng.uniform(-0.5, 0.5, L); z[nQ:nQ+L] = rng.uniform(-0.5, 0.5, L)
        z[nl:nl+L] = rng.uniform(0, 0.5, L); z[nv:nv+N] = rng.uniform(0.95, 1.05, N)
        z[npg:npg+3] = rng.uniform(0, PMAX, 3); z[nqg:nqg+3] = rng.uniform(-1, 1, 3)
        starts.append((f"rand{s}", z))
    for name, z in starts:
        res = solve_nlp(z); res["start"] = name; runs.append(res)
    ok = [u for u in runs if u["ok"]]
    losses = np.array([u["loss"] for u in ok])
    print(f"NLP SLSQP: {len(ok)}/{len(runs)} converged feasible; loss min {losses.min():.3f} "
          f"max {losses.max():.3f}; within 0.01 kW of SOCP: "
          f"{np.sum(np.abs(losses - sc['dg']['loss']) < 0.01)}; mean time {np.mean([u['time'] for u in runs]):.2f}s")
    flat = runs[0]
    print(f"  flat start: ok={flat['ok']} loss {flat['loss']:.3f} time {flat['time']:.2f}s it {flat['nit']}")

    # ---- E5 QP -----------------------------------------------------------------
    qp = lindistflow_qp()
    gp, gq = dg_vectors(qp["p"], qp["q"])
    qp_true, qp_V, _, _ = newton_raphson(gp, gq)
    print(f"QP: predicted {qp['pred_loss']:.3f} kW, true (NR) {qp_true:.3f} kW, Vmin {qp_V.min():.4f}, "
          f"time {qp['time']:.3f}s, P={np.round(qp['p']*1000,1)}, Q={np.round(qp['q']*1000,1)}")

    # ---- E6 PSO ----------------------------------------------------------------
    import pso_loss as PS
    bnds = [(0, PMAX)] * 3 + [(-SMAX, SMAX)] * 3
    pso6 = []
    for seed in range(5):
        t0 = time.time(); xb, cb, h = PS.PSO(PS.constrained_loss, bnds, 30, 100, seed=seed)
        smax = max(np.hypot(xb[n], xb[3+n]) for n in range(3))
        pso6.append(dict(loss=cb, time=time.time()-t0, hist=h, smax=smax))
    print("PSO6:", [(round(float(p['loss']), 3), round(float(p['smax']), 5)) for p in pso6],
          "mean time %.2f" % np.mean([p['time'] for p in pso6]))
    # 32-variable reactive support case
    M.DG_BUSES, M.DG_S_MAX = list(range(2, 34)), 0.3
    PS.DG_BUSES, PS.DG_S_MAX = M.DG_BUSES, 0.3
    t0 = time.time(); big = M.solve_socp("var"); tbig = time.time() - t0
    costq = lambda xq: PS.constrained_loss([0.0]*32 + list(xq))
    pso32 = []
    for npart, nit in [(30, 100), (60, 300)]:
        for seed in range(3):
            t0 = time.time(); _, cb, _ = PS.PSO(costq, [(-0.3, 0.3)]*32, npart, nit, seed=seed)
            pso32.append(dict(cfg=f"{npart}x{nit}", loss=cb, time=time.time()-t0))
    print(f"32-var SOCP {big['loss_kw']:.3f} kW ({tbig:.2f}s); PSO:",
          [(p['cfg'], round(float(p['loss']), 2), round(p['time'], 1)) for p in pso32])

    # ---- E7 sustainability ---------------------------------------------------------
    LF, EF, PRICE = 0.35, 0.335, 0.10
    sus = {}
    for m in ["var", "dg"]:
        dkw = sc["base"]["loss"] - sc[m]["loss"]
        mwh = dkw * 8760 * LF / 1000
        sus[m] = dict(dkw=dkw, pct=100*dkw/sc["base"]["loss"], mwh=mwh, tco2=mwh*EF, usd=mwh*1000*PRICE)
        print(m, {k: round(float(v), 1) for k, v in sus[m].items()})
    base_mwh = sc["base"]["loss"] * 8760 * LF / 1000
    print(f"base annual loss energy {base_mwh:.1f} MWh")

    # ---- save numbers ------------------------------------------------------------
    OUT = dict(
        scen={m: dict(loss=sc[m]["loss"], nr_loss=sc[m]["nr_loss"], nr_it=sc[m]["nr_it"],
                      vmin=float(sc[m]["V"].min()), vmin_bus=int(np.argmin(sc[m]["V"])+1),
                      gap=sc[m]["gap"], dV=sc[m]["dV"], time=sc[m]["time"],
                      P0=sc[m]["P0"]*1000, Q0=sc[m]["Q0"]*1000,
                      pg=[sc[m]["pg"][i]*1000 for i in DGi], qg=[sc[m]["qg"][i]*1000 for i in DGi])
              for m in sc},
        nr_hist=sc["base"]["nr_hist"],
        lam={m: list(sc[m]["lam"]) for m in ["base", "dg"]},
        nlp=dict(n=len(runs), ok=len(ok), lmin=float(losses.min()), lmax=float(losses.max()),
                 at_opt=int(np.sum(np.abs(losses - sc['dg']['loss']) < 0.01)),
                 tmean=float(np.mean([u['time'] for u in runs])),
                 tmax=float(np.max([u['time'] for u in runs])),
                 flat=dict(ok=flat['ok'], loss=flat['loss'], time=flat['time'], nit=int(flat['nit'])),
                 all=[dict(start=u['start'], ok=u['ok'], loss=u['loss'], time=u['time']) for u in runs]),
        qp=dict(pred=qp["pred_loss"], true=qp_true, vmin=float(qp_V.min()), time=qp["time"],
                p=list(qp["p"]*1000), q=list(qp["q"]*1000)),
        pso6=[dict(loss=p['loss'], time=p['time'], smax=p['smax']) for p in pso6],
        big=dict(socp=big['loss_kw'], time=tbig), pso32=pso32, sus=sus, base_mwh=base_mwh)
    json.dump(OUT, open("results.json", "w"), indent=1, default=float)

    # ============================ FIGURES ============================
    W1 = 3.45   # IEEE single column width (in)
    buses = np.arange(1, N + 1)

    # Fig: voltage profile
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for m, c, lab in [("base", GRAY, "S0 base"), ("var", C1, "S1 VAR support"), ("dg", C2, "S2 DG + VAR")]:
        ax.plot(buses, sc[m]["V"], color=c, lw=1.6, marker="o", ms=2.6, label=lab)
    ax.axhline(VMIN, color="#b3261e", lw=0.9, ls="--")
    ax.text(9.5, VMIN - 0.0015, "lower limit 0.95 p.u.", ha="left", va="top", fontsize=7, color="#5a5a55")
    ax.set_xlabel("Bus number"); ax.set_ylabel("Voltage magnitude (p.u.)")
    ax.set_xticks(range(1, 34, 4)); ax.set_xlim(0.5, 33.5); ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=7, ncol=1)
    fig.tight_layout(); fig.savefig("fig/fig_voltage.png"); plt.close(fig)

    # Fig: PSO convergence
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for s, p in enumerate(pso6):
        ax.plot(range(1, 101), p["hist"], color=C1, lw=1.0, alpha=0.35 + 0.13 * s,
                label="PSO (5 seeds)" if s == 0 else None)
    ax.axhline(sc["dg"]["loss"], color=C2, lw=1.6, ls="--", label=f"SOCP optimum {sc['dg']['loss']:.2f} kW")
    ax.set_yscale("log"); ax.set_yticks([20, 30, 40, 60]); ax.set_yticklabels(["20", "30", "40", "60"]); ax.minorticks_off(); ax.set_xlabel("PSO iteration"); ax.set_ylabel("Best loss + penalty (kW)")
    ax.grid(axis="y", which="both"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("fig/fig_pso.png"); plt.close(fig)

    # Fig: marginal loss (KKT multipliers)
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    w = 0.4
    ax.bar(buses[1:] - w/2, np.array(sc["base"]["lam"][1:]) * 100, width=w, color=GRAY, label="S0 base")
    ax.bar(buses[1:] + w/2, np.array(sc["dg"]["lam"][1:]) * 100, width=w, color=C2, label="S2 DG + VAR")
    ax.set_xlabel("Bus number"); ax.set_ylabel("Marginal loss (% of added load)")
    ax.set_xticks(range(2, 34, 4)); ax.set_xlim(1, 33.7); ax.grid(axis="y"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.6, 1.0))
    fig.tight_layout(); fig.savefig("fig/fig_lambda.png"); plt.close(fig)

    # Fig: one-line diagram of the IEEE 33-bus feeder
    pos = {}
    for b in range(1, 19): pos[b] = (b, 0)
    for n, b in enumerate(range(19, 23)): pos[b] = (2 + n, 1.1)
    for n, b in enumerate(range(23, 26)): pos[b] = (3 + n, -1.1)
    for n, b in enumerate(range(26, 34)): pos[b] = (6 + n, -2.2)
    fig, ax = plt.subplots(figsize=(W1, 1.75))
    for (a, b, *_ ) in M.lines:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        if y1 != y2:
            ax.plot([x1, x1, x2], [y1, y2, y2], color="#6b6b66", lw=0.9)
        else:
            ax.plot([x1, x2], [y1, y2], color="#6b6b66", lw=0.9)
    for b, (px, py) in pos.items():
        dg = b in DG
        ax.plot(px, py, "o", ms=5.2 if dg else 3.2, color=C2 if dg else "#2b2b28", zorder=3,
                mec="white", mew=0.5)
        ax.text(px, py + (0.32 if py >= 0 else -0.5), str(b), ha="center", fontsize=5.2, color="#2b2b28")
    ax.plot(pos[1][0] - 0.6, 0, marker="s", ms=6, color=C1)
    ax.text(pos[1][0] - 0.6, -0.55, "Substation", ha="center", fontsize=5.5, color="#2b2b28")
    ax.plot([], [], "o", color=C2, ms=5, label="Inverter / DG bus (14, 24, 30)")
    ax.legend(loc="upper right", fontsize=6, bbox_to_anchor=(1.0, 1.08))
    ax.set_xlim(-0.2, 18.6); ax.set_ylim(-2.9, 1.7); ax.axis("off")
    fig.tight_layout(pad=0.2); fig.savefig("fig/fig_feeder.png"); plt.close(fig)
    print("figures saved")
