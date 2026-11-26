"""
E8  Power balance and branch-by-branch losses for scenarios S0/S1/S2.
Uses the same SOCP model as report_experiments.py.
Outputs: balance.json and fig/fig_branch.png
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import report_experiments as E
from loss_min_socp import pd, qd, L

out = {}
for m, vmin in [("base", 0.80), ("var", E.VMIN), ("dg", E.VMIN)]:
    s = E.socp(m, vmin=vmin)
    p_inv = float(np.sum(s["pg"][1:])) * 1000          # kW from the three inverters
    q_inv = float(np.sum(s["qg"][1:])) * 1000          # kvar
    p_sub, q_sub = s["P0"] * 1000, s["Q0"] * 1000      # substation import
    p_load, q_load = float(np.sum(pd)) * 1000, float(np.sum(qd)) * 1000
    out[m] = dict(p_sub=p_sub, q_sub=q_sub, p_inv=p_inv, q_inv=q_inv,
                  p_load=p_load, q_load=q_load, p_loss=s["loss"], q_loss=s["qloss"],
                  res_p=p_sub + p_inv - p_load - s["loss"],
                  res_q=q_sub + q_inv - q_load - s["qloss"],
                  lbr=list(s["lbr"]))
    print(f"{m:5s} Psub {p_sub:8.2f}  Pinv {p_inv:7.2f}  Pload {p_load:7.1f}  Ploss {s['loss']:7.2f}  "
          f"resP {out[m]['res_p']:.1e} | Qsub {q_sub:8.2f}  Qinv {q_inv:7.2f}  Qload {q_load:7.1f}  "
          f"Qloss {s['qloss']:7.2f}  resQ {out[m]['res_q']:.1e}")
    top = np.argsort(s["lbr"])[::-1][:3]
    print("      largest branch losses:", [(int(k) + 1, round(float(s['lbr'][k]), 2)) for k in top],
          " first 5 branches share:", round(float(np.sum(s['lbr'][:5]) / s['loss'] * 100), 1), "%")
json.dump(out, open("balance.json", "w"), indent=1)

# ---- figure: loss in each branch ------------------------------------------
fig, ax = plt.subplots(figsize=(3.45, 2.2))
br = np.arange(1, L + 1)
w = 0.28
for o, (m, c, lab) in zip([-w, 0, w], [("base", E.GRAY, "S0 base"), ("var", E.C1, "S1 VAR support"),
                                         ("dg", E.C2, "S2 DG + VAR")]):
    ax.bar(br + o, out[m]["lbr"], width=w, color=c, label=lab)
ax.set_xlabel("Branch number (branch k feeds bus k+1)")
ax.set_ylabel("Branch loss (kW)")
ax.set_xticks(range(1, L + 1, 3)); ax.set_xlim(0.3, L + 0.7); ax.grid(axis="y")
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig("fig/fig_branch.png"); plt.close(fig)
print("saved fig/fig_branch.png")
