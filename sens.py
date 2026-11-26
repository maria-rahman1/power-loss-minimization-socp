import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import report_experiments as E
ratings = [0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2]
out = {"ratings": ratings, "var": [], "dg": []}
for s in ratings:
    E.SMAX, E.PMAX = s, 0.8*s
    for m in ["var","dg"]:
        try:
            res = E.socp(m); out[m].append(res["loss"] if res["status"]=="optimal" else None)
        except Exception:
            out[m].append(None)
E.SMAX, E.PMAX = 1.0, 0.8
# load level sweep at rating 1 MVA
pd0, qd0 = E.pd.copy(), E.qd.copy()
out["levels"]=[0.5,0.75,1.0]; out["lv_base"]=[]; out["lv_dg"]=[]
import loss_min_socp as M
for k in out["levels"]:
    E.pd[:] = pd0*k; E.qd[:] = qd0*k
    out["lv_base"].append(E.socp("base", vmin=0.8)["loss"]); out["lv_dg"].append(E.socp("dg")["loss"])
E.pd[:]=pd0; E.qd[:]=qd0
print(json.dumps(out, indent=0))
json.dump(out, open("sens.json","w"))
C1, C2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#6b6b66","grid.color":"#e3e2dc","legend.frameon":False})
fig, ax = plt.subplots(figsize=(3.45,2.2))
ax.axhline(out["lv_base"][-1], color="#8a8a85", lw=1.0, ls="--")
ax.text(1.2, out["lv_base"][-1]-6, "S0 base 202.7 kW", ha="right", va="top", fontsize=7, color="#5a5a55")
rv=[r for r,v in zip(ratings,out["var"]) if v is not None]; vv=[v for v in out["var"] if v is not None]
rd=[r for r,v in zip(ratings,out["dg"]) if v is not None]; vd=[v for v in out["dg"] if v is not None]
ax.plot(rv, vv, color=C1, lw=1.6, marker="o", ms=3.5, label="S1 VAR support")
ax.plot(rd, vd, color=C2, lw=1.6, marker="o", ms=3.5, label="S2 DG + VAR")
ax.set_xlabel("Inverter rating per bus (MVA)"); ax.set_ylabel("Minimum loss (kW)")
ax.set_ylim(0, 215); ax.grid(axis="y"); ax.legend(fontsize=7, loc="center right")
fig.tight_layout(); fig.savefig("fig/fig_sens.png", dpi=300)
