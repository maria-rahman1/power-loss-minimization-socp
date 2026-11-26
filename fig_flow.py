import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7})
fig, ax = plt.subplots(figsize=(3.45, 3.3)); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")
ink="#2b2b28"; edge="#6b6b66"; acc="#2a78d6"; acc2="#eb6834"
def box(x,y,w,h,title,sub,col=edge,fill="white"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.25",fc=fill,ec=col,lw=1.1))
    ax.text(x+w/2,y+h*0.64,title,ha="center",va="center",fontsize=7.2,weight="bold",color=ink)
    ax.text(x+w/2,y+h*0.28,sub,ha="center",va="center",fontsize=6.2,color="#4a4a46")
def arrow(x1,y1,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=edge,lw=1.0,mutation_scale=8))
box(2.2,8.6,5.6,1.15,"Feeder data and limits","IEEE 33-bus, loads, inverter ratings")
box(2.2,6.85,5.6,1.15,"Exact model (non-convex NLP)","loss objective, branch flow equations")
box(2.2,5.1,5.6,1.15,"Convex SOCP relaxation","P²+Q² = ℓv  →  P²+Q² ≤ ℓv",col=acc,fill="#eaf2fc")
box(0.1,3.0,3.1,1.35,"Validation","Newton–Raphson load\nflow, relaxation gap")
box(3.45,3.0,3.1,1.35,"Benchmarks","SLSQP NLP, QP,\nKKT, PSO")
box(6.8,3.0,3.1,1.35,"Results","losses, voltages,\nset-points")
box(2.2,0.9,5.6,1.15,"Sustainability impact","MWh, t CO₂e and $ per year",col=acc2,fill="#fdeee7")
arrow(5,8.6,5,8.0); arrow(5,6.85,5,6.25)
arrow(4.0,5.1,1.65,4.35); arrow(5,5.1,5,4.35); arrow(6.0,5.1,8.35,4.35)
arrow(1.65,3.0,4.0,2.05); arrow(5,3.0,5,2.05); arrow(8.35,3.0,6.0,2.05)
fig.tight_layout(pad=0.1); fig.savefig("fig/fig_flow.png",dpi=300)
