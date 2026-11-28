# Power Loss Minimization in Smart Grids Using Convex Optimization

Python code for minimizing the active power losses of the IEEE 33-bus distribution feeder with a
second-order cone program (SOCP) built on the branch flow (DistFlow) model. The three inverters
are at buses 14, 24 and 30.

## Requirements

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## How to run

Run these from the repository folder, in this order:

| Order | Command | Output |
|---|---|---|
| 1 | `python loss_min_socp.py` | IEEE 33-bus data and a short SOCP demo (`voltage_profile.png`) |
| 2 | `python report_experiments.py` | All experiments: SOCP, Newton–Raphson, SLSQP, QP, KKT, PSO, sustainability (`results.json`, `fig/`) |
| 3 | `python branch_balance.py` | Power balance and branch losses (`balance.json`, `fig/fig_branch.png`) |
| 4 | `python sens.py` | Sensitivity to inverter rating and load level (`sens.json`, `fig/fig_sens.png`) |
| 5 | `python fig_flow.py` | Workflow diagram (`fig/fig_flow.png`) |
| 6 | `python pso_loss.py` | Detailed PSO comparison (`pso_vs_socp.png`) |

Run step 2 before steps 3–5, because it creates the `fig` folder.

## Outputs included in this repository

The `outputs/` folder holds the files produced by running the scripts above, so the results can be checked without running anything:

- `results.json` – all numbers in Tables IV, V, VII and VIII of the report (losses, voltages, set-points, NR, SLSQP, QP, KKT, PSO, sustainability)
- `balance.json` – power balance and branch losses (Table VI)
- `sens.json` – sensitivity study
- `fig/` – the figures used in the report
- `console_output.txt` – what `python report_experiments.py` prints

Running the scripts again regenerates the same files.

## Main results

| Scenario | Loss (kW) | Min. voltage (p.u.) |
|---|---|---|
| S0 Base case | 202.68 | 0.9131 |
| S1 Reactive support only | 143.32 | 0.9500 |
| S2 Active + reactive power | 19.17 | 0.9786 |

## Files

- `loss_min_socp.py` – feeder data, SOCP model, backward/forward sweep
- `report_experiments.py` – all experiments and main figures
- `pso_loss.py` – particle swarm optimization with a penalty function
- `branch_balance.py` – power balance and branch losses
- `sens.py` – sensitivity study
- `fig_flow.py` – workflow diagram

## Data source

Feeder data: M. E. Baran and F. F. Wu, "Network reconfiguration in distribution systems for loss
reduction and load balancing," *IEEE Trans. Power Del.*, vol. 4, no. 2, pp. 1401–1407, 1989,
doi: 10.1109/61.25627.

## Author

Maria Rahman, Department of Electrical and Computer Engineering, University of Calgary
