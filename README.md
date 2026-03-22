# QI-Driven Multi-Agent MPC

A Julia implementation of a multi-agent Model Predictive Control (MPC) system where agents are assigned goals optimally using the Hungarian algorithm, with control inputs approximated efficiently via quasi-interpolation (QI) over a precomputed grid.

The system controls 5 agents in a discrete 1D double-integrator (position + velocity) setting, driving each agent to a unique target state while minimising a quadratic cost.

## How it works

Before the MPC loop starts, the system solves a Block QP (via Clarabel) for every point on a fine 2D state grid, for each goal. This gives a precomputed cost surface and initial control vector at each grid point. During the MPC loop, instead of solving a fresh QP at every step, control inputs and costs are recovered cheaply by Gaussian kernel quasi-interpolation over those precomputed grids.

At each block iteration, the Hungarian algorithm assigns agents to goals by minimising total QI-estimated cost — this means assignments can change dynamically if it becomes more efficient to swap goals mid-run (reassignments are logged). Each agent then propagates forward for `ν` micro-steps using the interpolated control before the next assignment round.

## Project structure

```
.
├── Startup.jl              # Entry point — run this
└── src/
    ├── ConstantsMulti.jl   # System matrices, agent initial/terminal conditions
    ├── SystemDynamics.jl   # Discrete dynamics, reachability index, Uref
    ├── BlockQP.jl          # Block QP formulation and Clarabel solver
    ├── QI.jl               # Gaussian quasi-interpolation (cost + control)
    ├── Assignment.jl       # Hungarian assignment wrapper
    ├── MPCFullUpdated.jl   # Main MPC loop, grid precomputation, result saving
    └── PlotTrajectories.jl # HTML trajectory visualiser (reads JSON output)
```

## Getting started

**Install dependencies** (first time only):

```julia
using Pkg
Pkg.add(["JuMP", "Clarabel", "Hungarian", "JSON"])
```

**Run the simulation:**

```bash
julia Startup.jl
```

This will:
1. Precompute cost and control grids for all agents and goals
2. Run the MPC loop until all agents converge or the step limit is hit
3. Save results to `mpc_qi_multiagent_results.json`
4. Generate `trajectory_plots.html` with interactive Plotly charts

Open `trajectory_plots.html` in a browser to view position and velocity trajectories for each agent, including any reassignment events.

## Configuration

Edit `src/ConstantsMulti.jl` to change:

| Parameter | Description |
|---|---|
| `num_agents` | Number of agents |
| `initials` | Initial states `[position, velocity]` per agent |
| `terminals` | Goal states per agent |
| `N` | MPC horizon |
| `max_micro_steps` | Simulation step limit |
| `Q`, `R_scalar` | State and control cost weights |

## Output

- **`mpc_qi_multiagent_results.json`** — full simulation results including trajectories, costs, convergence times, and reassignment events
- **`trajectory_plots.html`** — interactive report showing position/velocity plots for each agent with goal references and reassignment markers

## Dependencies

- [JuMP.jl](https://jump.dev/) + [Clarabel.jl](https://github.com/oxfordcontrol/Clarabel.jl) — QP solver
- [Hungarian.jl](https://github.com/Gnimuc/Hungarian.jl) — optimal assignment
- [JSON.jl](https://github.com/JuliaIO/JSON.jl) — result serialisation
- [Plotly](https://plotly.com/javascript/) (CDN, no install needed) — trajectory visualisation
