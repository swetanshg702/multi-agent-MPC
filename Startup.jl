pushfirst!(LOAD_PATH, "src")
include("src/QI.jl")
include("src/Assignment.jl")
include("src/BlockQP.jl")
include("src/SystemDynamics.jl")
include("src/ConstantsMulti.jl")
include("src/MPCFullUpdated.jl")

using .MPCFullUpdated
MPCFullUpdated.run_mpc_multiagent()

# Generate trajectory HTML plot (reads mpc_qi_multiagent_results.json)
include("src/PlotTrajectories.jl")
