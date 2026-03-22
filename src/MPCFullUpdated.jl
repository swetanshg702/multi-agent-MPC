module MPCFullUpdated
using ..QI, ..Assignment, ..BlockQP, ..SystemDynamics, ..ConstantsMulti
using LinearAlgebra, Printf, JSON, Dates

export run_mpc_multiagent

# == Module-level constants =====================================================
const A                  = ConstantsMulti.A
const B                  = ConstantsMulti.B
const Q                  = ConstantsMulti.Q
const R                  = ConstantsMulti.R_scalar
const N                  = ConstantsMulti.N
const num_agents         = ConstantsMulti.num_agents
const initials           = ConstantsMulti.initials
const terminals          = ConstantsMulti.terminals
const max_mpc_microsteps = ConstantsMulti.max_micro_steps
const eps_state_check    = 1e-6
const rho                = QI.rho

# == Grid precomputation ========================================================
function precompute_grids(nu::Int, Nblk::Int)
    println("Precomputing cost & control grids...")
    x_grid = QI.x_fine
    y_grid = QI.y_fine
    nx     = length(x_grid)
    ny     = length(y_grid)
    K      = length(terminals)

    cost_grids = Vector{Matrix{Float64}}(undef, K)
    u0_grids   = Vector{Matrix{Any}}(undef, K)

    for k in 1:K
        println("  Precompute goal $k / $K : target = $(terminals[k])")
        cost_grids[k] = fill(Inf, nx, ny)
        u0_grids[k]   = Matrix{Any}(undef, nx, ny)

        for i in 1:nx
            for j in 1:ny
                z0 = [x_grid[i]; y_grid[j]]
                try
                    sol = BlockQP.solve_block_QP(z0, terminals[k], Nblk;
                                                 A=A, B=B, Q=Q, R=R, nu=nu)
                    cost_grids[k][i, j] = sol.J
                    u0_grids[k][i, j]   = copy(sol.U_sol[:, 1])
                catch
                    cost_grids[k][i, j] = Inf
                    u0_grids[k][i, j]   = nothing
                end
            end
        end
    end

    println("Precomputation finished.")
    return cost_grids, u0_grids
end

# == Main MPC loop ==================================================================
function run_mpc_multiagent()
    nu   = SystemDynamics.compute_reachability_index(A, B, terminals[1]; max_nu = 10)
    Nblk = max(1, Int(N / nu))
    println("Reachability index nu = $nu, Nblk = $Nblk")

    cost_grids, u0_grids = precompute_grids(nu, Nblk)

    # Agent state and bookkeeping
    x_curr              = [copy(initials[i]) for i in 1:num_agents]
    accum_cost          = zeros(num_agents)
    conv_steps          = zeros(Int, num_agents)
    locked_goals        = zeros(Int, num_agents)
    taken_goals         = falses(length(terminals))
    qi_control_errors   = zeros(num_agents)
    assignments_history = Vector{Vector{Int}}()

    # ── NEW: trajectory recording ──────────────────────────────────────────────
    # traj_x1[i], traj_x2[i] : state history for agent i (one entry per micro-step)
    traj_x1 = [Float64[initials[i][1]] for i in 1:num_agents]
    traj_x2 = [Float64[initials[i][2]] for i in 1:num_agents]
    traj_t  = [Int[0]                  for i in 1:num_agents]   # micro-step index

    # ref_segments[i] : list of (t_start, t_end_placeholder, goal_index)
    # t_end is filled in when the assignment changes or sim ends
    ref_segments = [Vector{Tuple{Int,Int,Int}}() for _ in 1:num_agents]

    # last known assignment per agent (0 = not yet assigned)
    prev_assign = zeros(Int, num_agents)

    # reassignment event log
    reassignment_events = Vector{Dict{String,Any}}()

    micro_t    = 0
    block_iter = 0

    println("\nStarting MPC (block-assignment every nu micro-steps) ...")

    while micro_t < max_mpc_microsteps
        block_iter += 1
        K      = length(terminals)
        C_full = fill(Inf, num_agents, K)

        # Build QI cost matrix for all active agents
        for i in 1:num_agents
            if conv_steps[i] > 0
                continue
            end
            p_i = x_curr[i][1]
            v_i = x_curr[i][2]
            for j in 1:K
                C_full[i, j] = QI.quasi_interpolate_cost(
                    p_i, v_i, QI.x_fine, QI.y_fine,
                    cost_grids[j], QI.D, QI.h_fine, QI.rho)
            end
        end

        # Exclude goals already locked by converged agents
        for j in 1:K
            if taken_goals[j]
                C_full[:, j] .= Inf
            end
        end

        # Hungarian assignment over active agents
        active = findall(conv_steps .== 0)
        if isempty(active)
            println("All agents converged.")
            break
        end

        C_active         = C_full[active, :]
        assign_active, _ = Assignment.solve_assignment(C_active)
        assign           = zeros(Int, num_agents)
        for (r, ai) in enumerate(active)
            assign[ai] = assign_active[r]
        end
        push!(assignments_history, copy(assign))

        # ── Detect and report reassignments ────────────────────────────────────
        for i in active
            new_goal = assign[i]
            old_goal = prev_assign[i]

            if old_goal == 0
                # First assignment for this agent
                push!(ref_segments[i], (micro_t, -1, new_goal))   # -1 = open
                prev_assign[i] = new_goal

            elseif new_goal != old_goal
                # Close the previous segment
                seg = ref_segments[i][end]
                ref_segments[i][end] = (seg[1], micro_t, seg[3])

                # Open a new segment
                push!(ref_segments[i], (micro_t, -1, new_goal))
                prev_assign[i] = new_goal

                # Console report
                @printf(
                    "  *** REASSIGNMENT  Agent %d : goal %d -> goal %d  at micro-step %d (block %d)\n",
                    i, old_goal, new_goal, micro_t, block_iter
                )

                push!(reassignment_events, Dict(
                    "agent"       => i,
                    "from_goal"   => old_goal,
                    "to_goal"     => new_goal,
                    "micro_step"  => micro_t,
                    "block_iter"  => block_iter,
                    "state_x1"    => x_curr[i][1],
                    "state_x2"    => x_curr[i][2]
                ))
            end
        end

        # Compute QI control vectors and measure approximation error
        uvecs     = Vector{Union{Vector{Float64}, Nothing}}(undef, num_agents)
        uref_vecs = Vector{Union{Vector{Float64}, Nothing}}(undef, num_agents)

        for i in active
            j  = assign[i]
            p0 = x_curr[i][1]
            v0 = x_curr[i][2]

            uvec = QI.quasi_interpolate_control_vector(
                p0, v0, QI.x_fine, QI.y_fine,
                u0_grids[j], QI.D, QI.h_fine, QI.rho)

            u_computed = nothing
            try
                sol_exact  = BlockQP.solve_block_QP([p0; v0], terminals[j], Nblk;
                                                    A=A, B=B, Q=Q, R=R, nu=nu)
                u_computed = sol_exact.U_sol[:, 1]
            catch e
                @warn "Exact BlockQP failed for QI error measurement, agent $i -> goal $j: $e"
            end

            if uvec === nothing
                uvec = u_computed !== nothing ? u_computed : zeros(nu)
            end

            uvecs[i]     = uvec
            uref_vecs[i] = SystemDynamics.compute_Uref(A, B, terminals[j], nu)

            if u_computed !== nothing
                qi_control_errors[i] += norm(uvec .- u_computed)
            end
        end

        # Propagate dynamics for nu micro-steps
        for micro_step in 1:nu
            if micro_t >= max_mpc_microsteps
                break
            end
            for i in active
                if conv_steps[i] > 0
                    continue
                end
                j       = assign[i]
                uvec    = uvecs[i]
                u_apply = uvec === nothing ? 0.0 : uvec[micro_step]
                uref_j  = uref_vecs[i]

                control_cost  = R * (u_apply - uref_j[micro_step])^2
                x_curr[i]     = SystemDynamics.apply_micro_step(A, B, x_curr[i], u_apply)
                state_cost    = dot(x_curr[i] .- terminals[j], Q * (x_curr[i] .- terminals[j]))
                accum_cost[i] += 0.5 * state_cost + 0.5 * control_cost

                # Record trajectory
                push!(traj_x1[i], x_curr[i][1])
                push!(traj_x2[i], x_curr[i][2])
                push!(traj_t[i],  micro_t + 1)

                if sqrt(sum((x_curr[i] .- terminals[j]).^2)) < eps_state_check
                    conv_steps[i]   = micro_t + 1
                    locked_goals[i] = j
                    taken_goals[j]  = true
                    @printf("  Agent %d locked to goal %d at micro-step %d\n", i, j, conv_steps[i])
                end
            end
            micro_t += 1
        end

        nconv = count(conv_steps .> 0)
        @printf("Block %d (micro t ~ %d) | Converged: %d / %d\n",
                block_iter, micro_t, nconv, num_agents)

        if nconv == num_agents || micro_t >= max_mpc_microsteps
            break
        end
    end

    # Close all open ref_segments at final micro_t
    for i in 1:num_agents
        if !isempty(ref_segments[i])
            seg = ref_segments[i][end]
            if seg[2] == -1
                ref_segments[i][end] = (seg[1], micro_t, seg[3])
            end
        end
    end

    # == Final report ===========================================================================
    println("\n" * "="^120)
    println("FINAL MPC REPORT (Block-QP + QI + Hungarian)")
    println("="^120)

    # ── Reassignment summary ──────────────────────────────────────────────────
    if isempty(reassignment_events)
        println("\nNo reassignments occurred during the simulation.\n")
    else
        println("\nREASSIGNMENT SUMMARY ($(length(reassignment_events)) event(s)):")
        println("-"^80)
        println("  Agent | From Goal | To Goal | Micro-step | Block | State (x1, x2)")
        println("-"^80)
        for ev in reassignment_events
            @printf("    %d   |    %d      |    %d    |    %5d   |  %3d  |  (%.4f, %.4f)\n",
                ev["agent"], ev["from_goal"], ev["to_goal"],
                ev["micro_step"], ev["block_iter"],
                ev["state_x1"], ev["state_x2"])
        end
        println("-"^80)
    end

    println("\ni | final_goal | (p0,v0) init | (pf,vf) final | error_pos | conv_micro | J_qi_est | J_clarabel | J_accumulated | QI_u_err(sum||uqi-ucomp||)")
    println("-"^120)

    J_clarabels = Float64[]

    for i in 1:num_agents
        j = if locked_goals[i] > 0
            locked_goals[i]
        elseif length(assignments_history) > 0
            assignments_history[end][i]
        else
            1
        end

        p0         = initials[i]
        pf         = x_curr[i]
        pT         = terminals[j]
        pos_err    = sqrt(sum((pf .- pT).^2))
        conv_micro = conv_steps[i] > 0 ? conv_steps[i] : max_mpc_microsteps

        J_qi = QI.quasi_interpolate_cost(
            p0[1], p0[2], QI.x_fine, QI.y_fine,
            cost_grids[j], QI.D, QI.h_fine, QI.rho)

        J_clar = Inf
        try
            sol_exact = BlockQP.solve_block_QP(p0, pT, Nblk; A=A, B=B, Q=Q, R=R, nu=nu)
            J_clar    = sol_exact.J
        catch e
            @warn "BlockQP exact solve failed in final report, agent $i -> goal $j: $e"
        end
        push!(J_clarabels, J_clar)

        @printf("%2d | %2d | (%.3f, %.3f) | (%.6f, %.6f) | %.6e | %5d | %.6f | %.6f | %.6f | %.6f\n",
                i, j, p0[1], p0[2], pf[1], pf[2],
                pos_err, conv_micro,
                isfinite(J_qi) ? J_qi : Inf,
                J_clar, accum_cost[i], qi_control_errors[i])
    end

    # ── Serialise ref_segments (tuples -> arrays for JSON) ────────────────────
    ref_segs_json = [
        [[s[1], s[2], s[3]] for s in ref_segments[i]]
        for i in 1:num_agents
    ]

    # ── Save results ───────────────────────────────────────────────────────────
    results = Dict(
        "convergence_microstep"  => conv_steps,
        "locked_goals"           => locked_goals,
        "accum_cost"             => accum_cost,
        "final_states"           => [[x_curr[i][1], x_curr[i][2]] for i in 1:num_agents],
        "J_clarabels"            => J_clarabels,
        "timestamp"              => string(Dates.now()),
        # ── NEW fields for plotting ────────────────────────────────────────────
        "traj_t"                 => traj_t,
        "traj_x1"                => traj_x1,
        "traj_x2"                => traj_x2,
        "ref_segments"           => ref_segs_json,   # [agent][seg] = [t_start, t_end, goal_idx]
        "terminals"              => terminals,
        "initials"               => initials,
        "reassignment_events"    => reassignment_events,
        "num_agents"             => num_agents,
        "total_micro_steps"      => micro_t
    )

    open("mpc_qi_multiagent_results.json", "w") do f
        JSON.print(f, results, 4)
    end

    println("\nResults saved : mpc_qi_multiagent_results.json")
    println("Run PlotTrajectories.jl to generate trajectory_plots.html")
    return results
end

end # module MPCFullUpdated