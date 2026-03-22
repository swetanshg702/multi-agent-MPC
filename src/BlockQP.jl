module BlockQP
using JuMP, Clarabel, LinearAlgebra
import MathOptInterface
const MOI = MathOptInterface

export solve_block_QP

function build_block_B(A::AbstractMatrix, B::AbstractMatrix, nu::Int)
    n  = size(A, 1)
    Bl = zeros(n, nu)
    for i in 1:nu
        Bl[:, i] = A^(nu - i) * vec(B)
    end
    return Bl
end

function compute_Uref_local(A::AbstractMatrix, B::AbstractMatrix, xT::Vector{Float64}, nu::Int)
    Anu = A^nu
    Bl  = build_block_B(A, B, nu)
    d   = (I(size(A, 1)) - Anu) * xT
    return vec(pinv(Bl) * d)
end

# == Block QP solver ======================================================
# Minimises sum_k [ (z_k - xT)'Q(z_k - xT) + R*||U_k - U_ref||^2 ]
#           + (z_{Nblk+1} - xT)' * Qf * (z_{Nblk+1} - xT)
# subject to:  z_{k+1} = A^nu * z_k + B_nu * U_k
#              z_1     = z0
#              z_{Nblk+1} = xT   (terminal pin)
function solve_block_QP(z0::Vector{Float64}, xT::Vector{Float64}, Nblk::Int;
                        A::AbstractMatrix, B::AbstractMatrix,
                        Q::AbstractMatrix, R::Real, nu::Int)
    n    = size(A, 1)
    Anu  = A^nu
    Bl   = build_block_B(A, B, nu)
    Uref = compute_Uref_local(A, B, xT, nu)
    Qf   = 10 * Q

    model = Model(Clarabel.Optimizer)
    set_silent(model)

    @variable(model, U[1:nu, 1:Nblk])
    @variable(model, z[1:n,  1:Nblk+1])

    # Boundary constraints
    @constraint(model, z[:, 1]       .== z0)
    # @constraint(model, z[:, Nblk+1] .== xT)

    # Block dynamics constraints
    for k in 1:Nblk
        @constraint(model, z[:, k+1] .== Anu * z[:, k] + Bl * U[:, k])
    end

    # Stage cost
    @expression(model, total_cost, 0.0)
    for k in 1:Nblk
        for i in 1:n
            total_cost += 0.5 * (z[i, k] - xT[i]) * Q[i, i] * (z[i, k] - xT[i])
        end
        for j in 1:nu
            total_cost += 0.5 * R * (U[j, k] - Uref[j])^2
        end
    end

    # Terminal cost
    for i in 1:n
        total_cost += 0.5 * (z[i, Nblk+1] - xT[i]) * Qf[i, i] * (z[i, Nblk+1] - xT[i])
    end

    @objective(model, Min, total_cost)
    optimize!(model)

    status = termination_status(model)
    if !(status in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED, MOI.FEASIBLE_POINT))
        error("Block QP failed with status: $status")
    end

    U_sol = reshape([value(U[j, k]) for j in 1:nu,  k in 1:Nblk],     (nu, Nblk))
    z_sol = reshape([value(z[i, k]) for i in 1:n,   k in 1:Nblk+1],   (n,  Nblk+1))
    J_obj = objective_value(model)

    return (U_sol = U_sol, z_sol = z_sol, Uref = Uref, J = J_obj)
end

end # module BlockQP
