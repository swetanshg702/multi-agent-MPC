module SystemDynamics
using LinearAlgebra

export build_block_B, compute_reachability_index, compute_Uref, apply_micro_step

function build_block_B(A::AbstractMatrix, B::AbstractMatrix, nu::Int)
    n  = size(A, 1)
    Bl = zeros(n, nu)
    for i in 1:nu
        Bl[:, i] = A^(nu - i) * vec(B)
    end
    return Bl
end

function compute_reachability_index(A::AbstractMatrix, B::AbstractMatrix,
                                    xT::Vector{Float64}; max_nu::Int = 10, tol::Float64 = 1e-10)
    n = size(A, 1)
    for nu in 1:max_nu
        Bl = build_block_B(A, B, nu)
        if rank(Bl) >= n
            Anu = A^nu
            d   = (I(n) - Anu) * xT
            if norm(Bl * (pinv(Bl) * d) - d) < tol
                return nu
            end
        end
    end
    error("No reachability index found up to nu = $max_nu")
end

function compute_Uref(A::AbstractMatrix, B::AbstractMatrix, xT::Vector{Float64}, nu::Int)
    Anu = A^nu
    Bl  = build_block_B(A, B, nu)
    d   = (I(size(A, 1)) - Anu) * xT
    return vec(pinv(Bl) * d)
end

function apply_micro_step(A::AbstractMatrix, B::AbstractMatrix, x::Vector{Float64}, u::Real)
    return A * x .+ vec(B) * u
end

end # module SystemDynamics
