module Assignment
using Hungarian

export solve_assignment

function solve_assignment(C::AbstractMatrix{T}) where T
    n, m = size(C)
    for i in 1:n
        if all(isinf, C[i, :]) error("Agent $i has no feasible goals") end
    end
    raw = hungarian(C)
    assign = isa(raw, Tuple) ? raw[1] : raw
    assign = collect(assign)
    if any(x->x==0, assign) && all(x->x>=0, assign) assign .+= 1 end
    if length(assign) != n || any(x->x<1 || x>m, assign) || length(unique(assign)) != n
        error("Invalid Hungarian assignment: $assign")
    end
    total_cost = sum(C[i, assign[i]] for i in 1:n)
    return assign, total_cost
end
end
