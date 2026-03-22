module QI
using LinearAlgebra

export gaussian_kernel_2d, quasi_interpolate_cost, quasi_interpolate_control_vector,
       h_fine, D, delta, x_fine, y_fine, rho

# == Grid constants ============================================================
const h_fine  = 0.1
const D       = 2.0
const delta   = 1e-4
const x_min_f = -3.0;  const x_max_f = 3.0
const y_min_f = -3.0;  const y_max_f = 3.0
const x_fine  = collect(x_min_f:h_fine:x_max_f)
const y_fine  = collect(y_min_f:h_fine:y_max_f)
const rho     = h_fine * sqrt(-D * log(delta))

# == Gaussian kernel ===========================================================
function gaussian_kernel_2d(x, y, xi, yj, D, h)
    return (1.0 / (pi * D)) * exp(-((x - xi)^2 + (y - yj)^2) / (D * h^2))
end

# == Quasi-interpolate scalar cost ==============================================
function quasi_interpolate_cost(xq, yq, x_grid, y_grid, values, D, h, rho)
    nx       = length(x_grid)
    ny       = length(y_grid)
    total_w  = 0.0
    weighted = 0.0

    for i in 1:nx
        for j in 1:ny
            dx  = xq - x_grid[i]
            dy  = yq - y_grid[j]
            if sqrt(dx^2 + dy^2) > rho
                continue
            end
            w   = gaussian_kernel_2d(xq, yq, x_grid[i], y_grid[j], D, h)
            val = values[i, j]
            if w < 1e-15 || !isfinite(val)
                continue
            end
            total_w  += w
            weighted += val * w
        end
    end

    if total_w > 1e-12
        return weighted / total_w
    end

    # Nearest finite neighbour fallback
    min_dist = Inf
    ni = 0;  nj = 0
    for i in 1:nx
        for j in 1:ny
            val = values[i, j]
            if !isfinite(val)
                continue
            end
            d = (xq - x_grid[i])^2 + (yq - y_grid[j])^2
            if d < min_dist
                min_dist = d
                ni = i;  nj = j
            end
        end
    end

    return ni != 0 ? values[ni, nj] : Inf
end

# == Quasi-interpolate control vector =======================================
function quasi_interpolate_control_vector(xq, yq, x_grid, y_grid, u0_matrix, D, h, rho)
    nx = length(x_grid)
    ny = length(y_grid)

    # Determine control dimension from first non-nothing entry
    nu = nothing
    for i in 1:nx
        for j in 1:ny
            if u0_matrix[i, j] !== nothing
                nu = length(u0_matrix[i, j])
                break
            end
        end
        nu !== nothing && break
    end
    nu === nothing && return nothing

    weighted_u   = zeros(nu)
    total_weight = 0.0

    for i in 1:nx
        for j in 1:ny
            uvec = u0_matrix[i, j]
            uvec === nothing && continue
            dx   = xq - x_grid[i]
            dy   = yq - y_grid[j]
            dist = sqrt(dx^2 + dy^2)
            dist > rho && continue
            w = gaussian_kernel_2d(xq, yq, x_grid[i], y_grid[j], D, h)
            w < 1e-15 && continue
            weighted_u   .+= w .* uvec
            total_weight  += w
        end
    end

    if total_weight > 1e-12
        return weighted_u ./ total_weight
    end

    # Nearest neighbour fallback
    min_dist = Inf
    best_u   = nothing
    for i in 1:nx
        for j in 1:ny
            uvec = u0_matrix[i, j]
            uvec === nothing && continue
            d = (xq - x_grid[i])^2 + (yq - y_grid[j])^2
            if d < min_dist
                min_dist = d
                best_u   = uvec
            end
        end
    end

    return best_u
end

end # module QI
