module ConstantsMulti
using LinearAlgebra

export A, B, Q, R_scalar, N, max_micro_steps, num_agents, initials, terminals

const A = [1.0 0.1; 0.0 1.0]
const B = reshape([0.005, 0.1], (2,1))

const Q = Diagonal([1.0, 1.0]) |> Matrix
const R_scalar = 1.0
const N = 20
const max_micro_steps = 200
const num_agents = 5
const terminals = [[0.0; 0.0], [-1.0; 0.0], [1.0; 0.0], [-1.5; 0.0], [0.5; 0.0]]
const initials = [[1.2; 1.0], [0.5; 1.5], [0.8; 0.0], [-0.2; 0.5], [0.75; 0.0]]
end