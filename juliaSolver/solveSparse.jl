using SparseArrays, MatrixMarket
using IterativeSolvers
using LinearAlgebra

# args: prefix, lhs_path, rhs_path, result_path
prefix = ARGS[1]
lhs_path = ARGS[2]
rhs_path = ARGS[3]
result_path = ARGS[4]

println(prefix, "--", "Reading LHS:", lhs_path)
A = MatrixMarket.mmread(lhs_path)
println(prefix, "--", "LHS shape:", size(A))

println(prefix, "--", "Reading RHS:", rhs_path)
b = MatrixMarket.mmread(rhs_path)
println(prefix, "--", "RHS shape:", size(b))

println(prefix, "--", "Starting solve.")
x, history = gmres(A, b, abstol=1e-6, log=true, maxiter=1000,reltol=1e-12)
println(prefix, "--", "Result shape:", size(x))
println(prefix, "--", "Error norm:", norm(A*x-b))

println(prefix, "--", "Converting to matrix.")
# We need 'x' to be a matrix with exactly the same shape as the original RHS.
x = sparse(x)
x_mat = spzeros(size(b)...)
x_mat[:, 1] = x
println(prefix, "--", "Result shape:", size(x_mat))
#println(prefix, "--", "Result shape:", size(x))

println(prefix, "--", "Writing result:", result_path)
MatrixMarket.mmwrite(result_path, x_mat)
