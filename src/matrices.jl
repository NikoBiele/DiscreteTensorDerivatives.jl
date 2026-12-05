"""
    gradient_matrix(stencils::StencilSet) -> Vector{SparseMatrixCSC}

Return the gradient of a scalar field as sparse matrices, one per spatial
direction: for a scalar field `f` sampled at the stencil points,
`gradient_matrix(stencils)[a] * f` equals `gradient(stencils, f)[a, :]`, the
derivative `∂f/∂x_a` at every point.

Each matrix is `P × P` for `P` points. Row `p` holds the weights
`a_k Δx_k` of point `p`'s neighbours in direction `a`, and minus their sum on
the diagonal, since the gradient is a sum over differences to the point itself.

Use the matrices where the field is an unknown, as in an implicit solve or a
Jacobian; `gradient` is the direct way to differentiate a known field. For a
vector field, apply the matrices to its components: in 2D, with
`Gx, Gy = gradient_matrix(stencils)`, the divergence of `(u, v)` is
`Gx * u + Gy * v`.

# Example
```julia
points = rand(2, 1000)                   # 1000 random points in the unit square
stencils = StencilSet(points)            # neighbours and weights, once
Gx, Gy = gradient_matrix(stencils)       # ∂/∂x and ∂/∂y as sparse matrices
f = [sin(p[1]) * p[2] for p in eachcol(points)]
Gx * f ≈ gradient(stencils, f)[1, :]     # true
```
"""
function gradient_matrix(stencils::StencilSet{T}) where {T}
    N = size(stencils.points, 1)                     # spatial dimension
    matrices = Vector{SparseMatrixCSC{T, Int}}(undef, N)
    for a in 1:N
        matrices[a] = _stencil_matrix(stencils) do i, q, j
            offset = stencils.points[a, j] - stencils.points[a, i]  # Δx_k in direction a
            return stencils.weights[i][q] * offset                  # a_k Δx_k
        end
    end
    return matrices
end

"""
    laplacian_matrix(stencils::StencilSet) -> SparseMatrixCSC

Return the Laplacian as a sparse matrix: for a scalar field `f` sampled at the
stencil points, `laplacian_matrix(stencils) * f` equals
`laplacian(stencils, f)`.

The matrix is `P × P` for `P` points. Row `p` holds twice the weights `a_k` of
point `p`'s neighbours, and minus their sum on the diagonal. For a vector or
tensor field, apply the matrix to each component.

Use the matrix where the field is an unknown, as in an implicit solve or a
Jacobian; `laplacian` is the direct way to differentiate a known field.

# Example
```julia
points = rand(2, 1000)                   # 1000 random points in the unit square
stencils = StencilSet(points)            # neighbours and weights, once
L = laplacian_matrix(stencils)           # ∇² as a sparse matrix
f = [sin(p[1]) * p[2] for p in eachcol(points)]
L * f ≈ laplacian(stencils, f)           # true
```
"""
function laplacian_matrix(stencils::StencilSet{T}) where {T}
    return _stencil_matrix(stencils) do i, q, j
        return 2 * stencils.weights[i][q]            # 2 a_k
    end
end

# The sparse matrix of an operator that is a weighted sum of differences,
# Σ_k c_k (Y_k − Y_0). `entry(i, q, j)` is the weight c_k of point i's q-th
# neighbour, which is point j. That weight goes to column j of row i, and minus
# the sum of the row's weights goes to its diagonal.
function _stencil_matrix(entry, stencils::StencilSet{T}) where {T}
    npoints = size(stencils.points, 2)               # number of points
    count = sum(length, stencils.neighbours) + npoints  # neighbours plus diagonals
    rows = Vector{Int}(undef, count)                 # row of every entry
    cols = Vector{Int}(undef, count)                 # column of every entry
    vals = Vector{T}(undef, count)                   # value of every entry
    n = 0                                            # entries written so far
    for i in 1:npoints
        diagonal = zero(T)                           # minus the sum of this row's weights
        for (q, j) in enumerate(stencils.neighbours[i])
            value = entry(i, q, j)
            n += 1
            rows[n] = i
            cols[n] = j
            vals[n] = value
            diagonal -= value
        end
        n += 1
        rows[n] = i
        cols[n] = i
        vals[n] = diagonal
    end
    return sparse(rows, cols, vals, npoints, npoints)
end