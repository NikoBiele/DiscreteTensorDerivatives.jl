"""
    gradient_matrix(stencils::StencilSet) -> Vector{SparseMatrixCSC}

Return the gradient of a scalar field as sparse matrices, one per spatial
direction: for a scalar field `f` sampled at the stencil points,
`gradient_matrix(stencils)[a] * f` equals `gradient(stencils, f)[:, a]`, the
derivative `∂f/∂x_a` at every point.

Each matrix is `P × P` for `P` points. Row `p` holds the weights
`a_k Δx_k` of point `p`'s neighbours in direction `a`, and minus their sum on
the diagonal, since the gradient is a sum over differences to the point itself.

Use the matrices where the field is an unknown, as in an implicit solve or a
Jacobian; `gradient` is the direct way to differentiate a known field. For the
components of a vector field kept as separate vectors, apply the matrices to
each: in 2D, with `Gx, Gy = gradient_matrix(stencils)`, the divergence of
`(u, v)` is `Gx * u + Gy * v`. `divergence_matrix` and `curl_matrix` give the
same operators as one matrix each.

# Example
```julia
points = rand(1000, 2)                   # 1000 random points in the unit square
stencils = StencilSet(points)            # neighbours and weights, once
Gx, Gy = gradient_matrix(stencils)       # ∂/∂x and ∂/∂y as sparse matrices
f = sin.(points[:, 1]) .* points[:, 2]   # a scalar field, one value per point
Gx * f ≈ gradient(stencils, f)[:, 1]     # true
```
"""
function gradient_matrix(stencils::StencilSet{T}) where {T}
    N = size(stencils.columns, 1)                    # spatial dimension
    matrices = Vector{SparseMatrixCSC{T, Int}}(undef, N)
    for a in 1:N
        matrices[a] = _stencil_matrix(stencils) do i, q, j
            offset = stencils.columns[a, j] - stencils.columns[a, i]  # Δx_k in direction a
            return stencils.weights[i][q] * offset                    # a_k Δx_k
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
points = rand(1000, 2)                   # 1000 random points in the unit square
stencils = StencilSet(points)            # neighbours and weights, once
L = laplacian_matrix(stencils)           # ∇² as a sparse matrix
f = sin.(points[:, 1]) .* points[:, 2]   # a scalar field, one value per point
L * f ≈ laplacian(stencils, f)           # true
```
"""
function laplacian_matrix(stencils::StencilSet{T}) where {T}
    return _stencil_matrix(stencils) do i, q, j
        return 2 * stencils.weights[i][q]            # 2 a_k
    end
end

"""
    divergence_matrix(stencils::StencilSet) -> SparseMatrixCSC

Return the divergence of a vector field as a sparse matrix: for a vector field
`V` sampled at the stencil points, in the `P × N` layout of `divergence`,
`divergence_matrix(stencils) * vec(V)` equals `divergence(stencils, V)`.

The matrix is `P × NP` for `P` points in `N` dimensions. It is the gradient
matrices side by side, `[G_1 G_2 … G_N]`, so its columns follow `vec(V)`: the
first component at every point, then the second, and so on.

Use the matrix where the field is an unknown, as in an implicit solve or a
Jacobian; `divergence` is the direct way to differentiate a known field. For a
matrix field, apply the matrix to each slice `V[:, :, j]`.

# Example
```julia
points = rand(1000, 2)                   # 1000 random points in the unit square
stencils = StencilSet(points)            # neighbours and weights, once
D = divergence_matrix(stencils)          # ∇· as a sparse 1000 × 2000 matrix
V = hcat(points[:, 1] .^ 2, points[:, 1] .* points[:, 2])  # (x², xy), one row per point
D * vec(V) ≈ divergence(stencils, V)     # true
```
"""
function divergence_matrix(stencils::StencilSet)
    return reduce(hcat, gradient_matrix(stencils))   # [G_1 G_2 … G_N]
end

"""
    curl_matrix(stencils::StencilSet) -> SparseMatrixCSC

Return the curl of a vector field in three dimensions as a sparse matrix: for
a vector field `V` sampled at the stencil points, in the `P × 3` layout of
`curl`, `reshape(curl_matrix(stencils) * vec(V), :, 3)` equals
`curl(stencils, V)`.

The matrix is `3P × 3P` for `P` points. Its rows and columns follow `vec(V)`,
the first component at every point, then the second, then the third, and its
blocks are the gradient matrices `G_1, G_2, G_3`:

        [  0   -G_3   G_2 ]
        [  G_3   0   -G_1 ]
        [ -G_2   G_1   0  ]

Use the matrix where the field is an unknown, as in an implicit solve or a
Jacobian; `curl` is the direct way to differentiate a known field. For a matrix
field, apply the matrix to each slice `V[:, :, j]`. Throws an `ArgumentError`
when the points are not three-dimensional.

# Example
```julia
points = rand(1000, 3)                   # 1000 random points in the unit cube
stencils = StencilSet(points)            # neighbours and weights, once
C = curl_matrix(stencils)                # ∇× as a sparse 3000 × 3000 matrix
V = hcat(points[:, 2], points[:, 3] .^ 2, points[:, 1])  # (y, z², x), one row per point
reshape(C * vec(V), :, 3) ≈ curl(stencils, V)            # true
```
"""
function curl_matrix(stencils::StencilSet{T}) where {T}
    N, npoints = size(stencils.columns)              # dimension and number of points
    N == 3 || throw(ArgumentError(
        "curl is only defined in 3 dimensions, but the points have $N"))
    G1, G2, G3 = gradient_matrix(stencils)           # ∂/∂x_1, ∂/∂x_2 and ∂/∂x_3
    Z = spzeros(T, npoints, npoints)                 # the empty diagonal blocks
    return [Z -G3 G2; G3 Z -G1; -G2 G1 Z]
end

# The sparse matrix of an operator that is a weighted sum of differences,
# Σ_k c_k (Y_k − Y_0). `entry(i, q, j)` is the weight c_k of point i's q-th
# neighbour, which is point j. That weight goes to column j of row i, and minus
# the sum of the row's weights goes to its diagonal.
function _stencil_matrix(entry, stencils::StencilSet{T}) where {T}
    npoints = size(stencils.columns, 2)              # number of points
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