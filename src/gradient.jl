"""
    gradient(stencils::StencilSet, values::AbstractArray) -> Array
    gradient(stencils::StencilSet, values::AbstractArray, i::Integer) -> Array

Estimate the gradient `∇⊗Y = Σ_k a_k Δx_k ⊗ ΔY_k` of a scalar, vector or
tensor field `Y` sampled at the stencil points.

`values` holds one field value per point along its first dimension, so it is
a length-`P` vector for a scalar field, a `P × n` matrix for a vector
field, a `P × n × m` array for a matrix field, and so on.

The result puts the point index first and the derivative index right after
it. For a field with values of size `(dims...)`, it has size `(P, N, dims...)`,
with `result[p, a, j...] = ∂Y_j/∂x_a` at point `p`. For a vector field this is
the transpose of the usual Jacobian. The three-argument method returns the
gradient at point `i` alone, with size `(N, dims...)`.

The estimate is exact for linear fields with `order = 1` stencils, and also
for quadratic fields with `order = 2` stencils. For smooth fields, it
converges at first and second order in the stencil size, respectively.
"""
function gradient(stencils::StencilSet, values::AbstractArray{<:Real})
    N, npoints = size(stencils.columns)              # dimension and number of points
    fieldsize = _fieldsize(values, npoints)          # size of the field value at one point
    V = reshape(values, npoints, :)                  # one row per point, components flattened
    R = float(promote_type(eltype(stencils.columns), eltype(values)))  # result element type
    result = Array{R}(undef, npoints, N, size(V, 2))
    for i in 1:npoints
        result[i, :, :] = _gradient_flat(stencils, V, i)
    end
    return reshape(result, npoints, N, fieldsize...)  # restore the field's own dimensions
end

function gradient(stencils::StencilSet, values::AbstractArray{<:Real}, i::Integer)
    N, npoints = size(stencils.columns)              # dimension and number of points
    fieldsize = _fieldsize(values, npoints)          # size of the field value at one point
    V = reshape(values, npoints, :)                  # one row per point, components flattened
    return reshape(_gradient_flat(stencils, V, i), N, fieldsize...)
end

# Size of one point's field value, after checking that the first dimension counts the points
function _fieldsize(values::AbstractArray, npoints::Integer)
    size(values, 1) == npoints || throw(DimensionMismatch(
        "the first dimension of values has length $(size(values, 1)), " *
        "but there are $npoints points"))
    return size(values)[2:end]
end

# Σ_k a_k Δx_k ΔY_kᵀ at point i, for flattened field values V (points × components)
function _gradient_flat(stencils::StencilSet, V::AbstractMatrix, i::Integer)
    nbrs = stencils.neighbours[i]                             # neighbour indices of point i
    dX = stencils.columns[:, nbrs] .- stencils.columns[:, i]  # offsets Δx_k, N × k
    dY = V[nbrs, :] .- V[i:i, :]                              # value differences ΔY_k, k × components
    return dX * (stencils.weights[i] .* dY)                   # N × components
end