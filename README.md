# DiscreteTensorDerivatives.jl

DiscreteTensorDerivatives.jl computes the gradient, divergence, curl and Laplacian of scalar, vector and tensor fields sampled at scattered points. It needs no mesh and no connectivity: each operator is a weighted sum of differences over a point's nearest neighbours, with weights computed once per point cloud. The method is second-order accurate by default, with a cheaper first-order option for small point clouds.

## Installation

Install the package from the General registry:

```julia
using Pkg                                        # Julia's package manager
Pkg.add("DiscreteTensorDerivatives")             # install the registered package
```

## Quick start

Build the stencils once for a point cloud, then apply any operator to any field sampled at those points:

```julia
using DiscreteTensorDerivatives                     # load the package

points = rand(5000, 3)                              # 5000 random points in the unit cube, one row per point
stencils = StencilSet(points)                       # find neighbours and compute weights once (second order by default)

# A vector field v(x) = (x₁x₂, sin x₃, x₁²x₃), one row per point
x, y, z = eachcol(points)                           # the three coordinates of every point
v = hcat(x .* y, sin.(z), x .^ 2 .* z)              # 5000 × 3

G = gradient(stencils, v)                           # 5000 × 3 × 3: G[p, a, j] = ∂v_j/∂x_a at point p
D = divergence(stencils, v)                         # length 5000: ∇·v at every point
C = curl(stencils, v)                               # 5000 × 3: ∇×v at every point
L = laplacian(stencils, v)                          # 5000 × 3: ∇²v, component by component
```

Every operator also accepts a point index, to evaluate at a single point:

```julia
gradient(stencils, v, 42)                           # 3 × 3 gradient at point 42 only
divergence(stencils, v, 42)                         # a single number: ∇·v at point 42
```

Because the gradient of any field is itself a field, derivatives can be chained. For example, the Hessian of a scalar field is the gradient of its gradient:

```julia
f = sin.(x) .* exp.(y)                              # a scalar field, one value per point
H = gradient(stencils, gradient(stencils, f))       # 5000 × 3 × 3: H[p, a, b] = ∂²f/∂x_a∂x_b at point p
```

## Field layout

The point index always comes first. `points` is `P × N`, with one row per point in `N` dimensions, and a field has one value per point along its first dimension:

| Field | `values` | `gradient` | `divergence` | `curl` (3D) | `laplacian` |
|---|---|---|---|---|---|
| Scalar | `P` | `P × N` | – | – | `P` |
| Vector | `P × N` | `P × N × N` | `P` | `P × N` | `P × N` |
| Matrix | `P × N × m` | `P × N × N × m` | `P × m` | `P × N × m` | `P × N × m` |

The gradient puts the derivative index right after the point index, so for a vector field `G[p, a, j]` $= \partial v_j / \partial x_a$, which is the transpose of the usual Jacobian. Divergence and curl act on the field's first index after the points, which must therefore have length `N`. The Python port [tensorderiv](https://github.com/NikoBiele/tensorderiv) uses the same layout.

## Sparse matrices

Where a field is an unknown, as in an implicit solve or the Jacobian of a nonlinear system, the operators are also available as sparse matrices, built from the same stencils:

```julia
Gx, Gy, Gz = gradient_matrix(stencils)              # ∂/∂x, ∂/∂y and ∂/∂z, each 5000 × 5000
Lm = laplacian_matrix(stencils)                     # ∇², 5000 × 5000
Dm = divergence_matrix(stencils)                    # ∇·, 5000 × 15000
Cm = curl_matrix(stencils)                          # ∇×, 15000 × 15000 (3D only)

Gx * f ≈ gradient(stencils, f)[:, 1]                # true: ∂f/∂x at every point
Lm * f ≈ laplacian(stencils, f)                     # true
Dm * vec(v) ≈ divergence(stencils, v)               # true: a vector field enters as vec(v)
reshape(Cm * vec(v), :, 3) ≈ curl(stencils, v)      # true
```

A vector field enters as `vec(v)`, which holds its first component at every point, then the second, and so on. The divergence matrix is therefore the gradient matrices side by side, and `Dm * vec(v)` equals `Gx * v[:, 1] + Gy * v[:, 2] + Gz * v[:, 3]`. For a matrix field, apply a matrix to each slice `v[:, :, j]`.

### Solving with boundary conditions

To solve a boundary value problem, give every point one row of a sparse system. An interior point gets its row of the operator matrix, and a boundary point gets a row that states its boundary condition. The example below solves a Poisson problem on a scattered point cloud, with the solution prescribed on the boundary, and compares the result with a known solution.

```julia
using DiscreteTensorDerivatives                      # stencils and sparse operator matrices
using LinearAlgebra                                  # Diagonal and norm
using SparseArrays                                   # sparse direct solver behind the backslash

# Exact solution, used to manufacture the source term and the boundary values
exact(x, y) = sin(pi * x) * exp(y)                   # u(x, y) = sin(πx) exp(y)

# Solve ∇²u = s on the unit square with u given on the boundary, and return the RMS error
function solve_poisson(n)
    coords = range(0.0, 1.0, length = n)             # n coordinates per direction, edges included
    x = vec(coords * ones(n)')                       # x of every point of an n × n grid
    y = vec(ones(n) * coords')                       # y of every point
    on_x = (x .== 0.0) .| (x .== 1.0)                # points on the left and right edges
    on_y = (y .== 0.0) .| (y .== 1.0)                # points on the bottom and top edges
    boundary = on_x .| on_y                          # all boundary points
    interior = .!boundary                            # all remaining points

    h = 1 / (n - 1)                                  # grid spacing
    shift = (h / 4) .* (2 .* rand(n^2, 2) .- 1)      # random shifts of up to h/4 in each direction
    x = x .+ interior .* shift[:, 1]                 # move the interior points in x
    y = y .+ interior .* shift[:, 2]                 # and in y, which leaves a scattered cloud
    stencils = StencilSet(hcat(x, y))                # neighbours and weights, once
    Lm = laplacian_matrix(stencils)                  # ∇² as a sparse matrix

    u_exact = exact.(x, y)                           # exact solution at every point
    A = Diagonal(Float64.(interior)) * Lm +          # interior rows: the equation ∇²u = s
        Diagonal(Float64.(boundary))                 # boundary rows: u = g
    b = interior .* ((1 - pi^2) .* u_exact) +        # interior: the source s = ∇²u_exact
        boundary .* u_exact                          # boundary: the given values g
    u = A \ b                                        # sparse direct solve
    return norm(u - u_exact) / sqrt(length(u))       # RMS error over all points
end

solve_poisson(20)                                    # RMS error on 20 × 20 points
solve_poisson(40)                                    # about four times smaller
solve_poisson(80)                                    # and four times smaller again: second order
```

The error falls by about a factor of four each time the point spacing is halved, as expected of a second-order method. A condition on a derivative can be imposed in the same way, with rows of the gradient matrices in place of the identity rows. Such rows are less robust, however. A gradient row does not involve the value at its own point, so the solution is typically less accurate than with prescribed values.

## The method

Let $\mathbf{x}_0$ be a point and $\mathbf{x}_k$ its neighbours, with offsets $\Delta\mathbf{x}_k = \mathbf{x}_k - \mathbf{x}_0$ and field differences $\Delta Y_k = Y_k - Y_0$. A Taylor expansion about $\mathbf{x}_0$ gives

$$
\Delta Y_k = \Delta\mathbf{x}_k \cdot \nabla Y + \tfrac{1}{2}\, \Delta\mathbf{x}_k^\mathsf{T} \mathbf{H}\, \Delta\mathbf{x}_k + \mathcal{O}(h^3),
$$

where $\mathbf{H}$ is the Hessian and $h$ is the stencil radius. Now choose weights $a_k$ for the neighbours so that the first two moments of the stencil satisfy

$$
\sum_k a_k\, \Delta\mathbf{x}_k = \mathbf{0}, \qquad \sum_k a_k\, \Delta\mathbf{x}_k \Delta\mathbf{x}_k^\mathsf{T} = \mathbf{I}.
$$

Multiplying the Taylor expansion by $a_k \Delta\mathbf{x}_k$ and summing leaves the gradient, because the second moment is the identity. Multiplying by $a_k$ alone and summing removes the gradient term, because the first moment vanishes, and leaves half the trace of the Hessian. This gives all four operators as one-line sums:

$$
\nabla \otimes Y \approx \sum_k a_k\, \Delta\mathbf{x}_k \otimes \Delta Y_k, \qquad
\nabla \cdot Y \approx \sum_k a_k\, \Delta\mathbf{x}_k \cdot \Delta Y_k,
$$

$$
\nabla \times Y \approx \sum_k a_k\, \Delta\mathbf{x}_k \times \Delta Y_k, \qquad
\nabla^2 Y \approx 2 \sum_k a_k\, \Delta Y_k.
$$

The same weights serve every operator and every field, whether scalar, vector or tensor.

### Computing the weights

The moment conditions are linear in the weights. Written out component by component, with $\Delta x_{k,i}$ the $i$-th component of the offset $\Delta\mathbf{x}_k$, they are

$$
\sum_k a_k\, \Delta x_{k,i} = 0, \qquad \sum_k a_k\, \Delta x_{k,i}\, \Delta x_{k,j} = \delta_{ij} \quad (i \le j),
$$

which is $N(N+3)/2$ equations in $N$ dimensions, since the second moment is symmetric. Collecting them gives a small linear system $\mathbf{A}\mathbf{a} = \mathbf{b}$ with one column per neighbour. With more neighbours than equations, the system has many solutions, and the package picks the one with minimum norm:

$$
\mathbf{a} = \arg\min_{\mathbf{a}} \|\mathbf{a}\| \quad \text{subject to} \quad \mathbf{A}\mathbf{a} = \mathbf{b}.
$$

Small weights keep the operators from amplifying rounding errors and noise in the field values. The system is solved by orthonormalizing the rows of $\mathbf{A}$ with two passes of Gram–Schmidt, after scaling the offsets by the stencil radius so that all equations are of similar size. The conditions hold exactly when there are at least $N(N+3)/2$ neighbours in general position.

### Second order

The leading error of every operator comes from the third moment of the stencil. With `order = 2` (default), the weights are also required to satisfy

$$
\sum_k a_k\, \Delta x_{k,i}\, \Delta x_{k,j}\, \Delta x_{k,l} = 0 \quad (i \le j \le l).
$$

These $N(N+1)(N+2)/6$ equations are added to the same linear system, and they make all four operators second-order accurate.

## Performance

`StencilSet` does all the expensive work, namely the neighbour search and the weights of every point, and it runs in parallel on all threads Julia was started with. Start Julia with `julia --threads=auto` to use every core, and pass `threaded = false` when calling `StencilSet` from code that is already parallel. On a 20-core desktop CPU, building second-order stencils for 100000 points in 3D takes about 0.2 seconds. The operators themselves are cheap by comparison, so one `StencilSet` can be reused for any number of fields on the same points.

## Accuracy and neighbour counts

| | Gradient, divergence, curl exact for | Laplacian exact for | Convergence | Minimum neighbours (2D / 3D) | Default `k` (2D / 3D) |
|---|---|---|---|---|---|
| `order = 1` | linear fields | quadratic fields | first order | 5 / 9 | 10 / 18 |
| `order = 2` (default) | quadratic fields | cubic fields | second order | 9 / 19 | 18 / 38 |

The default number of neighbours `k` is twice the minimum, because stencils at the minimum size are ill-conditioned. Set it explicitly with `StencilSet(points; k = 30)`, and use `minimum_neighbours(N, order)` to find the lower bound. Where a point's `k` nearest neighbours cannot meet all moment conditions, as on the faces, edges and corners of a regular grid, its stencil grows one neighbour at a time, up to `kmax` neighbours (by default `2k`). Accuracy is lower near the boundary of the point cloud, where stencils are one-sided.

The points must fill their space: points on a curve or surface, such as a plane or sphere in 3D, cannot satisfy the moment conditions even with grown stencils, and `StencilSet` throws an error naming the first point that fails.

## Acknowledgements

This method descends from a 2016 Stack Overflow answer by a user named Hans, which introduced the moment conditions and the four operators above. That answer computed the weights through the Gram matrix $\mathbf{G} = \mathbf{B}^\mathsf{T}\mathbf{B}$ of the offset matrix $\mathbf{B}$, as $\mathbf{a} = \mathbf{P}\, \big( (\mathbf{G} \circ \mathbf{G})\, \mathbf{P} \big)^+ \mathrm{diag}(\mathbf{G})$, where $\mathbf{P}$ projects onto the null space of $\mathbf{B}$. This formula gives exactly the same weights as the minimum-norm solution above, because $\mathbf{G} \circ \mathbf{G}$ carries the same information as the second-moment equations. This package solves the moment equations directly, which is simpler and faster, and adds the second-order extension.

## Declaration of AI Assistance

DiscreteTensorDerivatives.jl was developed with assistance from Claude (Anthropic). The author found the method, worked through its derivations and directed the design of the package, while Claude helped turn the early prototype into a package and contributed to parts of the code, the tests and the documentation. The author has reviewed and is responsible for all code. The package is validated by its test suite, which checks the moment conditions, exactness on polynomial fields, the convergence order and agreement with [ConvolutionInterpolations.jl](https://github.com/NikoBiele/ConvolutionInterpolations.jl), and by its Python port [tensorderiv](https://github.com/NikoBiele/tensorderiv), which is tested against it.