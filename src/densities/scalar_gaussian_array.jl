export ScalarGaussianArray

using Distributions: ArrayLikeVariate, ContinuousDistribution, Normal
using StatsFuns: log2π

"""
    ScalarGaussianArray(ξ, λ)
    ScalarGaussianArray(; weightedmean, precision)
    ScalarGaussianArray(; mean, var)
    ScalarGaussianArray(dists::AbstractArray{<:Normal, N})

An `N`-dimensional array of independent univariate Gaussian distributions stored in canonical
natural parameters `(ξ, λ)`, where each coordinate `I` corresponds to a 1D Gaussian with
weighted mean `ξ[I] = μ[I] * λ[I]` and precision `λ[I] = 1 / v[I]`.

Storing two contiguous numeric arrays `(ξ, λ)` rather than an array of scalar distributions or a
flattened multivariate normal:
- preserves the tensor shape `(d₁, …, dₙ)` across message-passing edges;
- enforces per-coordinate diagonal factorization at the type level (preventing accidental
  promotion to dense `M × M` covariances);
- naturally supports improper zero-precision `(0, 0)` entries under [`ClosedProd`](@ref)
  (`ξ₁ .+ ξ₂`, `λ₁ .+ λ₂`);
- preserves generic `AbstractArray` storage types for vectorized BLAS/XLA execution.

Indexing `d[I...]` returns a `Distributions.Normal` for strictly positive precision entries.

# Examples

```jldoctest
julia> d1 = ScalarGaussianArray(mean = [1.0, -2.0], var = [0.5, 2.0]);

julia> d2 = ScalarGaussianArray(weightedmean = [0.0, 1.0], precision = [0.0, 0.5]);

julia> p = prod(ClosedProd(), d1, d2);

julia> mean(p)
2-element Vector{Float64}:
 1.0
 0.0

julia> var(p)
2-element Vector{Float64}:
 0.5
 1.0
```
"""
struct ScalarGaussianArray{N, T <: Real, A <: AbstractArray{T, N}} <:
    ContinuousDistribution{ArrayLikeVariate{N}}
    ξ::A
    λ::A

    function ScalarGaussianArray{N, T, A}(
            ξ::A, λ::A
        ) where {N, T <: Real, A <: AbstractArray{T, N}}
        size(ξ) == size(λ) || throw(
            DimensionMismatch(
                "ScalarGaussianArray expects `ξ` and `λ` of equal size; got $(size(ξ)) and $(size(λ))"
            ),
        )
        return new{N, T, A}(ξ, λ)
    end
end

function ScalarGaussianArray(
        ξ::A, λ::A
    ) where {N, T <: AbstractFloat, A <: AbstractArray{T, N}}
    return ScalarGaussianArray{N, T, A}(ξ, λ)
end

function ScalarGaussianArray(
        ξ::AbstractArray{T1, N}, λ::AbstractArray{T2, N}
    ) where {N, T1 <: Real, T2 <: Real}
    size(ξ) == size(λ) || throw(
        DimensionMismatch(
            "ScalarGaussianArray expects `ξ` and `λ` of equal size; got $(size(ξ)) and $(size(λ))"
        ),
    )
    T = float(promote_type(T1, T2))
    ξc = convert(AbstractArray{T, N}, ξ)
    λc = convert(AbstractArray{T, N}, λ)
    if typeof(ξc) === typeof(λc)
        return ScalarGaussianArray{N, T, typeof(ξc)}(ξc, λc)
    end
    ξa = Array{T, N}(ξc)
    λa = Array{T, N}(λc)
    return ScalarGaussianArray{N, T, Array{T, N}}(ξa, λa)
end

function _scalar_gaussian_array_mv(
        μ::AbstractArray{T1, N}, v::AbstractArray{T2, N}
    ) where {N, T1 <: Real, T2 <: Real}
    size(μ) == size(v) || throw(
        DimensionMismatch(
            "ScalarGaussianArray expects `mean` and `var` of equal size; got $(size(μ)) and $(size(v))"
        ),
    )
    all(>(zero(T2)), v) || throw(
        DomainError(minimum(v), "ScalarGaussianArray variance must be strictly positive")
    )
    T = float(promote_type(T1, T2))
    λ = inv.(convert(AbstractArray{T, N}, v))
    ξ = convert(AbstractArray{T, N}, μ) .* λ
    return ScalarGaussianArray(ξ, λ)
end

function ScalarGaussianArray(dists::AbstractArray{<:Normal, N}) where {N}
    isempty(dists) && throw(
        ArgumentError("ScalarGaussianArray cannot be constructed from an empty array")
    )
    T = float(promote_type(map(d -> promote_type(typeof(mean(d)), typeof(std(d))), dists)...))
    ξ = Array{T, N}(undef, size(dists))
    λ = Array{T, N}(undef, size(dists))
    @inbounds for i in eachindex(dists)
        d = dists[i]
        λi = inv(abs2(convert(T, std(d))))
        λ[i] = λi
        ξ[i] = convert(T, mean(d)) * λi
    end
    return ScalarGaussianArray{N, T, Array{T, N}}(ξ, λ)
end

function ScalarGaussianArray(;
        mean = nothing,
        var = nothing,
        weightedmean = nothing,
        precision = nothing,
    )
    has_mv = !isnothing(mean) || !isnothing(var)
    has_wmp = !isnothing(weightedmean) || !isnothing(precision)
    if has_mv && !has_wmp
        (!isnothing(mean) && !isnothing(var)) || throw(
            ArgumentError("ScalarGaussianArray requires both `mean` and `var`")
        )
        return _scalar_gaussian_array_mv(mean, var)
    elseif has_wmp && !has_mv
        (!isnothing(weightedmean) && !isnothing(precision)) || throw(
            ArgumentError(
                "ScalarGaussianArray requires both `weightedmean` and `precision`"
            )
        )
        return ScalarGaussianArray(weightedmean, precision)
    else
        throw(
            ArgumentError(
                "ScalarGaussianArray expects either `(; mean, var)` or `(; weightedmean, precision)`"
            ),
        )
    end
end

# Shape, indexing, equality

Base.size(d::ScalarGaussianArray) = size(d.ξ)
Base.size(d::ScalarGaussianArray, dim::Integer) = size(d.ξ, dim)
Base.length(d::ScalarGaussianArray) = length(d.ξ)
Base.ndims(::ScalarGaussianArray{N}) where {N} = N
Base.eltype(::ScalarGaussianArray{N, T}) where {N, T} = T

function Base.getindex(d::ScalarGaussianArray, I...)
    ξi = d.ξ[I...]
    λi = d.λ[I...]
    λi > zero(λi) || throw(
        DomainError(
            λi, "ScalarGaussianArray coordinate precision must be positive to construct `Normal`"
        ),
    )
    return Normal(ξi / λi, inv(sqrt(λi)))
end

function Base.:(==)(a::ScalarGaussianArray, b::ScalarGaussianArray)
    return (a.ξ == b.ξ) && (a.λ == b.λ)
end

function Base.isapprox(a::ScalarGaussianArray, b::ScalarGaussianArray; kwargs...)
    return size(a) == size(b) &&
        isapprox(a.ξ, b.ξ; kwargs...) &&
        isapprox(a.λ, b.λ; kwargs...)
end

# Canonical & moment accessors

BayesBase.params(d::ScalarGaussianArray) = (d.ξ, d.λ)
BayesBase.weightedmean(d::ScalarGaussianArray) = d.ξ
Base.precision(d::ScalarGaussianArray) = d.λ
BayesBase.weightedmean_precision(d::ScalarGaussianArray) = (d.ξ, d.λ)

function BayesBase.mean(d::ScalarGaussianArray{N, T}) where {N, T}
    return ifelse.(iszero.(d.λ), zero(T), d.ξ ./ d.λ)
end

BayesBase.mode(d::ScalarGaussianArray) = mean(d)
BayesBase.var(d::ScalarGaussianArray) = inv.(d.λ)
BayesBase.std(d::ScalarGaussianArray) = sqrt.(var(d))

BayesBase.mean_var(d::ScalarGaussianArray) = (mean(d), var(d))
BayesBase.mean_std(d::ScalarGaussianArray) = (mean(d), std(d))
BayesBase.mean_precision(d::ScalarGaussianArray) = (mean(d), precision(d))
BayesBase.weightedmean_var(d::ScalarGaussianArray) = (weightedmean(d), var(d))
BayesBase.weightedmean_std(d::ScalarGaussianArray) = (weightedmean(d), std(d))

# Promotion & type utilities

BayesBase.paramfloattype(::ScalarGaussianArray{N, T}) where {N, T} = T

function BayesBase.convert_paramfloattype(
        ::Type{T}, d::ScalarGaussianArray
    ) where {T <: Real}
    return ScalarGaussianArray(
        convert_paramfloattype(T, d.ξ), convert_paramfloattype(T, d.λ)
    )
end

BayesBase.vague(::Type{<:ScalarGaussianArray}, dims::Int...) = ScalarGaussianArray(
    zeros(Float64, dims...), fill(tiny, dims...)
)

# Distribution protocol: support, logpdf, entropy, rand

function BayesBase.insupport(
        d::ScalarGaussianArray{N}, x::AbstractArray{<:Real, N}
    ) where {N}
    return size(x) == size(d)
end
BayesBase.insupport(::ScalarGaussianArray, ::Any) = false

function _scalar_gaussian_array_logpdf(
        d::ScalarGaussianArray{N, T}, x::AbstractArray{<:Real, N}
    ) where {N, T}
    size(x) == size(d) || throw(
        DimensionMismatch(
            "ScalarGaussianArray logpdf expects array of size $(size(d)); got $(size(x))"
        ),
    )
    Tf = promote_type(T, float(eltype(x)))
    l2pi = convert(Tf, log2π)
    acc = zero(Tf)
    @inbounds for i in eachindex(d.ξ, d.λ, x)
        λi = convert(Tf, d.λ[i])
        λi > zero(Tf) || throw(
            DomainError(λi, "ScalarGaussianArray logpdf requires positive precision")
        )
        μi = convert(Tf, d.ξ[i]) / λi
        dx = convert(Tf, x[i]) - μi
        acc += (log(λi) - l2pi - λi * dx * dx) / 2
    end
    return acc
end

function BayesBase.logpdf(
        d::ScalarGaussianArray{N, T}, x::AbstractArray{<:Real, N}
    ) where {N, T}
    return _scalar_gaussian_array_logpdf(d, x)
end

# Disambiguate against `Distributions.logpdf(::Distribution{ArrayLikeVariate{0}}, ::AbstractArray{<:Real, 0})`
function BayesBase.logpdf(
        d::ScalarGaussianArray{0, T}, x::AbstractArray{<:Real, 0}
    ) where {T}
    return _scalar_gaussian_array_logpdf(d, x)
end

function BayesBase.entropy(d::ScalarGaussianArray{N, T}) where {N, T}
    Tf = float(T)
    c = convert(Tf, log2π) + one(Tf)
    acc = zero(Tf)
    @inbounds for i in eachindex(d.λ)
        λi = convert(Tf, d.λ[i])
        λi > zero(Tf) || throw(
            DomainError(λi, "ScalarGaussianArray entropy requires positive precision")
        )
        acc += (c - log(λi)) / 2
    end
    return acc
end

function Distributions._rand!(
        rng::AbstractRNG, d::ScalarGaussianArray{N, T}, x::AbstractArray{<:Real, N}
    ) where {N, T}
    size(x) == size(d) || throw(
        DimensionMismatch(
            "ScalarGaussianArray rand! expects array of size $(size(d)); got $(size(x))"
        ),
    )
    Tf = float(T)
    @inbounds for i in eachindex(d.ξ, d.λ, x)
        λi = convert(Tf, d.λ[i])
        λi > zero(Tf) || throw(
            DomainError(λi, "ScalarGaussianArray sampling requires positive precision")
        )
        μi = convert(Tf, d.ξ[i]) / λi
        x[i] = μi + randn(rng, Tf) / sqrt(λi)
    end
    return x
end

# Exact closed-form product in canonical natural parameters

function BayesBase.default_prod_rule(
        ::Type{<:ScalarGaussianArray{N}}, ::Type{<:ScalarGaussianArray{N}}
    ) where {N}
    return ClosedProd()
end

function Base.prod(
        ::ClosedProd, left::ScalarGaussianArray{N}, right::ScalarGaussianArray{N}
    ) where {N}
    size(left) == size(right) || throw(
        DimensionMismatch(
            "ScalarGaussianArray product expects equal sizes; got $(size(left)) and $(size(right))"
        ),
    )
    return ScalarGaussianArray(left.ξ .+ right.ξ, left.λ .+ right.λ)
end

Base.convert(::Type{ScalarGaussianArray}, d::ScalarGaussianArray) = d
