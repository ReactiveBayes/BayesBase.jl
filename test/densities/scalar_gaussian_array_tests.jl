@testitem "ScalarGaussianArray" tags = [:densities] begin
    using BayesBase
    using Distributions
    using StableRNGs
    using StaticArrays
    using Statistics

    @testset "Constructors and shape" begin
        μ = reshape(collect(1.0:12.0), 2, 3, 2)
        v = fill(0.5, 2, 3, 2)
        d = ScalarGaussianArray(mean = μ, var = v)

        @test d isa ScalarGaussianArray{3, Float64}
        @test d isa ContinuousDistribution{ArrayLikeVariate{3}}
        @test size(d) == (2, 3, 2)
        @test size(d, 2) == 3
        @test length(d) == 12
        @test ndims(d) == 3
        @test eltype(d) === Float64
        @test paramfloattype(d) === Float64
        @test sampletype(d) === Array{Float64, 3}
        @test samplefloattype(d) === Float64

        @test mean(d) ≈ μ
        @test mode(d) ≈ μ
        @test var(d) ≈ v
        @test std(d) ≈ sqrt.(v)
        @test precision(d) ≈ fill(2.0, 2, 3, 2)
        @test weightedmean(d) ≈ 2.0 .* μ
        @test mean_var(d) == (mean(d), var(d))
        @test mean_std(d) == (mean(d), std(d))
        @test mean_precision(d) == (mean(d), precision(d))
        @test weightedmean_var(d) == (weightedmean(d), var(d))
        @test weightedmean_std(d) == (weightedmean(d), std(d))
        @test weightedmean_precision(d) == params(d)

        # Positional & keyword canonical constructors match
        d_pos = ScalarGaussianArray(2.0 .* μ, fill(2.0, 2, 3, 2))
        d_kw = ScalarGaussianArray(weightedmean = 2.0 .* μ, precision = fill(2.0, 2, 3, 2))
        @test d == d_pos
        @test d == d_kw

        # Array of Normals constructor and getindex roundtrip
        normals = [Normal(Float64(i - 2), 0.25 * i) for i in 1:6]
        normals_mat = reshape(normals, 2, 3)
        d_from_normals = ScalarGaussianArray(normals_mat)
        @test size(d_from_normals) == (2, 3)
        for I in CartesianIndices(normals_mat)
            @test mean(d_from_normals[I]) ≈ mean(normals_mat[I])
            @test std(d_from_normals[I]) ≈ std(normals_mat[I])
        end

        # Generic AbstractArray storage preservation (StaticArrays)
        sξ = SVector(1.0f0, -2.0f0)
        sλ = SVector(2.0f0, 4.0f0)
        ds = ScalarGaussianArray(sξ, sλ)
        @test ds isa ScalarGaussianArray{1, Float32, SVector{2, Float32}}
        @test mean(ds) isa SVector{2, Float32}
        @test var(ds) isa SVector{2, Float32}
        @test mean(ds) ≈ SVector(0.5f0, -0.5f0)
        @test var(ds) ≈ SVector(0.5f0, 0.25f0)

        # Integer promotion & mismatched container types
        di = ScalarGaussianArray([1, 2], [2, 4])
        @test di isa ScalarGaussianArray{1, Float64}
        @test mean(di) ≈ [0.5, 0.5]

        dmix = ScalarGaussianArray(SVector(1.0, 2.0), [2.0, 4.0])
        @test dmix isa ScalarGaussianArray{1, Float64, Vector{Float64}}
        @test mean(dmix) ≈ [0.5, 0.5]

        # Error checks
        @test_throws DimensionMismatch ScalarGaussianArray(zeros(2, 2), ones(2, 3))
        @test_throws DimensionMismatch ScalarGaussianArray(zeros(Int, 2, 2), ones(Float64, 2, 3))
        @test_throws DimensionMismatch ScalarGaussianArray(mean = zeros(2), var = ones(3))
        @test_throws DomainError ScalarGaussianArray(mean = [0.0], var = [0.0])
        @test_throws DomainError ScalarGaussianArray(mean = [0.0], var = [-1.0])
        @test_throws ArgumentError ScalarGaussianArray()
        @test_throws ArgumentError ScalarGaussianArray(mean = [0.0])
        @test_throws ArgumentError ScalarGaussianArray(weightedmean = [0.0])
        @test_throws ArgumentError ScalarGaussianArray(
            mean = [0.0], var = [1.0], weightedmean = [0.0], precision = [1.0]
        )
        @test_throws ArgumentError ScalarGaussianArray(Normal{Float64}[])
    end

    @testset "ClosedProd, GenericProd, PreserveTypeProd, and flat (0, 0) messages" begin
        d1 = ScalarGaussianArray(mean = [1.0 -1.0; 2.0 0.5], var = [0.5 2.0; 0.25 1.0])
        d2 = ScalarGaussianArray(mean = [3.0 1.0; -2.0 0.5], var = [0.5 0.5; 0.25 1.0])

        @test default_prod_rule(typeof(d1), typeof(d2)) === ClosedProd()
        p_closed = prod(ClosedProd(), d1, d2)
        p_generic = prod(GenericProd(), d1, d2)
        p_preserve = prod(PreserveTypeProd(ScalarGaussianArray), d1, d2)
        @test p_closed == p_generic
        @test p_closed == p_preserve

        # Coordinate-wise match against exact scalar normal products
        for I in CartesianIndices(size(d1))
            ξ1, λ1 = weightedmean(d1)[I], precision(d1)[I]
            ξ2, λ2 = weightedmean(d2)[I], precision(d2)[I]
            @test mean(p_closed)[I] ≈ (ξ1 + ξ2) / (λ1 + λ2)
            @test var(p_closed)[I] ≈ inv(λ1 + λ2)
        end

        # Flat (0, 0) message acts as exact multiplicative identity
        flat = ScalarGaussianArray(weightedmean = zeros(2, 2), precision = zeros(2, 2))
        @test mean(flat) == zeros(2, 2)
        @test all(isinf, var(flat))
        @test prod(ClosedProd(), d1, flat) == d1
        @test prod(ClosedProd(), flat, d1) == d1
        @test_throws DomainError flat[1, 1]

        # Partial zero-precision message (e.g. strided conv backward)
        partial = ScalarGaussianArray(
            weightedmean = [0.0 2.0; 0.0 0.0], precision = [0.0 1.0; 0.0 0.0]
        )
        pp = prod(ClosedProd(), d1, partial)
        @test mean(pp)[1, 1] ≈ mean(d1)[1, 1]
        @test var(pp)[1, 1] ≈ var(d1)[1, 1]
        @test precision(pp)[1, 2] ≈ precision(d1)[1, 2] + 1.0

        # Mismatched sizes fail cleanly
        @test_throws DimensionMismatch prod(
            ClosedProd(),
            ScalarGaussianArray(zeros(2, 2), ones(2, 2)),
            ScalarGaussianArray(zeros(2, 3), ones(2, 3)),
        )
    end

    @testset "logpdf, entropy, insupport, vague, convert_paramfloattype, rand" begin
        rng = StableRNG(42)
        μ = randn(rng, 2, 3, 4)
        v = 0.2 .+ rand(rng, 2, 3, 4)
        d = ScalarGaussianArray(mean = μ, var = v)

        x = randn(rng, 2, 3, 4)
        @test insupport(d, x)
        @test !insupport(d, zeros(2, 3))
        @test !insupport(d, zeros(2, 3, 5))
        @test !insupport(d, 1.0)

        # logpdf and entropy match sum of independent 1D Normals
        expected_lp = sum(logpdf(Normal(μ[i], sqrt(v[i])), x[i]) for i in eachindex(μ))
        expected_ent = sum(entropy(Normal(μ[i], sqrt(v[i]))) for i in eachindex(μ))
        @test logpdf(d, x) ≈ expected_lp
        @test entropy(d) ≈ expected_ent
        @test_throws DimensionMismatch logpdf(d, zeros(2, 3, 5))

        # 0-dimensional array disambiguation
        d0 = ScalarGaussianArray(fill(2.0), fill(4.0))
        @test logpdf(d0, fill(1.0)) ≈ logpdf(Normal(0.5, 0.5), 1.0)
        @test entropy(d0) ≈ entropy(Normal(0.5, 0.5))

        # Non-positive precision errors in logpdf/entropy/rand
        bad = ScalarGaussianArray(zeros(2), [1.0, 0.0])
        @test_throws DomainError logpdf(bad, zeros(2))
        @test_throws DomainError entropy(bad)
        @test_throws DomainError rand(rng, bad)

        # vague
        dv = vague(ScalarGaussianArray, 3, 4)
        @test size(dv) == (3, 4)
        @test all(iszero, mean(dv))
        @test all(>(1.0e10), var(dv))

        # convert_paramfloattype & isapprox
        d32 = convert_paramfloattype(Float32, d)
        @test paramfloattype(d32) === Float32
        @test d32 ≈ convert_paramfloattype(Float32, d)
        @test !(d32 ≈ ScalarGaussianArray(mean = zeros(Float32, 2, 3, 4), var = ones(Float32, 2, 3, 4)))

        # Sampling moments check & rand! dimension check
        d_samp = ScalarGaussianArray(mean = [1.0 -2.0; 0.5 3.0], var = [0.25 1.0; 0.5 2.0])
        @test_throws DimensionMismatch Distributions._rand!(rng, d_samp, zeros(2, 3))
        samples = [rand(rng, d_samp) for _ in 1:20_000]
        emp_mean = mean(samples)
        emp_var = mean((s .- emp_mean) .^ 2 for s in samples)
        @test emp_mean ≈ mean(d_samp) atol = 0.05
        @test emp_var ≈ var(d_samp) atol = 0.08
    end
end
