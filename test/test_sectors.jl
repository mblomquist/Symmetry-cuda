using Test
using LinearAlgebra
using SymmetryCUDA

const SECTOR_TOL = 1e-12

# ==============================================================================
# Unified Scalar / GenericFusion Symbol Wrappers & Numerical Kernels
# ==============================================================================

function _as_F4(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c),
                @nospecialize(d), @nospecialize(e), @nospecialize(f))
    F = sector_Fsymbol(a, b, c, d, e, f)
    fusion_style(S) isa GenericFusion && return Array{ComplexF64, 4}(F)
    return fill(ComplexF64(F),
        sector_Nsymbol(a, b, e), sector_Nsymbol(e, c, d),
        sector_Nsymbol(b, c, f), sector_Nsymbol(a, f, d))
end

function _as_R2(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c))
    R = sector_Rsymbol(a, b, c)
    fusion_style(S) isa GenericFusion && return Matrix{ComplexF64}(R)
    return fill(ComplexF64(R), sector_Nsymbol(a, b, c), sector_Nsymbol(b, a, c))
end

function _as_A2(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c))
    A = sector_Asymbol(a, b, c)
    fusion_style(S) isa GenericFusion && return Matrix{ComplexF64}(A)
    return fill(ComplexF64(A), sector_Nsymbol(a, b, c), sector_Nsymbol(sector_dual(a), c, b))
end

function _as_B2(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c))
    B = sector_Bsymbol(a, b, c)
    fusion_style(S) isa GenericFusion && return Matrix{ComplexF64}(B)
    return fill(ComplexF64(B), sector_Nsymbol(a, b, c), sector_Nsymbol(c, sector_dual(b), a))
end

function _pentagon_lhs!(LHS::Array{ComplexF64, 6}, F1::Array{ComplexF64, 4}, F2::Array{ComplexF64, 4})
    n1, n2, n3, n4, n5, n6 = size(LHS)
    n_fhe = size(F1, 4)
    @inbounds for η in 1:n6, ζ in 1:n5, δ in 1:n4, γ in 1:n3, β in 1:n2, α in 1:n1
        acc = zero(ComplexF64)
        for ε in 1:n_fhe
            acc += F1[β, γ, δ, ε] * F2[α, ε, ζ, η]
        end
        LHS[α, β, γ, δ, ζ, η] = acc
    end
end

function _pentagon_rhs_add!(RHS::Array{ComplexF64, 6}, F3::Array{ComplexF64, 4},
                            F4::Array{ComplexF64, 4}, F5::Array{ComplexF64, 4})
    n1, n2, n3, n4, n5, n6 = size(RHS)
    n_bck, n_akg, n_kdl = size(F3, 3), size(F3, 4), size(F4, 3)
    @inbounds for η in 1:n6, ζ in 1:n5, δ in 1:n4, γ in 1:n3, β in 1:n2, α in 1:n1
        acc = zero(ComplexF64)
        for τ in 1:n_kdl, σ in 1:n_akg
            v4 = F4[σ, γ, τ, η]
            iszero(v4) && continue
            for ρ in 1:n_bck
                acc += F3[α, β, ρ, σ] * v4 * F5[ρ, τ, δ, ζ]
            end
        end
        RHS[α, β, γ, δ, ζ, η] += acc
    end
end

function _hex_lhs!(LHS1::Array{ComplexF64, 4}, LHS2::Array{ComplexF64, 4},
                   R_ab::Matrix{ComplexF64}, Rinv_ab::AbstractMatrix{ComplexF64},
                   F_bac::Array{ComplexF64, 4},
                   R_ac::Matrix{ComplexF64}, Rinv_ac::AbstractMatrix{ComplexF64})
    n1, n2, n3, n4 = size(LHS1)
    n_bae, n_acg = size(F_bac, 1), size(F_bac, 3)
    @inbounds for σ in 1:n4, ρ in 1:n3, ν in 1:n2, μ in 1:n1
        s1 = s2 = zero(ComplexF64)
        for ρp in 1:n_acg, μp in 1:n_bae
            fv = F_bac[μp, ν, ρp, σ]
            s1 += R_ab[μ, μp] * fv * R_ac[ρp, ρ]
            s2 += Rinv_ab[μ, μp] * fv * Rinv_ac[ρp, ρ]
        end
        LHS1[μ, ν, ρ, σ] = s1
        LHS2[μ, ν, ρ, σ] = s2
    end
end

function _hex_rhs_add!(RHS1::Array{ComplexF64, 4}, RHS2::Array{ComplexF64, 4},
                       F_abc::Array{ComplexF64, 4},
                       R_af::Matrix{ComplexF64}, Rinv_af::AbstractMatrix{ComplexF64},
                       F_bca::Array{ComplexF64, 4})
    n1, n2, n3, n4 = size(RHS1)
    n_bcf, n_afd, n_fad = size(F_abc, 3), size(F_abc, 4), size(F_bca, 2)
    @inbounds for σ in 1:n4, ρ in 1:n3, ν in 1:n2, μ in 1:n1
        s1 = s2 = zero(ComplexF64)
        for λp in 1:n_fad, κ in 1:n_bcf
            f2 = F_bca[κ, λp, ρ, σ]
            iszero(f2) && continue
            for λ in 1:n_afd
                f1 = F_abc[μ, ν, κ, λ]
                s1 += f1 * R_af[λ, λp] * f2
                s2 += f1 * Rinv_af[λ, λp] * f2
            end
        end
        RHS1[μ, ν, ρ, σ] += s1
        RHS2[μ, ν, ρ, σ] += s2
    end
end

function _check_bend_err(Cab::Array{ComplexF64, 4}, Z::Matrix{ComplexF64},
                         M::Matrix{ComplexF64}, C_bent::Array{ComplexF64, 4},
                         scale::Float64, is_left::Bool)
    da, db, dc, N = size(Cab)
    maxe = 0.0
    if is_left
        @inbounds for μ in 1:N, mb in 1:db, mc in 1:dc, m_abar in 1:da
            s = sum(conj(Z[ma, m_abar]) * Cab[ma, mb, mc, μ] for ma in 1:da)
            r = sum(M[μ, ν] * conj(C_bent[m_abar, mc, mb, ν]) for ν in 1:N)
            maxe = max(maxe, abs(s - scale * r))
        end
    else
        @inbounds for μ in 1:N, ma in 1:da, m_bbar in 1:db, mc in 1:dc
            s = sum(conj(Z[mb, m_bbar]) * Cab[ma, mb, mc, μ] for mb in 1:db)
            r = sum(M[μ, ν] * conj(C_bent[mc, m_bbar, ma, ν]) for ν in 1:N)
            maxe = max(maxe, abs(s - scale * r))
        end
    end
    return maxe
end

# ==============================================================================
# Generic Categorical Axiom Verification Suite (Compiled Once via @nospecialize)
# ==============================================================================

function verify_sector_axioms(
    name::String,
    @nospecialize(S::Type),
    @nospecialize(sample_sectors::AbstractVector);
    @nospecialize(cg_sectors::AbstractVector = sample_sectors),
    @nospecialize(f_cg_sectors::AbstractVector = cg_sectors),
    @nospecialize(hexagon_sectors::AbstractVector = sample_sectors),
    @nospecialize(pentagon_sectors::AbstractVector = sample_sectors),
    max_pentagon_dim::Float64 = Inf
)
    u = sector_unit(S)
    dense_cg = has_dense_cg(S)

    @testset "$name" begin
        # 1. Unit, dual, quantum dim, Frobenius reciprocity, FS-phase & ribbon twist
        @test sector_dual(u) == u
        @test isapprox(sector_dim(u), 1.0; atol=SECTOR_TOL)
        @test isapprox(sector_fs_phase(u), 1.0; atol=SECTOR_TOL)
        @test isapprox(sector_twist(u), 1.0; atol=SECTOR_TOL)

        axioms_ok = true
        max_fs_twist_err = 0.0
        for a in sample_sectors
            abar = sector_dual(a)
            axioms_ok &= (sector_dual(abar) == a)
            axioms_ok &= abs(sector_dim(abar) - sector_dim(a)) <= SECTOR_TOL
            axioms_ok &= (sector_Nsymbol(a, abar, u) == 1 && sector_Nsymbol(abar, a, u) == 1)
            axioms_ok &= (sector_Nsymbol(a, u, a) == 1 && sector_Nsymbol(u, a, a) == 1)
            axioms_ok &= (u in sector_fusion(a, abar))
            axioms_ok &= (sector_fusion(a, u) == [a] && sector_fusion(u, a) == [a])

            κ = ComplexF64(sector_fs_phase(a))
            θ = ComplexF64(sector_twist(a))
            max_fs_twist_err = max(max_fs_twist_err,
                abs(abs(κ) - 1.0),
                abs(ComplexF64(sector_fs_phase(abar)) - conj(κ)),
                a == abar ? abs(imag(κ)) : 0.0,
                abs(sector_dim(a) * _as_F4(S, a, abar, a, a, u, u)[1, 1, 1, 1] - κ),
                abs(ComplexF64(sector_twist(abar)) - θ),
                abs(κ * conj(_as_R2(S, a, abar, u)[1, 1]) - θ))
        end

        max_dim_err = 0.0
        for a in sample_sectors, b in sample_sectors
            cs = sector_fusion(a, b)
            axioms_ok &= (length(unique(cs)) == length(cs))
            dim_sum = 0.0
            for c in cs
                N = sector_Nsymbol(a, b, c)
                axioms_ok &= (N > 0 && sector_Nsymbol(b, a, c) == N)
                axioms_ok &= (sector_Nsymbol(sector_dual(a), c, b) == N)
                axioms_ok &= (sector_Nsymbol(c, sector_dual(b), a) == N)
                dim_sum += N * sector_dim(c)
            end
            max_dim_err = max(max_dim_err, abs(dim_sum - sector_dim(a) * sector_dim(b)))
            cset = Set(cs)
            for c in sample_sectors
                c in cset || (axioms_ok &= (sector_Nsymbol(a, b, c) == 0))
            end
        end
        @test axioms_ok
        @test max_fs_twist_err <= SECTOR_TOL
        @test max_dim_err <= SECTOR_TOL

        # 2. Dense CG orthogonality, completeness & Z-metric (or ArgumentError for anyons)
        if dense_cg
            max_z_err = 0.0
            for a in cg_sectors
                abar = sector_dual(a)
                da = round(Int, sector_dim(a))
                Za = ComplexF64.(sector_z_metric(a))
                Zabar = ComplexF64.(sector_z_metric(abar))
                C_aa1 = ComplexF64.(sector_cg_tensor(a, abar, u))
                max_z_err = max(max_z_err,
                    maximum(abs.(Za * Za' - I(da))),
                    maximum(abs.(Za - sqrt(sector_dim(a)) .* C_aa1[:, :, 1, 1])),
                    maximum(abs.(Za * conj.(Zabar) - ComplexF64(sector_fs_phase(a)) * I(da))))
            end
            @test max_z_err <= SECTOR_TOL

            max_cg_orth = 0.0
            max_cg_comp = 0.0
            for a in cg_sectors, b in cg_sectors
                da, db = round(Int, sector_dim(a)), round(Int, sector_dim(b))
                P_comp = zeros(ComplexF64, da * db, da * db)
                for c in sector_fusion(a, b)
                    dc, N = round(Int, sector_dim(c)), sector_Nsymbol(a, b, c)
                    M = reshape(ComplexF64.(sector_cg_tensor(a, b, c)), da * db, dc * N)
                    max_cg_orth = max(max_cg_orth, maximum(abs.(M' * M - I(dc * N))))
                    P_comp .+= M * M'
                end
                max_cg_comp = max(max_cg_comp, maximum(abs.(P_comp - I(da * db))))
            end
            @test max_cg_orth <= SECTOR_TOL
            @test max_cg_comp <= SECTOR_TOL

            # 3. F-symbol match against explicit CG recoupling
            max_F_cg = 0.0
            for a in f_cg_sectors, b in f_cg_sectors, c in f_cg_sectors
                es, fs = sector_fusion(a, b), sector_fusion(b, c)
                dset = Set{Any}(d for e in es for d in sector_fusion(e, c))
                da, db, dc = round(Int, sector_dim(a)), round(Int, sector_dim(b)), round(Int, sector_dim(c))
                for d in dset
                    dd = round(Int, sector_dim(d))
                    R_trees = Dict{Any, Array{ComplexF64, 5}}()
                    for f in fs
                        Nafd = sector_Nsymbol(a, f, d)
                        Nafd > 0 || continue
                        Nbcf, df = sector_Nsymbol(b, c, f), round(Int, sector_dim(f))
                        Cbc = ComplexF64.(sector_cg_tensor(b, c, f))
                        Caf = ComplexF64.(sector_cg_tensor(a, f, d))
                        R6 = reshape(reshape(permutedims(Cbc, (1, 2, 4, 3)), db * dc * Nbcf, df) *
                                     reshape(permutedims(Caf, (2, 1, 3, 4)), df, da * dd * Nafd),
                                     db, dc, Nbcf, da, dd, Nafd)
                        R_trees[f] = reshape(permutedims(R6, (4, 1, 2, 5, 3, 6)), da, db, dc, dd, Nbcf * Nafd)
                    end
                    for e in es
                        Necd = sector_Nsymbol(e, c, d)
                        Necd > 0 || continue
                        Nabe, de = sector_Nsymbol(a, b, e), round(Int, sector_dim(e))
                        Cab = ComplexF64.(sector_cg_tensor(a, b, e))
                        Cec = ComplexF64.(sector_cg_tensor(e, c, d))
                        L6 = reshape(reshape(permutedims(Cab, (1, 2, 4, 3)), da * db * Nabe, de) *
                                     reshape(Cec, de, dc * dd * Necd),
                                     da, db, Nabe, dc, dd, Necd)
                        L5 = reshape(permutedims(L6, (1, 2, 4, 5, 3, 6)), da, db, dc, dd, Nabe * Necd)
                        L_rec = zeros(ComplexF64, da, db, dc, dd, Nabe * Necd)
                        for (f, R5) in R_trees
                            Fmat = reshape(_as_F4(S, a, b, c, d, e, f), Nabe * Necd, size(R5, 5))
                            L_rec .+= reshape(reshape(R5, da * db * dc * dd, size(R5, 5)) * transpose(Fmat),
                                              da, db, dc, dd, Nabe * Necd)
                        end
                        max_F_cg = max(max_F_cg, maximum(abs.(L5 - L_rec)))
                    end
                end
            end
            @test max_F_cg <= SECTOR_TOL
        else
            @test_throws ArgumentError sector_cg_tensor(sample_sectors[1], sample_sectors[1], u)
            @test_throws ArgumentError sector_z_metric(sample_sectors[1])
        end

        # 4. F-symbol unitarity
        max_F_unit = 0.0
        for a in hexagon_sectors, b in hexagon_sectors, c in hexagon_sectors
            es, fs = sector_fusion(a, b), sector_fusion(b, c)
            dset = Set{Any}(d for e in es for d in sector_fusion(e, c))
            for d in dset
                rows = Tuple{Any, Int, Int, Int}[]
                nrow = 0
                for e in es
                    n1, n2 = sector_Nsymbol(a, b, e), sector_Nsymbol(e, c, d)
                    (n1 > 0 && n2 > 0) && (push!(rows, (e, n1, n2, nrow)); nrow += n1 * n2)
                end
                cols = Tuple{Any, Int, Int, Int}[]
                ncol = 0
                for f in fs
                    n3, n4 = sector_Nsymbol(b, c, f), sector_Nsymbol(a, f, d)
                    (n3 > 0 && n4 > 0) && (push!(cols, (f, n3, n4, ncol)); ncol += n3 * n4)
                end
                @test nrow == ncol
                nrow > 0 || continue
                Fmat = zeros(ComplexF64, nrow, ncol)
                for (e, n1, n2, ro) in rows, (f, n3, n4, co) in cols
                    Fmat[(ro + 1):(ro + n1 * n2), (co + 1):(co + n3 * n4)] .=
                        reshape(_as_F4(S, a, b, c, d, e, f), n1 * n2, n3 * n4)
                end
                max_F_unit = max(max_F_unit, maximum(abs.(Fmat' * Fmat - I(nrow))),
                                             maximum(abs.(Fmat * Fmat' - I(nrow))))
            end
        end
        @test max_F_unit <= SECTOR_TOL

        # 5. Full multiplicity-aware Pentagon equation
        max_pent = 0.0
        for a in pentagon_sectors, b in pentagon_sectors, c in pentagon_sectors, d in pentagon_sectors
            fs_ab, ks_bc, hs_cd = sector_fusion(a, b), sector_fusion(b, c), sector_fusion(c, d)
            for f in fs_ab
                sector_dim(f) <= max_pentagon_dim || continue
                n_abf = sector_Nsymbol(a, b, f)
                for g in sector_fusion(f, c)
                    sector_dim(g) <= max_pentagon_dim || continue
                    n_fcg = sector_Nsymbol(f, c, g)
                    for e in sector_fusion(g, d)
                        sector_dim(e) <= max_pentagon_dim || continue
                        n_gde = sector_Nsymbol(g, d, e)
                        for h in hs_cd
                            sector_dim(h) <= max_pentagon_dim || continue
                            n_cdh, n_fhe = sector_Nsymbol(c, d, h), sector_Nsymbol(f, h, e)
                            for l in sector_fusion(b, h)
                                sector_dim(l) <= max_pentagon_dim || continue
                                n_bhl, n_ale = sector_Nsymbol(b, h, l), sector_Nsymbol(a, l, e)
                                n_ale > 0 || continue
                                LHS = zeros(ComplexF64, n_abf, n_fcg, n_gde, n_cdh, n_bhl, n_ale)
                                n_fhe > 0 && _pentagon_lhs!(LHS, _as_F4(S, f, c, d, e, g, h),
                                                                 _as_F4(S, a, b, h, e, f, l))
                                RHS = zeros(ComplexF64, n_abf, n_fcg, n_gde, n_cdh, n_bhl, n_ale)
                                for k in ks_bc
                                    (sector_Nsymbol(b, c, k) > 0 && sector_Nsymbol(a, k, g) > 0 &&
                                     sector_Nsymbol(k, d, l) > 0) || continue
                                    _pentagon_rhs_add!(RHS, _as_F4(S, a, b, c, g, f, k),
                                                            _as_F4(S, a, k, d, e, g, l),
                                                            _as_F4(S, b, c, d, l, k, h))
                                end
                                max_pent = max(max_pent, maximum(abs.(LHS - RHS)))
                            end
                        end
                    end
                end
            end
        end
        @test max_pent <= SECTOR_TOL

        # 6. R-symbol unitarity, ribbon identity & CG swap + over/under-braid Hexagons
        cg_set = Set(cg_sectors)
        max_R_err = 0.0
        for a in sample_sectors, b in sample_sectors
            fsign = isodd(fermion_parity(a) * fermion_parity(b)) ? -1.0 : 1.0
            for c in sector_fusion(a, b)
                N = sector_Nsymbol(a, b, c)
                R_ab, R_ba = _as_R2(S, a, b, c), _as_R2(S, b, a, c)
                rib = ComplexF64(sector_twist(c)) / (ComplexF64(sector_twist(a)) * ComplexF64(sector_twist(b)))
                max_R_err = max(max_R_err, maximum(abs.(R_ab' * R_ab - I(N))),
                                           maximum(abs.(R_ab * R_ba - rib * I(N))))
                if dense_cg && (a in cg_set) && (b in cg_set)
                    Cab = ComplexF64.(sector_cg_tensor(a, b, c))
                    Cba = permutedims(ComplexF64.(sector_cg_tensor(b, a, c)), (2, 1, 3, 4))
                    da, db, dc, _ = size(Cab)
                    max_R_err = max(max_R_err, maximum(abs.(
                        fsign .* reshape(Cab, da * db * dc, N) - reshape(Cba, da * db * dc, N) * transpose(R_ab))))
                end
            end
        end
        @test max_R_err <= SECTOR_TOL

        max_hex = 0.0
        for a in hexagon_sectors, b in hexagon_sectors, c in hexagon_sectors
            es, fs, gs = sector_fusion(a, b), sector_fusion(b, c), sector_fusion(a, c)
            for e in es
                n_abe = sector_Nsymbol(a, b, e)
                R_ab, Rinv_ab = _as_R2(S, a, b, e), adjoint(_as_R2(S, b, a, e))
                for d in sector_fusion(e, c)
                    n_ecd = sector_Nsymbol(e, c, d)
                    for g in gs
                        n_bgd = sector_Nsymbol(b, g, d)
                        n_bgd > 0 || continue
                        n_cag = sector_Nsymbol(c, a, g)
                        LHS1 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                        LHS2 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                        _hex_lhs!(LHS1, LHS2, R_ab, Rinv_ab, _as_F4(S, b, a, c, d, e, g),
                                  _as_R2(S, a, c, g), adjoint(_as_R2(S, c, a, g)))
                        RHS1 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                        RHS2 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                        for f in fs
                            (sector_Nsymbol(b, c, f) > 0 && sector_Nsymbol(a, f, d) > 0) || continue
                            _hex_rhs_add!(RHS1, RHS2, _as_F4(S, a, b, c, d, e, f),
                                          _as_R2(S, a, f, d), adjoint(_as_R2(S, f, a, d)),
                                          _as_F4(S, b, c, a, d, f, g))
                        end
                        max_hex = max(max_hex, maximum(abs.(LHS1 - RHS1)), maximum(abs.(LHS2 - RHS2)))
                    end
                end
            end
        end
        @test max_hex <= SECTOR_TOL

        # 7. A-symbol and B-symbol identities (F/FS, unitarity, double-bend, CG+Z)
        max_AB_err = 0.0
        for a in sample_sectors, b in sample_sectors
            abar, bbar = sector_dual(a), sector_dual(b)
            da_f, db_f = sector_dim(a), sector_dim(b)
            κa, κb = ComplexF64(sector_fs_phase(a)), ComplexF64(sector_fs_phase(b))
            for c in sector_fusion(a, b)
                dc_f, N = sector_dim(c), sector_Nsymbol(a, b, c)
                A, B = _as_A2(S, a, b, c), _as_B2(S, a, b, c)
                A_exp = sqrt(da_f * db_f / dc_f) .* conj.(κa .* reshape(_as_F4(S, abar, a, b, b, u, c), N, N))
                B_exp = sqrt(da_f * db_f / dc_f) .* reshape(_as_F4(S, a, b, bbar, a, c, u), N, N)
                max_AB_err = max(max_AB_err,
                    maximum(abs.(A - A_exp)), maximum(abs.(B - B_exp)),
                    maximum(abs.(A * A' - I(N))), maximum(abs.(B * B' - I(N))),
                    maximum(abs.(A * conj.(_as_A2(S, abar, c, b)) - conj(κa) * I(N))),
                    maximum(abs.(B * conj.(_as_B2(S, c, bbar, a)) - conj(κb) * I(N))))
                if dense_cg && (a in cg_set) && (b in cg_set)
                    Cab = ComplexF64.(sector_cg_tensor(a, b, c))
                    max_AB_err = max(max_AB_err,
                        _check_bend_err(Cab, ComplexF64.(sector_z_metric(a)), A,
                                        ComplexF64.(sector_cg_tensor(abar, c, b)), sqrt(dc_f / db_f), true),
                        _check_bend_err(Cab, ComplexF64.(sector_z_metric(b)), B,
                                        ComplexF64.(sector_cg_tensor(c, bbar, a)), sqrt(dc_f / da_f), false))
                end
            end
        end
        @test max_AB_err <= SECTOR_TOL
    end
end

# ==============================================================================
# Run Across 13 Representative Sectors + 3 Composite ProductSectors + SU(2) Edge Cases
# ==============================================================================

verify_sector_axioms("TrivialSector", TrivialSector, [TrivialSector()])
verify_sector_axioms("Z2Sector", Z2Sector, [Z2Sector(0), Z2Sector(1)])
verify_sector_axioms("Z3Sector", Z3Sector, [Z3Sector(0), Z3Sector(1), Z3Sector(2)])
verify_sector_axioms("U1Sector", U1Sector, [U1Sector(q) for q in -2:2])

verify_sector_axioms("FermionParity", FermionParity, [FermionParity(0), FermionParity(1)])
@testset "FermionParity Traits" begin
    f0, f1 = FermionParity(0), FermionParity(1)
    @test braiding_style(FermionParity) isa Fermionic
    @test fermion_parity(f0) == 0 && fermion_parity(f1) == 1
    @test sector_Rsymbol(f1, f1, f0) == -1.0
    @test sector_twist(f1) == -1.0
end

su2_secs = [SU2Sector(tj) for tj in 0:4]
verify_sector_axioms("SU2Sector", SU2Sector, su2_secs; pentagon_sectors=su2_secs[1:4])

o2_secs = [O2Sector(0, 0), O2Sector(0, 1), O2Sector(1), O2Sector(2), O2Sector(3), O2Sector(4)]
verify_sector_axioms("O2Sector (CU1Sector)", O2Sector, o2_secs;
    pentagon_sectors=[O2Sector(0, 0), O2Sector(0, 1), O2Sector(2), O2Sector(4)])
@test CU1Sector === O2Sector

d3_secs = [D3Sector(0, false), D3Sector(0, true), D3Sector(1, false)]
verify_sector_axioms("D3Sector (S3)", D3Sector, d3_secs)
@test S3Sector === D3Sector && D3Sector === DihedralSector{3}

so4_secs = [SO4Sector(0, 0), SO4Sector(1, 1), SO4Sector(2, 0), SO4Sector(0, 2), SO4Sector(2, 2)]
verify_sector_axioms("SO4Sector", SO4Sector, so4_secs;
    f_cg_sectors=so4_secs[1:4], pentagon_sectors=so4_secs[1:4])

su3_1, su3_3, su3_3b, su3_8 = SU3Sector(0, 0), SU3Sector(1, 0), SU3Sector(0, 1), SU3Sector(1, 1)
su3_all = [su3_1, su3_3, su3_3b, su3_8, SU3Sector(2, 0), SU3Sector(0, 2)]
su3_core = [su3_1, su3_3, su3_3b, su3_8]
verify_sector_axioms("SU3Sector", SU3Sector, su3_all;
    cg_sectors=su3_all, f_cg_sectors=su3_core, hexagon_sectors=su3_core,
    pentagon_sectors=su3_core, max_pentagon_dim=10.0)

@testset "SU3Sector Outer Multiplicity N^8_{88}=2 All-Adjoint Pentagon" begin
    @test fusion_style(SU3Sector) isa GenericFusion
    @test sector_Nsymbol(su3_8, su3_8, su3_8) == 2
    F_all8 = _as_F4(SU3Sector, su3_8, su3_8, su3_8, su3_8, su3_8, su3_8)
    @test size(F_all8) == (2, 2, 2, 2)
    LHS = zeros(ComplexF64, 2, 2, 2, 2, 2, 2)
    RHS = zeros(ComplexF64, 2, 2, 2, 2, 2, 2)
    _pentagon_lhs!(LHS, F_all8, F_all8)
    for k in sector_fusion(su3_8, su3_8)
        _pentagon_rhs_add!(RHS, _as_F4(SU3Sector, su3_8, su3_8, su3_8, su3_8, su3_8, k),
                                _as_F4(SU3Sector, su3_8, k, su3_8, su3_8, su3_8, su3_8),
                                _as_F4(SU3Sector, su3_8, su3_8, su3_8, su3_8, k, su3_8))
    end
    @test maximum(abs.(LHS - RHS)) <= SECTOR_TOL
end

verify_sector_axioms("FibonacciAnyon", FibonacciAnyon, [FibonacciAnyon(:I), FibonacciAnyon(:τ)])
@test !has_dense_cg(FibonacciAnyon) && braiding_style(FibonacciAnyon) isa Anyonic
@test isapprox(sector_dim(FibonacciAnyon(:τ)), MathConstants.golden; atol=1e-14)

verify_sector_axioms("IsingAnyon", IsingAnyon, [IsingAnyon(:I), IsingAnyon(:σ), IsingAnyon(:ψ)])
@test !has_dense_cg(IsingAnyon) && braiding_style(IsingAnyon) isa Anyonic
@test isapprox(sector_dim(IsingAnyon(:σ)), sqrt(2.0); atol=1e-14)

# 3 Composite ProductSectors
hsu2_secs = [HubbardSU2(0, 0), HubbardSU2(1, 1), HubbardSU2(2, 0), HubbardSU2(-1, 1)]
verify_sector_axioms("Product: HubbardSU2", HubbardSU2, hsu2_secs)
@test braiding_style(HubbardSU2) isa Fermionic
@test sector_Rsymbol(HubbardSU2(1, 1), HubbardSU2(1, 1), HubbardSU2(2, 0)) == 1.0
@test sector_Rsymbol(HubbardSU2(1, 1), HubbardSU2(1, 1), HubbardSU2(2, 2)) == -1.0

FSU3 = FermionParity ⊠ SU3Sector
fsu3_secs = [FermionParity(0) ⊠ su3_1, FermionParity(1) ⊠ su3_3,
             FermionParity(1) ⊠ su3_3b, FermionParity(0) ⊠ su3_8]
verify_sector_axioms("Product: FermionParity ⊠ SU3", FSU3, fsu3_secs;
    cg_sectors=fsu3_secs[1:3], f_cg_sectors=fsu3_secs[1:3],
    hexagon_sectors=fsu3_secs[1:3], pentagon_sectors=fsu3_secs[1:3], max_pentagon_dim=8.0)
@test fusion_style(FSU3) isa GenericFusion && braiding_style(FSU3) isa Fermionic
@test sector_Nsymbol(fsu3_secs[4], fsu3_secs[4], fsu3_secs[4]) == 2
@test size(sector_Fsymbol(fsu3_secs[4], fsu3_secs[4], fsu3_secs[4], fsu3_secs[4], fsu3_secs[4], fsu3_secs[4])) == (2, 2, 2, 2)

Z2Fib = Z2Sector ⊠ FibonacciAnyon
z2fib_secs = [Z2Sector(0) ⊠ FibonacciAnyon(:I), Z2Sector(1) ⊠ FibonacciAnyon(:I),
              Z2Sector(0) ⊠ FibonacciAnyon(:τ), Z2Sector(1) ⊠ FibonacciAnyon(:τ)]
verify_sector_axioms("Product: Z2 ⊠ Fibonacci", Z2Fib, z2fib_secs)
@test !has_dense_cg(Z2Fib) && braiding_style(Z2Fib) isa Anyonic

# ==============================================================================
# SU(2) High-Value Edge Cases (24 6j Symmetries, j=60 Overflow, TensorKit Golden Values)
# ==============================================================================

@testset "SU(2) 24 Tetrahedral 6j Symmetries, j=60 Overflow & TensorKitSectors Golden Values" begin
    # 24 tetrahedral symmetries of Wigner 6j
    a, b, e, c, d, f = SU2Sector(2), SU2Sector(3), SU2Sector(3), SU2Sector(4), SU2Sector(3), SU2Sector(5)
    ref6j = su2_wigner6j(a, b, e, c, d, f)
    @test abs(ref6j) > 1e-3
    col_perms = [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]
    row_flips = [(false, false, false), (true, true, false), (true, false, true), (false, true, true)]
    top, bot = (a, b, e), (c, d, f)
    max_sym_err = maximum(
        abs(su2_wigner6j(fl[1] ? bot[p[1]] : top[p[1]], fl[2] ? bot[p[2]] : top[p[2]], fl[3] ? bot[p[3]] : top[p[3]],
                         fl[1] ? top[p[1]] : bot[p[1]], fl[2] ? top[p[2]] : bot[p[2]], fl[3] ? top[p[3]] : bot[p[3]]) - ref6j)
        for p in col_perms, fl in row_flips)
    @test max_sym_err < 1e-14

    # High-spin j=10 F-orthogonality & j=60 BigInt overflow guard (181! >> Float64 max)
    j10, s1 = SU2Sector(20), SU2Sector(2)
    es10 = [x for x in sector_fusion(j10, s1) if sector_Nsymbol(x, s1, j10) > 0]
    fs10 = [x for x in sector_fusion(s1, s1) if sector_Nsymbol(j10, x, j10) > 0]
    F10 = [sector_Fsymbol(j10, s1, s1, j10, x, y) for x in es10, y in fs10]
    @test norm(F10' * F10 - I) < 1e-13

    j60 = SU2Sector(120)
    w60 = su2_wigner6j(j60, j60, s1, j60, j60, s1)
    @test isfinite(w60) && abs(w60) > 0.0
    cg60 = sector_cg_tensor(j60, j60, SU2Sector(0))
    @test isfinite(cg60[1, 121, 1, 1]) && isapprox(cg60[1, 121, 1, 1], 1 / sqrt(121); atol=1e-14)

    # TensorKitSectors.jl golden values
    s0, s12, s32, s2 = SU2Sector(0), SU2Sector(1), SU2Sector(3), SU2Sector(4)
    @test isapprox(sector_Fsymbol(s12, s12, s12, s12, s0, s0), -0.5; atol=1e-14)
    @test isapprox(sector_Fsymbol(s12, s12, s12, s12, s0, s1), sqrt(3) / 2; atol=1e-14)
    @test isapprox(sector_Fsymbol(s12, s12, s12, s12, s1, s0), sqrt(3) / 2; atol=1e-14)
    @test isapprox(sector_Fsymbol(s12, s12, s12, s12, s1, s1), 0.5; atol=1e-14)
    @test isapprox(sector_Fsymbol(s12, s12, s1, s1, s0, s12), -1 / sqrt(3); atol=1e-14)
    @test isapprox(sector_Fsymbol(s12, s1, s32, s2, s12, SU2Sector(5)), 2 / sqrt(5); atol=1e-14)
    @test sector_Rsymbol(s12, s12, s0) == -1.0 && sector_Rsymbol(s12, s12, s1) == 1.0
    @test sector_Asymbol(s12, s12, s0) == 1.0 && sector_Bsymbol(s12, s12, s0) == -1.0
    @test sector_Asymbol(s1, s1, s1) == -1.0 && sector_Bsymbol(s1, s1, s1) == -1.0
    @test sector_fs_phase(s12) == -1.0 && sector_fs_phase(s1) == 1.0 && sector_fs_phase(s32) == -1.0
    @test sector_twist(s12) == 1.0 && sector_twist(s32) == 1.0
    @test sector_z_metric(s1) == [0.0 0.0 1.0; 0.0 -1.0 0.0; 1.0 0.0 0.0]
    C0 = sector_cg_tensor(s12, s12, s0)
    @test isapprox(C0[1, 2, 1, 1], 1 / sqrt(2); atol=1e-14)
    @test isapprox(C0[2, 1, 1, 1], -1 / sqrt(2); atol=1e-14)
    @test_throws ArgumentError SU2Sector(-1)
end
