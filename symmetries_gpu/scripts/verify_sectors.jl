#!/usr/bin/env julia
# Exhaustive algebraic verification of all symmetry sector implementations in SymmetriesGPU.
#
# Verifies (tolerance <= 1e-12):
#   - Unit, dual, quantum dimension, Frobenius reciprocity, FS-phase, ribbon twist axioms
#   - Dense CG orthogonality, completeness, and Z-metric duality & FS-phase identities
#   - F-symbol match with CG recoupling, F-unitarity, and Pentagon equation (including multiplicity)
#   - R-symbol match with CG swap (+ fermionic sign), R-unitarity, ribbon identity, and both Hexagon equations
#   - A-symbol and B-symbol consistency with CG + Z-metric, F-symbols/FS-phase, unitarity, and double-bend identities
#   - Special traits: SU(3) outer multiplicity N^8_{88} == 2, Anyonic has_dense_cg == false, Fermionic parity/R-signs

using LinearAlgebra
using Printf
using SymmetriesGPU

const SMod = SymmetriesGPU
const TOL = 1e-12

mutable struct SectorReport
    name::String
    passed::Int
    failed::Int
    max_err::Float64
    category_max::Dict{String, Float64}
    failures::Vector{String}
end

SectorReport(name::String) = SectorReport(name, 0, 0, 0.0, Dict{String, Float64}(), String[])

function record_check!(rep::SectorReport, cat::String, err::Real, msg::String)
    e = Float64(err)
    rep.max_err = max(rep.max_err, e)
    rep.category_max[cat] = max(get(rep.category_max, cat, 0.0), e)
    if isfinite(e) && e <= TOL
        rep.passed += 1
    else
        rep.failed += 1
        if length(rep.failures) < 25
            push!(rep.failures, "[$cat] err=$(e): $msg")
        end
    end
end

function record_bool!(rep::SectorReport, cat::String, ok::Bool, msg::String)
    if ok
        rep.passed += 1
        rep.category_max[cat] = get(rep.category_max, cat, 0.0)
    else
        rep.failed += 1
        rep.max_err = max(rep.max_err, 1.0)
        rep.category_max[cat] = max(get(rep.category_max, cat, 0.0), 1.0)
        if length(rep.failures) < 25
            push!(rep.failures, "[$cat] FAILED: $msg")
        end
    end
end

# ------------------------------------------------------------------------------
# Unified matrix/tensor wrappers for scalar vs GenericFusion symbols
# ------------------------------------------------------------------------------

function _as_F4(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c), @nospecialize(d), @nospecialize(e), @nospecialize(f))
    F = SMod.sector_Fsymbol(a, b, c, d, e, f)
    if SMod.fusion_style(S) isa SMod.GenericFusion
        return Array{ComplexF64, 4}(F)
    else
        n1 = SMod.sector_Nsymbol(a, b, e)
        n2 = SMod.sector_Nsymbol(e, c, d)
        n3 = SMod.sector_Nsymbol(b, c, f)
        n4 = SMod.sector_Nsymbol(a, f, d)
        return fill(ComplexF64(F), n1, n2, n3, n4)
    end
end

function _as_R2(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c))
    R = SMod.sector_Rsymbol(a, b, c)
    if SMod.fusion_style(S) isa SMod.GenericFusion
        return Matrix{ComplexF64}(R)
    else
        n1 = SMod.sector_Nsymbol(a, b, c)
        n2 = SMod.sector_Nsymbol(b, a, c)
        return fill(ComplexF64(R), n1, n2)
    end
end

function _as_A2(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c))
    A = SMod.sector_Asymbol(a, b, c)
    if SMod.fusion_style(S) isa SMod.GenericFusion
        return Matrix{ComplexF64}(A)
    else
        n1 = SMod.sector_Nsymbol(a, b, c)
        n2 = SMod.sector_Nsymbol(SMod.sector_dual(a), c, b)
        return fill(ComplexF64(A), n1, n2)
    end
end

function _as_B2(@nospecialize(S::Type), @nospecialize(a), @nospecialize(b), @nospecialize(c))
    B = SMod.sector_Bsymbol(a, b, c)
    if SMod.fusion_style(S) isa SMod.GenericFusion
        return Matrix{ComplexF64}(B)
    else
        n1 = SMod.sector_Nsymbol(a, b, c)
        n2 = SMod.sector_Nsymbol(c, SMod.sector_dual(b), a)
        return fill(ComplexF64(B), n1, n2)
    end
end

# ------------------------------------------------------------------------------
# Type-independent numerical kernels (compiled ONCE for all sector types)
# ------------------------------------------------------------------------------

function _pentagon_lhs!(LHS::Array{ComplexF64, 6}, F1::Array{ComplexF64, 4}, F2::Array{ComplexF64, 4})
    n_abf, n_fcg, n_gde, n_cdh, n_bhl, n_ale = size(LHS)
    n_fhe = size(F1, 4)
    @inbounds for η in 1:n_ale, ζ in 1:n_bhl, δ in 1:n_cdh, γ in 1:n_gde, β in 1:n_fcg, α in 1:n_abf
        acc = zero(ComplexF64)
        for ε in 1:n_fhe
            acc += F1[β, γ, δ, ε] * F2[α, ε, ζ, η]
        end
        LHS[α, β, γ, δ, ζ, η] = acc
    end
    return LHS
end

function _pentagon_rhs_add!(
    RHS::Array{ComplexF64, 6},
    F3::Array{ComplexF64, 4},
    F4::Array{ComplexF64, 4},
    F5::Array{ComplexF64, 4}
)
    n_abf, n_fcg, n_gde, n_cdh, n_bhl, n_ale = size(RHS)
    n_bck = size(F3, 3)
    n_akg = size(F3, 4)
    n_kdl = size(F4, 3)
    @inbounds for η in 1:n_ale, ζ in 1:n_bhl, δ in 1:n_cdh, γ in 1:n_gde, β in 1:n_fcg, α in 1:n_abf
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
    return RHS
end

function _hex_lhs!(
    LHS1::Array{ComplexF64, 4}, LHS2::Array{ComplexF64, 4},
    R_ab::Matrix{ComplexF64}, Rinv_ab::AbstractMatrix{ComplexF64},
    F_bac::Array{ComplexF64, 4},
    R_ac::Matrix{ComplexF64}, Rinv_ac::AbstractMatrix{ComplexF64}
)
    n_abe, n_ecd, n_cag, n_bgd = size(LHS1)
    n_bae, n_acg = size(F_bac, 1), size(F_bac, 3)
    @inbounds for σ in 1:n_bgd, ρ in 1:n_cag, ν in 1:n_ecd, μ in 1:n_abe
        s1 = zero(ComplexF64)
        s2 = zero(ComplexF64)
        for ρp in 1:n_acg, μp in 1:n_bae
            fv = F_bac[μp, ν, ρp, σ]
            s1 += R_ab[μ, μp] * fv * R_ac[ρp, ρ]
            s2 += Rinv_ab[μ, μp] * fv * Rinv_ac[ρp, ρ]
        end
        LHS1[μ, ν, ρ, σ] = s1
        LHS2[μ, ν, ρ, σ] = s2
    end
end

function _hex_rhs_add!(
    RHS1::Array{ComplexF64, 4}, RHS2::Array{ComplexF64, 4},
    F_abc::Array{ComplexF64, 4},
    R_af::Matrix{ComplexF64}, Rinv_af::AbstractMatrix{ComplexF64},
    F_bca::Array{ComplexF64, 4}
)
    n_abe, n_ecd, n_cag, n_bgd = size(RHS1)
    n_bcf, n_afd = size(F_abc, 3), size(F_abc, 4)
    n_fad = size(F_bca, 2)
    @inbounds for σ in 1:n_bgd, ρ in 1:n_cag, ν in 1:n_ecd, μ in 1:n_abe
        s1 = zero(ComplexF64)
        s2 = zero(ComplexF64)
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

function _hex2p_rhs!(
    RHS_p::Array{ComplexF64, 4},
    R_bc::Matrix{ComplexF64}, F_acb::Array{ComplexF64, 4}, R_ac::Matrix{ComplexF64}
)
    n_bcf, n_afd, n_cag, n_gbd = size(RHS_p)
    n_acg, n_cbf = size(F_acb, 1), size(F_acb, 3)
    @inbounds for σ in 1:n_gbd, ρ in 1:n_cag, λ in 1:n_afd, κ in 1:n_bcf
        acc = zero(ComplexF64)
        for ρp in 1:n_acg, κp in 1:n_cbf
            acc += R_bc[κ, κp] * conj(F_acb[ρp, σ, κp, λ]) * R_ac[ρp, ρ]
        end
        RHS_p[κ, λ, ρ, σ] = acc
    end
end

function _hex2p_lhs_add!(
    LHS_p::Array{ComplexF64, 4},
    F_abc::Array{ComplexF64, 4}, R_ec::Matrix{ComplexF64}, F_cab::Array{ComplexF64, 4}
)
    n_bcf, n_afd, n_cag, n_gbd = size(LHS_p)
    n_abe, n_ecd = size(F_abc, 1), size(F_abc, 2)
    n_ced = size(F_cab, 4)
    @inbounds for σ in 1:n_gbd, ρ in 1:n_cag, λ in 1:n_afd, κ in 1:n_bcf
        acc = zero(ComplexF64)
        for νp in 1:n_ced, μ in 1:n_abe
            f2 = conj(F_cab[ρ, σ, μ, νp])
            iszero(f2) && continue
            for ν in 1:n_ecd
                acc += conj(F_abc[μ, ν, κ, λ]) * R_ec[ν, νp] * f2
            end
        end
        LHS_p[κ, λ, ρ, σ] += acc
    end
end

function _check_left_bend_err(
    Cab::Array{ComplexF64, 4}, Za::Matrix{ComplexF64},
    A::Matrix{ComplexF64}, C_acb::Array{ComplexF64, 4}, scale_L::Float64
)
    da, db, dc, N = size(Cab)
    maxe = 0.0
    @inbounds for μ in 1:N, mb in 1:db, mc in 1:dc, m_abar in 1:da
        s = zero(ComplexF64)
        for ma in 1:da
            s += conj(Za[ma, m_abar]) * Cab[ma, mb, mc, μ]
        end
        r = zero(ComplexF64)
        for ν in 1:N
            r += A[μ, ν] * conj(C_acb[m_abar, mc, mb, ν])
        end
        maxe = max(maxe, abs(s - scale_L * r))
    end
    return maxe
end

function _check_right_bend_err(
    Cab::Array{ComplexF64, 4}, Zb::Matrix{ComplexF64},
    B::Matrix{ComplexF64}, C_cba::Array{ComplexF64, 4}, scale_R::Float64
)
    da, db, dc, N = size(Cab)
    maxe = 0.0
    @inbounds for μ in 1:N, ma in 1:da, m_bbar in 1:db, mc in 1:dc
        s = zero(ComplexF64)
        for mb in 1:db
            s += conj(Zb[mb, m_bbar]) * Cab[ma, mb, mc, μ]
        end
        r = zero(ComplexF64)
        for ν in 1:N
            r += B[μ, ν] * conj(C_cba[mc, m_bbar, ma, ν])
        end
        maxe = max(maxe, abs(s - scale_R * r))
    end
    return maxe
end

# ------------------------------------------------------------------------------
# Modular Verification Stages (@nospecialize keeps JIT compile time < 1s)
# ------------------------------------------------------------------------------

function verify_sector_type(
    name::String,
    @nospecialize(S::Type),
    @nospecialize(sample_sectors::AbstractVector);
    @nospecialize(cg_sectors::AbstractVector = sample_sectors),
    @nospecialize(f_cg_sectors::AbstractVector = cg_sectors),
    @nospecialize(hexagon_sectors::AbstractVector = sample_sectors),
    @nospecialize(pentagon_sectors::AbstractVector = sample_sectors),
    max_pentagon_dim::Float64 = Inf
)
    rep = SectorReport(name)
    u = SMod.sector_unit(S)
    dense_cg = SMod.has_dense_cg(S)

    # 1. Unit, Dual, Dimension, FS-phase, Twist, and Fusion Axioms
    record_bool!(rep, "unit_dual", SMod.sector_dual(u) == u, "dual(unit) != unit")
    record_check!(rep, "unit_dual", abs(SMod.sector_dim(u) - 1.0), "dim(unit) != 1")
    record_check!(rep, "unit_dual", abs(SMod.sector_fs_phase(u) - 1.0), "fs_phase(unit) != 1")
    record_check!(rep, "unit_dual", abs(SMod.sector_twist(u) - 1.0), "twist(unit) != 1")

    for a in sample_sectors
        abar = SMod.sector_dual(a)
        record_bool!(rep, "unit_dual", SMod.sector_dual(abar) == a, "dual(dual($a)) != $a")
        record_check!(rep, "unit_dual", abs(SMod.sector_dim(abar) - SMod.sector_dim(a)), "dim(dual($a)) != dim($a)")
        record_bool!(rep, "unit_dual", SMod.sector_Nsymbol(a, abar, u) == 1, "N^1_{$a, $abar} != 1")
        record_bool!(rep, "unit_dual", SMod.sector_Nsymbol(abar, a, u) == 1, "N^1_{$abar, $a} != 1")
        record_bool!(rep, "unit_dual", SMod.sector_Nsymbol(a, u, a) == 1, "N^{$a}_{$a, 1} != 1")
        record_bool!(rep, "unit_dual", SMod.sector_Nsymbol(u, a, a) == 1, "N^{$a}_{1, $a} != 1")
        record_bool!(rep, "unit_dual", u in SMod.sector_fusion(a, abar), "unit not in fusion($a, $abar)")
        record_bool!(rep, "unit_dual", SMod.sector_fusion(a, u) == [a], "fusion($a, 1) != [$a]")
        record_bool!(rep, "unit_dual", SMod.sector_fusion(u, a) == [a], "fusion(1, $a) != [$a]")

        kappa_a = ComplexF64(SMod.sector_fs_phase(a))
        kappa_abar = ComplexF64(SMod.sector_fs_phase(abar))
        theta_a = ComplexF64(SMod.sector_twist(a))
        theta_abar = ComplexF64(SMod.sector_twist(abar))

        record_check!(rep, "fs_twist", abs(abs(kappa_a) - 1.0), "|fs_phase($a)| != 1")
        record_check!(rep, "fs_twist", abs(kappa_abar - conj(kappa_a)), "fs_phase(dual($a)) != conj(fs_phase($a))")
        if a == abar
            record_check!(rep, "fs_twist", abs(imag(kappa_a)), "self-dual fs_phase($a) not real")
        end
        F_fs = _as_F4(S, a, abar, a, a, u, u)[1, 1, 1, 1]
        record_check!(rep, "fs_twist", abs(SMod.sector_dim(a) * F_fs - kappa_a),
            "d_a * F(a, abar, a, a, 1, 1) != fs_phase($a) for a=$a")

        record_check!(rep, "fs_twist", abs(theta_abar - theta_a), "twist(dual($a)) != twist($a)")
        R_aa1 = _as_R2(S, a, abar, u)[1, 1]
        record_check!(rep, "fs_twist", abs(kappa_a * conj(R_aa1) - theta_a),
            "fs_phase($a) * conj(R($a, $abar, 1)) != twist($a)")
    end

    for a in sample_sectors, b in sample_sectors
        cs = SMod.sector_fusion(a, b)
        record_bool!(rep, "fusion", length(unique(cs)) == length(cs), "duplicate channels in fusion($a, $b)")
        dim_sum = 0.0
        for c in cs
            Nabc = SMod.sector_Nsymbol(a, b, c)
            record_bool!(rep, "fusion", Nabc > 0, "c=$c in fusion($a,$b) has N=0")
            record_bool!(rep, "fusion", SMod.sector_Nsymbol(b, a, c) == Nabc, "N^c_{ab} != N^c_{ba} for ($a,$b,$c)")
            record_bool!(rep, "fusion", SMod.sector_Nsymbol(SMod.sector_dual(a), c, b) == Nabc,
                "Frobenius reciprocity left failed for ($a,$b,$c)")
            record_bool!(rep, "fusion", SMod.sector_Nsymbol(c, SMod.sector_dual(b), a) == Nabc,
                "Frobenius reciprocity right failed for ($a,$b,$c)")
            dim_sum += Nabc * SMod.sector_dim(c)
        end
        record_check!(rep, "fusion", abs(dim_sum - SMod.sector_dim(a) * SMod.sector_dim(b)),
            "dim conservation failed for $a ⊗ $b")
        cset = Set(cs)
        for c in sample_sectors
            if !(c in cset)
                record_bool!(rep, "fusion", SMod.sector_Nsymbol(a, b, c) == 0,
                    "disallowed channel $c has N>0 for ($a,$b)")
            end
        end
    end

    # 2. Dense CG Orthogonality, Completeness, and Z-metric Identities
    if dense_cg
        for a in cg_sectors
            abar = SMod.sector_dual(a)
            da = round(Int, SMod.sector_dim(a))
            Za = ComplexF64.(SMod.sector_z_metric(a))
            Zabar = ComplexF64.(SMod.sector_z_metric(abar))
            record_bool!(rep, "z_metric", size(Za) == (da, da), "Z($a) wrong size $(size(Za))")
            record_check!(rep, "z_metric", maximum(abs.(Za * Za' - I(da))), "Z($a) not unitary")

            C_aa1 = ComplexF64.(SMod.sector_cg_tensor(a, abar, u))
            Z_from_cg = sqrt(SMod.sector_dim(a)) .* C_aa1[:, :, 1, 1]
            record_check!(rep, "z_metric", maximum(abs.(Za - Z_from_cg)),
                "Z($a) != sqrt(d_a) * C($a, $abar, 1)")

            kappa_a = ComplexF64(SMod.sector_fs_phase(a))
            record_check!(rep, "z_metric", maximum(abs.(Za * conj.(Zabar) - kappa_a * I(da))),
                "Z($a) * conj(Z($abar)) != fs_phase($a) * I")
        end

        for a in cg_sectors, b in cg_sectors
            da = round(Int, SMod.sector_dim(a))
            db = round(Int, SMod.sector_dim(b))
            cs = SMod.sector_fusion(a, b)
            P_complete = zeros(ComplexF64, da * db, da * db)
            for c in cs
                dc = round(Int, SMod.sector_dim(c))
                Nabc = SMod.sector_Nsymbol(a, b, c)
                C = ComplexF64.(SMod.sector_cg_tensor(a, b, c))
                record_bool!(rep, "cg_orth", size(C) == (da, db, dc, Nabc),
                    "CG($a,$b,$c) wrong size $(size(C))")
                M = reshape(C, da * db, dc * Nabc)
                record_check!(rep, "cg_orth", maximum(abs.(M' * M - I(dc * Nabc))),
                    "CG orthogonality failed for ($a, $b -> $c)")
                P_complete .+= M * M'
            end
            record_check!(rep, "cg_complete", maximum(abs.(P_complete - I(da * db))),
                "CG completeness failed for ($a, $b)")

            cset = Set(cs)
            for c in cg_sectors
                if !(c in cset)
                    dc = round(Int, SMod.sector_dim(c))
                    C0 = SMod.sector_cg_tensor(a, b, c)
                    record_bool!(rep, "cg_orth", size(C0) == (da, db, dc, 0),
                        "disallowed CG($a,$b,$c) wrong size $(size(C0))")
                end
            end
        end
    else
        a0 = sample_sectors[1]
        cg_threw = try
            SMod.sector_cg_tensor(a0, a0, u); false
        catch e
            e isa ArgumentError
        end
        z_threw = try
            SMod.sector_z_metric(a0); false
        catch e
            e isa ArgumentError
        end
        record_bool!(rep, "anyonic_traits", cg_threw, "sector_cg_tensor did not throw ArgumentError")
        record_bool!(rep, "anyonic_traits", z_threw, "sector_z_metric did not throw ArgumentError")
    end

    # 3. F-symbol Match with CG Recoupling (when has_dense_cg)
    if dense_cg
        for a in f_cg_sectors, b in f_cg_sectors, c in f_cg_sectors
            es = SMod.sector_fusion(a, b)
            fs = SMod.sector_fusion(b, c)
            dset = Set{Any}()
            for e in es, d in SMod.sector_fusion(e, c)
                push!(dset, d)
            end
            da = round(Int, SMod.sector_dim(a))
            db = round(Int, SMod.sector_dim(b))
            dc = round(Int, SMod.sector_dim(c))
            for d in dset
                dd = round(Int, SMod.sector_dim(d))
                R_trees = Dict{Any, Array{ComplexF64, 5}}()
                for f in fs
                    Nafd = SMod.sector_Nsymbol(a, f, d)
                    Nafd > 0 || continue
                    Nbcf = SMod.sector_Nsymbol(b, c, f)
                    df = round(Int, SMod.sector_dim(f))
                    Cbc = ComplexF64.(SMod.sector_cg_tensor(b, c, f))
                    Caf = ComplexF64.(SMod.sector_cg_tensor(a, f, d))
                    Cbc_m = reshape(permutedims(Cbc, (1, 2, 4, 3)), db * dc * Nbcf, df)
                    Caf_m = reshape(permutedims(Caf, (2, 1, 3, 4)), df, da * dd * Nafd)
                    R6 = reshape(Cbc_m * Caf_m, db, dc, Nbcf, da, dd, Nafd)
                    R_trees[f] = reshape(permutedims(R6, (4, 1, 2, 5, 3, 6)), da, db, dc, dd, Nbcf * Nafd)
                end

                for e in es
                    Necd = SMod.sector_Nsymbol(e, c, d)
                    Necd > 0 || continue
                    Nabe = SMod.sector_Nsymbol(a, b, e)
                    de = round(Int, SMod.sector_dim(e))
                    Cab = ComplexF64.(SMod.sector_cg_tensor(a, b, e))
                    Cec = ComplexF64.(SMod.sector_cg_tensor(e, c, d))
                    Cab_m = reshape(permutedims(Cab, (1, 2, 4, 3)), da * db * Nabe, de)
                    Cec_m = reshape(Cec, de, dc * dd * Necd)
                    L6 = reshape(Cab_m * Cec_m, da, db, Nabe, dc, dd, Necd)
                    L5 = reshape(permutedims(L6, (1, 2, 4, 5, 3, 6)), da, db, dc, dd, Nabe * Necd)

                    L_rec = zeros(ComplexF64, da, db, dc, dd, Nabe * Necd)
                    for (f, R5) in R_trees
                        F4 = _as_F4(S, a, b, c, d, e, f)
                        Fmat = reshape(F4, Nabe * Necd, size(R5, 5))
                        R_flat = reshape(R5, da * db * dc * dd, size(R5, 5))
                        L_rec .+= reshape(R_flat * transpose(Fmat), da, db, dc, dd, Nabe * Necd)
                    end
                    record_check!(rep, "F_vs_cg", maximum(abs.(L5 - L_rec)),
                        "F-symbol CG recoupling mismatch for (a=$a,b=$b,c=$c,d=$d,e=$e)")
                end
            end
        end
    end

    # 4. F-symbol Unitarity
    for a in hexagon_sectors, b in hexagon_sectors, c in hexagon_sectors
        es = SMod.sector_fusion(a, b)
        fs = SMod.sector_fusion(b, c)
        dset = Set{Any}()
        for e in es, d in SMod.sector_fusion(e, c)
            push!(dset, d)
        end
        for d in dset
            row_offsets = Tuple{Any, Int, Int, Int}[]
            nrow = 0
            for e in es
                n1 = SMod.sector_Nsymbol(a, b, e)
                n2 = SMod.sector_Nsymbol(e, c, d)
                if n1 > 0 && n2 > 0
                    push!(row_offsets, (e, n1, n2, nrow))
                    nrow += n1 * n2
                end
            end
            col_offsets = Tuple{Any, Int, Int, Int}[]
            ncol = 0
            for f in fs
                n3 = SMod.sector_Nsymbol(b, c, f)
                n4 = SMod.sector_Nsymbol(a, f, d)
                if n3 > 0 && n4 > 0
                    push!(col_offsets, (f, n3, n4, ncol))
                    ncol += n3 * n4
                end
            end
            record_bool!(rep, "F_unitary", nrow == ncol,
                "F matrix not square ($nrow x $ncol) for ($a,$b,$c -> $d)")
            (nrow == ncol && nrow > 0) || continue
            Fmat = zeros(ComplexF64, nrow, ncol)
            for (e, n1, n2, ro) in row_offsets, (f, n3, n4, co) in col_offsets
                F4 = _as_F4(S, a, b, c, d, e, f)
                Fmat[(ro + 1):(ro + n1 * n2), (co + 1):(co + n3 * n4)] .= reshape(F4, n1 * n2, n3 * n4)
            end
            record_check!(rep, "F_unitary", maximum(abs.(Fmat' * Fmat - I(nrow))),
                "F^† F != I for ($a,$b,$c -> $d)")
            record_check!(rep, "F_unitary", maximum(abs.(Fmat * Fmat' - I(nrow))),
                "F F^† != I for ($a,$b,$c -> $d)")
        end
    end

    # 5. Pentagon Equation
    for a in pentagon_sectors, b in pentagon_sectors, c in pentagon_sectors, d in pentagon_sectors
        fs_ab = SMod.sector_fusion(a, b)
        ks_bc = SMod.sector_fusion(b, c)
        hs_cd = SMod.sector_fusion(c, d)
        for f in fs_ab
            SMod.sector_dim(f) <= max_pentagon_dim || continue
            n_abf = SMod.sector_Nsymbol(a, b, f)
            for g in SMod.sector_fusion(f, c)
                SMod.sector_dim(g) <= max_pentagon_dim || continue
                n_fcg = SMod.sector_Nsymbol(f, c, g)
                for e in SMod.sector_fusion(g, d)
                    SMod.sector_dim(e) <= max_pentagon_dim || continue
                    n_gde = SMod.sector_Nsymbol(g, d, e)
                    for h in hs_cd
                        SMod.sector_dim(h) <= max_pentagon_dim || continue
                        n_cdh = SMod.sector_Nsymbol(c, d, h)
                        n_fhe = SMod.sector_Nsymbol(f, h, e)
                        for l in SMod.sector_fusion(b, h)
                            SMod.sector_dim(l) <= max_pentagon_dim || continue
                            n_bhl = SMod.sector_Nsymbol(b, h, l)
                            n_ale = SMod.sector_Nsymbol(a, l, e)
                            n_ale > 0 || continue

                            LHS = zeros(ComplexF64, n_abf, n_fcg, n_gde, n_cdh, n_bhl, n_ale)
                            if n_fhe > 0
                                _pentagon_lhs!(LHS, _as_F4(S, f, c, d, e, g, h), _as_F4(S, a, b, h, e, f, l))
                            end

                            RHS = zeros(ComplexF64, n_abf, n_fcg, n_gde, n_cdh, n_bhl, n_ale)
                            for k in ks_bc
                                n_bck = SMod.sector_Nsymbol(b, c, k)
                                n_akg = SMod.sector_Nsymbol(a, k, g)
                                n_kdl = SMod.sector_Nsymbol(k, d, l)
                                (n_bck > 0 && n_akg > 0 && n_kdl > 0) || continue
                                _pentagon_rhs_add!(RHS,
                                    _as_F4(S, a, b, c, g, f, k),
                                    _as_F4(S, a, k, d, e, g, l),
                                    _as_F4(S, b, c, d, l, k, h))
                            end
                            record_check!(rep, "pentagon", maximum(abs.(LHS - RHS)),
                                "Pentagon failed for (a=$a,b=$b,c=$c,d=$d,e=$e,f=$f,g=$g,h=$h,l=$l)")
                        end
                    end
                end
            end
        end
    end

    # 6. R-symbol Match with CG Swap, Unitarity, Ribbon Identity
    cg_set = Set(cg_sectors)
    for a in sample_sectors, b in sample_sectors
        pa, pb = SMod.fermion_parity(a), SMod.fermion_parity(b)
        fsign = isodd(pa * pb) ? -1.0 : 1.0
        for c in SMod.sector_fusion(a, b)
            N = SMod.sector_Nsymbol(a, b, c)
            R_ab = _as_R2(S, a, b, c)
            R_ba = _as_R2(S, b, a, c)
            record_bool!(rep, "R_unitary", size(R_ab) == (N, N), "R($a,$b,$c) wrong size")
            record_check!(rep, "R_unitary", maximum(abs.(R_ab' * R_ab - I(N))),
                "R($a,$b,$c) not unitary")

            ribbon_phase = ComplexF64(SMod.sector_twist(c)) /
                           (ComplexF64(SMod.sector_twist(a)) * ComplexF64(SMod.sector_twist(b)))
            record_check!(rep, "ribbon", maximum(abs.(R_ab * R_ba - ribbon_phase * I(N))),
                "Ribbon identity R(a,b,c)*R(b,a,c) != (θ_c/(θ_a θ_b)) I for ($a,$b,$c)")

            if dense_cg && (a in cg_set) && (b in cg_set)
                Cab = ComplexF64.(SMod.sector_cg_tensor(a, b, c))
                Cba = ComplexF64.(SMod.sector_cg_tensor(b, a, c))
                Cba_swapped = permutedims(Cba, (2, 1, 3, 4))
                da, db, dc, _ = size(Cab)
                lhs_cg = fsign .* reshape(Cab, da * db * dc, N)
                rhs_cg = reshape(Cba_swapped, da * db * dc, N) * transpose(R_ab)
                record_check!(rep, "R_vs_cg", maximum(abs.(lhs_cg - rhs_cg)),
                    "R-symbol CG swap mismatch for ($a,$b -> $c)")
            end
        end
    end

    # 7. Both Hexagon Equations (over-braid, under-braid, and F^† form)
    for a in hexagon_sectors, b in hexagon_sectors, c in hexagon_sectors
        es = SMod.sector_fusion(a, b)
        fs = SMod.sector_fusion(b, c)
        gs = SMod.sector_fusion(a, c)
        for e in es
            n_abe = SMod.sector_Nsymbol(a, b, e)
            R_ab_e = _as_R2(S, a, b, e)
            Rinv_ab_e = adjoint(_as_R2(S, b, a, e))
            for d in SMod.sector_fusion(e, c)
                n_ecd = SMod.sector_Nsymbol(e, c, d)
                for g in gs
                    n_bgd = SMod.sector_Nsymbol(b, g, d)
                    n_bgd > 0 || continue
                    n_cag = SMod.sector_Nsymbol(c, a, g)
                    F_bac = _as_F4(S, b, a, c, d, e, g)
                    R_ac_g = _as_R2(S, a, c, g)
                    Rinv_ac_g = adjoint(_as_R2(S, c, a, g))

                    LHS1 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                    LHS2 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                    _hex_lhs!(LHS1, LHS2, R_ab_e, Rinv_ab_e, F_bac, R_ac_g, Rinv_ac_g)

                    RHS1 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                    RHS2 = zeros(ComplexF64, n_abe, n_ecd, n_cag, n_bgd)
                    for f in fs
                        (SMod.sector_Nsymbol(b, c, f) > 0 && SMod.sector_Nsymbol(a, f, d) > 0) || continue
                        _hex_rhs_add!(RHS1, RHS2,
                            _as_F4(S, a, b, c, d, e, f),
                            _as_R2(S, a, f, d),
                            adjoint(_as_R2(S, f, a, d)),
                            _as_F4(S, b, c, a, d, f, g))
                    end
                    record_check!(rep, "hexagon1", maximum(abs.(LHS1 - RHS1)),
                        "Hexagon 1 failed for (a=$a,b=$b,c=$c,d=$d,e=$e,g=$g)")
                    record_check!(rep, "hexagon2", maximum(abs.(LHS2 - RHS2)),
                        "Hexagon 2 failed for (a=$a,b=$b,c=$c,d=$d,e=$e,g=$g)")
                end
            end
        end

        for f in fs
            n_bcf = SMod.sector_Nsymbol(b, c, f)
            R_bc_f = _as_R2(S, b, c, f)
            for d in SMod.sector_fusion(a, f)
                n_afd = SMod.sector_Nsymbol(a, f, d)
                for g in gs
                    n_gbd = SMod.sector_Nsymbol(g, b, d)
                    n_gbd > 0 || continue
                    n_cag = SMod.sector_Nsymbol(c, a, g)
                    RHS_p = zeros(ComplexF64, n_bcf, n_afd, n_cag, n_gbd)
                    _hex2p_rhs!(RHS_p, R_bc_f, _as_F4(S, a, c, b, d, g, f), _as_R2(S, a, c, g))

                    LHS_p = zeros(ComplexF64, n_bcf, n_afd, n_cag, n_gbd)
                    for e in es
                        (SMod.sector_Nsymbol(a, b, e) > 0 && SMod.sector_Nsymbol(e, c, d) > 0) || continue
                        _hex2p_lhs_add!(LHS_p,
                            _as_F4(S, a, b, c, d, e, f),
                            _as_R2(S, e, c, d),
                            _as_F4(S, c, a, b, d, g, e))
                    end
                    record_check!(rep, "hexagon2_prime", maximum(abs.(LHS_p - RHS_p)),
                        "Hexagon 2' failed for (a=$a,b=$b,c=$c,d=$d,f=$f,g=$g)")
                end
            end
        end
    end

    # 8. A-symbol and B-symbol Identities (F/FS, Unitarity, Double-Bend, CG+Z)
    for a in sample_sectors, b in sample_sectors
        abar = SMod.sector_dual(a)
        bbar = SMod.sector_dual(b)
        da_f, db_f = SMod.sector_dim(a), SMod.sector_dim(b)
        kappa_a = ComplexF64(SMod.sector_fs_phase(a))
        kappa_b = ComplexF64(SMod.sector_fs_phase(b))

        for c in SMod.sector_fusion(a, b)
            dc_f = SMod.sector_dim(c)
            N = SMod.sector_Nsymbol(a, b, c)
            A = _as_A2(S, a, b, c)
            B = _as_B2(S, a, b, c)

            F_A = reshape(_as_F4(S, abar, a, b, b, u, c), N, N)
            A_exp = sqrt(da_f * db_f / dc_f) .* conj.(kappa_a .* F_A)
            record_check!(rep, "AB_vs_F", maximum(abs.(A - A_exp)),
                "A-symbol != default F formula for ($a,$b -> $c)")

            F_B = reshape(_as_F4(S, a, b, bbar, a, c, u), N, N)
            B_exp = sqrt(da_f * db_f / dc_f) .* F_B
            record_check!(rep, "AB_vs_F", maximum(abs.(B - B_exp)),
                "B-symbol != default F formula for ($a,$b -> $c)")

            record_check!(rep, "AB_unitary", maximum(abs.(A * A' - I(N))),
                "A-symbol not unitary for ($a,$b -> $c)")
            record_check!(rep, "AB_unitary", maximum(abs.(B * B' - I(N))),
                "B-symbol not unitary for ($a,$b -> $c)")

            A_back = _as_A2(S, abar, c, b)
            B_back = _as_B2(S, c, bbar, a)
            record_check!(rep, "AB_double_bend", maximum(abs.(A * conj.(A_back) - conj(kappa_a) * I(N))),
                "Double left-bend A(a,b,c)*conj(A(abar,c,b)) != conj(κ_a) I for ($a,$b -> $c)")
            record_check!(rep, "AB_double_bend", maximum(abs.(B * conj.(B_back) - conj(kappa_b) * I(N))),
                "Double right-bend B(a,b,c)*conj(B(c,bbar,a)) != conj(κ_b) I for ($a,$b -> $c)")

            if dense_cg && (a in cg_set) && (b in cg_set)
                Cab = ComplexF64.(SMod.sector_cg_tensor(a, b, c))
                Za = ComplexF64.(SMod.sector_z_metric(a))
                Zb = ComplexF64.(SMod.sector_z_metric(b))
                C_acb = ComplexF64.(SMod.sector_cg_tensor(abar, c, b))
                C_cba = ComplexF64.(SMod.sector_cg_tensor(c, bbar, a))

                record_check!(rep, "AB_vs_cg",
                    _check_left_bend_err(Cab, Za, A, C_acb, sqrt(dc_f / db_f)),
                    "Left-bend A-symbol CG+Z mismatch for ($a,$b -> $c)")
                record_check!(rep, "AB_vs_cg",
                    _check_right_bend_err(Cab, Zb, B, C_cba, sqrt(dc_f / da_f)),
                    "Right-bend B-symbol CG+Z mismatch for ($a,$b -> $c)")
            end
        end
    end

    return rep
end

# ------------------------------------------------------------------------------
# Run Exhaustive Verification Across ALL Sector Types
# ------------------------------------------------------------------------------

function run_report!(reports::Vector{SectorReport}, f::Function)
    ts = time()
    rep = f()
    dt = time() - ts
    st = rep.failed == 0 ? "PASS" : "FAIL"
    @printf("  %-30s | %9d | %7d | %11.3e | %5.2fs | %s\n",
        rep.name, rep.passed, rep.failed, rep.max_err, dt, st)
    flush(stdout)
    push!(reports, rep)
    return rep
end

function main()
    t0 = time()
    reports = SectorReport[]

    println("=" ^ 90)
    println("SymmetriesGPU Exhaustive Sector Verification (tolerance <= $(TOL))")
    println("=" ^ 90)
    @printf("  %-30s | %9s | %7s | %11s | %6s | %s\n", "Sector Class", "Passed", "Failed", "Max Error", "Time", "Status")
    println("-" ^ 90)
    flush(stdout)

    # 1. TrivialSector
    run_report!(reports, () -> verify_sector_type(
        "TrivialSector", SMod.TrivialSector, [SMod.TrivialSector()]
    ))

    # 2. ZNSector{2}, ZNSector{3}, ZNSector{4}
    for N in (2, 3, 4)
        secs = [SMod.ZNSector{N}(q) for q in 0:(N - 1)]
        run_report!(reports, () -> verify_sector_type("ZNSector{$N}", SMod.ZNSector{N}, secs))
    end

    # 3. U1Sector (-2..2)
    u1_secs = [SMod.U1Sector(q) for q in -2:2]
    run_report!(reports, () -> verify_sector_type("U1Sector", SMod.U1Sector, u1_secs))

    # 4. FermionParity (Z2^f)
    fp_secs = [SMod.FermionParity(0), SMod.FermionParity(1)]
    run_report!(reports, () -> begin
        rep_fp = verify_sector_type("FermionParity", SMod.FermionParity, fp_secs)
        f0, f1 = SMod.FermionParity(0), SMod.FermionParity(1)
        record_check!(rep_fp, "fermion_specific", abs(SMod.sector_Rsymbol(f1, f1, f0) - (-1.0)),
            "R(1,1,0) != -1")
        record_check!(rep_fp, "fermion_specific", abs(SMod.sector_twist(f1) - (-1.0)),
            "twist(1) != -1")
        record_bool!(rep_fp, "fermion_specific", SMod.braiding_style(SMod.FermionParity) isa SMod.Fermionic,
            "braiding_style != Fermionic()")
        record_bool!(rep_fp, "fermion_specific", SMod.fermion_parity(f0) == 0 && SMod.fermion_parity(f1) == 1,
            "fermion_parity wrong")
        rep_fp
    end)

    # 5. SU2Sector (j = 0, 1/2, 1, 3/2, 2)
    su2_secs = [SMod.SU2Sector(tj) for tj in 0:4]
    run_report!(reports, () -> verify_sector_type(
        "SU2Sector", SMod.SU2Sector, su2_secs;
        pentagon_sectors = su2_secs[1:4]
    ))

    # 6. O2Sector / CU1Sector (0+, 0-, doublets m = 1/2, 1, 3/2, 2)
    o2_secs = [
        SMod.O2Sector(0, 0),
        SMod.O2Sector(0, 1),
        SMod.O2Sector(1, 2),
        SMod.O2Sector(2, 2),
        SMod.O2Sector(3, 2),
        SMod.O2Sector(4, 2),
    ]
    run_report!(reports, () -> begin
        rep_o2 = verify_sector_type(
            "O2Sector (CU1Sector)", SMod.O2Sector, o2_secs;
            pentagon_sectors = [SMod.O2Sector(0, 0), SMod.O2Sector(0, 1), SMod.O2Sector(2, 2), SMod.O2Sector(4, 2)]
        )
        record_bool!(rep_o2, "alias", SMod.CU1Sector === SMod.O2Sector, "CU1Sector !== O2Sector")
        rep_o2
    end)

    # 7. DihedralSector{3} (D3/S3) and DihedralSector{4} (D4)
    d3_secs = SMod.all_dihedral_sectors(SMod.DihedralSector{3})
    run_report!(reports, () -> begin
        rep_d3 = verify_sector_type("DihedralSector{3} (D3/S3)", SMod.DihedralSector{3}, d3_secs)
        record_bool!(rep_d3, "alias", SMod.D3Sector === SMod.DihedralSector{3} && SMod.S3Sector === SMod.DihedralSector{3},
            "D3/S3 aliases mismatch")
        rep_d3
    end)

    d4_secs = SMod.all_dihedral_sectors(SMod.DihedralSector{4})
    run_report!(reports, () -> begin
        rep_d4 = verify_sector_type("DihedralSector{4} (D4)", SMod.DihedralSector{4}, d4_secs)
        record_bool!(rep_d4, "alias", SMod.D4Sector === SMod.DihedralSector{4}, "D4 alias mismatch")
        rep_d4
    end)

    # 8. SO4Sector (small spins)
    so4_secs = [
        SMod.SO4Sector(0, 0),
        SMod.SO4Sector(1, 1),
        SMod.SO4Sector(2, 0),
        SMod.SO4Sector(0, 2),
        SMod.SO4Sector(2, 2),
    ]
    run_report!(reports, () -> verify_sector_type(
        "SO4Sector", SMod.SO4Sector, so4_secs;
        f_cg_sectors = so4_secs[1:4],
        pentagon_sectors = so4_secs[1:4]
    ))

    # 9. SU3Sector: (0,0), (1,0), (0,1), (1,1)=adjoint, (2,0), (0,2)
    su3_1  = SMod.SU3Sector(0, 0)
    su3_3  = SMod.SU3Sector(1, 0)
    su3_3b = SMod.SU3Sector(0, 1)
    su3_8  = SMod.SU3Sector(1, 1)
    su3_6  = SMod.SU3Sector(2, 0)
    su3_6b = SMod.SU3Sector(0, 2)
    su3_all = [su3_1, su3_3, su3_3b, su3_8, su3_6, su3_6b]
    su3_core = [su3_1, su3_3, su3_3b, su3_8]

    run_report!(reports, () -> begin
        rep_su3 = verify_sector_type(
            "SU3Sector", SMod.SU3Sector, su3_all;
            cg_sectors = su3_all,
            f_cg_sectors = su3_core,
            hexagon_sectors = su3_core,
            pentagon_sectors = su3_core,
            max_pentagon_dim = 10.0
        )
        record_bool!(rep_su3, "su3_mult", SMod.sector_Nsymbol(su3_8, su3_8, su3_8) == 2,
            "N^8_{8,8} != 2 (got $(SMod.sector_Nsymbol(su3_8, su3_8, su3_8)))")
        record_bool!(rep_su3, "su3_mult", SMod.fusion_style(SMod.SU3Sector) isa SMod.GenericFusion,
            "SU3 fusion_style != GenericFusion()")
        let F_all8 = _as_F4(SMod.SU3Sector, su3_8, su3_8, su3_8, su3_8, su3_8, su3_8)
            record_bool!(rep_su3, "su3_mult", size(F_all8) == (2, 2, 2, 2),
                "F(8,8,8,8,8,8) size != (2,2,2,2), got $(size(F_all8))")
            LHS = zeros(ComplexF64, 2, 2, 2, 2, 2, 2)
            _pentagon_lhs!(LHS, F_all8, F_all8)
            RHS = zeros(ComplexF64, 2, 2, 2, 2, 2, 2)
            for k in SMod.sector_fusion(su3_8, su3_8)
                SMod.sector_Nsymbol(su3_8, su3_8, k) > 0 || continue
                _pentagon_rhs_add!(RHS,
                    _as_F4(SMod.SU3Sector, su3_8, su3_8, su3_8, su3_8, su3_8, k),
                    _as_F4(SMod.SU3Sector, su3_8, k, su3_8, su3_8, su3_8, su3_8),
                    _as_F4(SMod.SU3Sector, su3_8, su3_8, su3_8, su3_8, k, su3_8))
            end
            record_check!(rep_su3, "su3_mult", maximum(abs.(LHS - RHS)),
                "SU(3) all-adjoint (8,8,8,8,8,8,8,8,8) pentagon with N=2 failed")
        end
        rep_su3
    end)

    # 10. FibonacciAnyon
    fib_secs = [SMod.FibonacciAnyon(:I), SMod.FibonacciAnyon(:τ)]
    run_report!(reports, () -> begin
        rep_fib = verify_sector_type("FibonacciAnyon", SMod.FibonacciAnyon, fib_secs)
        record_bool!(rep_fib, "anyonic_traits", SMod.has_dense_cg(SMod.FibonacciAnyon) == false,
            "Fibonacci has_dense_cg != false")
        record_bool!(rep_fib, "anyonic_traits", SMod.braiding_style(SMod.FibonacciAnyon) isa SMod.Anyonic,
            "Fibonacci braiding_style != Anyonic()")
        rep_fib
    end)

    # 11. IsingAnyon
    ising_secs = [SMod.IsingAnyon(:I), SMod.IsingAnyon(:σ), SMod.IsingAnyon(:ψ)]
    run_report!(reports, () -> begin
        rep_ising = verify_sector_type("IsingAnyon", SMod.IsingAnyon, ising_secs)
        record_bool!(rep_ising, "anyonic_traits", SMod.has_dense_cg(SMod.IsingAnyon) == false,
            "Ising has_dense_cg != false")
        record_bool!(rep_ising, "anyonic_traits", SMod.braiding_style(SMod.IsingAnyon) isa SMod.Anyonic,
            "Ising braiding_style != Anyonic()")
        rep_ising
    end)

    # 12. ProductSector aliases
    fn_secs = [SMod.FermionNumber(q) for q in -1:2]
    run_report!(reports, () -> begin
        rep_fn = verify_sector_type("Product: FermionNumber", SMod.FermionNumber, fn_secs)
        record_bool!(rep_fn, "fermion_specific", SMod.braiding_style(SMod.FermionNumber) isa SMod.Fermionic,
            "FermionNumber not Fermionic")
        record_check!(rep_fn, "fermion_specific",
            abs(SMod.sector_Rsymbol(SMod.FermionNumber(1), SMod.FermionNumber(1), SMod.FermionNumber(2)) - (-1.0)),
            "FermionNumber R(1,1,2) != -1")
        rep_fn
    end)

    fs_secs = [SMod.FermionSpin(0), SMod.FermionSpin(1), SMod.FermionSpin(2)]
    run_report!(reports, () -> begin
        rep_fs = verify_sector_type("Product: FermionSpin", SMod.FermionSpin, fs_secs)
        record_bool!(rep_fs, "fermion_specific", SMod.braiding_style(SMod.FermionSpin) isa SMod.Fermionic,
            "FermionSpin not Fermionic")
        record_check!(rep_fs, "fermion_specific",
            abs(SMod.sector_Rsymbol(SMod.FermionSpin(1), SMod.FermionSpin(1), SMod.FermionSpin(0)) - 1.0),
            "FermionSpin R(1/2,1/2 -> 0) != +1")
        record_check!(rep_fs, "fermion_specific",
            abs(SMod.sector_Rsymbol(SMod.FermionSpin(1), SMod.FermionSpin(1), SMod.FermionSpin(2)) - (-1.0)),
            "FermionSpin R(1/2,1/2 -> 1) != -1")
        rep_fs
    end)

    ha_secs = [
        SMod.HubbardAbelian(0, 0),
        SMod.HubbardAbelian(1, 0),
        SMod.HubbardAbelian(0, 1),
        SMod.HubbardAbelian(1, 1),
    ]
    run_report!(reports, () -> begin
        rep_ha = verify_sector_type("Product: HubbardAbelian", SMod.HubbardAbelian, ha_secs)
        record_bool!(rep_ha, "fermion_specific", SMod.braiding_style(SMod.HubbardAbelian) isa SMod.Fermionic,
            "HubbardAbelian not Fermionic")
        record_check!(rep_ha, "fermion_specific",
            abs(SMod.sector_Rsymbol(SMod.HubbardAbelian(1, 0), SMod.HubbardAbelian(0, 1), SMod.HubbardAbelian(1, 1)) - (-1.0)),
            "HubbardAbelian R((1,0),(0,1)->(1,1)) != -1")
        rep_ha
    end)

    hsu2_secs = [
        SMod.HubbardSU2(0, 0),
        SMod.HubbardSU2(1, 1),
        SMod.HubbardSU2(2, 0),
        SMod.HubbardSU2(-1, 1),
    ]
    run_report!(reports, () -> begin
        rep_hsu2 = verify_sector_type("Product: HubbardSU2", SMod.HubbardSU2, hsu2_secs)
        record_bool!(rep_hsu2, "fermion_specific", SMod.braiding_style(SMod.HubbardSU2) isa SMod.Fermionic,
            "HubbardSU2 not Fermionic")
        record_check!(rep_hsu2, "fermion_specific",
            abs(SMod.sector_Rsymbol(SMod.HubbardSU2(1, 1), SMod.HubbardSU2(1, 1), SMod.HubbardSU2(2, 0)) - 1.0),
            "HubbardSU2 R((1,1/2),(1,1/2)->(2,0)) != +1")
        record_check!(rep_hsu2, "fermion_specific",
            abs(SMod.sector_Rsymbol(SMod.HubbardSU2(1, 1), SMod.HubbardSU2(1, 1), SMod.HubbardSU2(2, 2)) - (-1.0)),
            "HubbardSU2 R((1,1/2),(1,1/2)->(2,1)) != -1")
        rep_hsu2
    end)

    hso4_secs = [
        SMod.HubbardSO4(SMod.FermionParity(0), SMod.SO4Sector(0, 0)),
        SMod.HubbardSO4(SMod.FermionParity(1), SMod.SO4Sector(1, 1)),
        SMod.HubbardSO4(SMod.FermionParity(0), SMod.SO4Sector(2, 0)),
        SMod.HubbardSO4(SMod.FermionParity(0), SMod.SO4Sector(0, 2)),
    ]
    run_report!(reports, () -> begin
        rep_hso4 = verify_sector_type(
            "Product: HubbardSO4", SMod.HubbardSO4, hso4_secs;
            pentagon_sectors = hso4_secs[1:3]
        )
        record_bool!(rep_hso4, "fermion_specific", SMod.braiding_style(SMod.HubbardSO4) isa SMod.Fermionic,
            "HubbardSO4 not Fermionic")
        record_check!(rep_hso4, "fermion_specific",
            abs(SMod.sector_twist(hso4_secs[2]) - (-1.0)),
            "HubbardSO4 twist(1, (1/2,1/2)) != -1")
        rep_hso4
    end)

    z2su2_secs = [
        SMod.Z2SU2(0, 0),
        SMod.Z2SU2(1, 0),
        SMod.Z2SU2(0, 1),
        SMod.Z2SU2(1, 1),
        SMod.Z2SU2(0, 2),
    ]
    run_report!(reports, () -> begin
        rep_z2su2 = verify_sector_type(
            "Product: Z2SU2", SMod.Z2SU2, z2su2_secs;
            pentagon_sectors = z2su2_secs[1:4]
        )
        record_bool!(rep_z2su2, "bosonic_specific", SMod.braiding_style(SMod.Z2SU2) isa SMod.Bosonic,
            "Z2SU2 not Bosonic")
        rep_z2su2
    end)

    FSU3 = SMod.deligne_product(SMod.FermionParity, SMod.SU3Sector)
    fsu3_secs = [
        FSU3(SMod.FermionParity(0), su3_1),
        FSU3(SMod.FermionParity(1), su3_3),
        FSU3(SMod.FermionParity(1), su3_3b),
        FSU3(SMod.FermionParity(0), su3_8),
    ]
    run_report!(reports, () -> begin
        rep_fsu3 = verify_sector_type(
            "Product: FermionParity ⊠ SU3", FSU3, fsu3_secs;
            cg_sectors = fsu3_secs[1:3],
            f_cg_sectors = fsu3_secs[1:3],
            hexagon_sectors = fsu3_secs[1:3],
            pentagon_sectors = fsu3_secs[1:3],
            max_pentagon_dim = 8.0
        )
        record_bool!(rep_fsu3, "generic_product", SMod.fusion_style(FSU3) isa SMod.GenericFusion,
            "FermionParity ⊠ SU3 not GenericFusion")
        record_bool!(rep_fsu3, "generic_product", SMod.braiding_style(FSU3) isa SMod.Fermionic,
            "FermionParity ⊠ SU3 not Fermionic")
        # Also explicitly check multiplicity 2 in ProductSector (0,8) ⊗ (0,8) -> (0,8)
        p8 = fsu3_secs[4]
        record_bool!(rep_fsu3, "generic_product", SMod.sector_Nsymbol(p8, p8, p8) == 2,
            "N^{(0,8)}_{(0,8),(0,8)} != 2")
        record_bool!(rep_fsu3, "generic_product", size(SMod.sector_Fsymbol(p8, p8, p8, p8, p8, p8)) == (2, 2, 2, 2),
            "Product F(8,8,8,8,8,8) wrong shape")
        record_bool!(rep_fsu3, "generic_product", size(SMod.sector_Rsymbol(p8, p8, p8)) == (2, 2),
            "Product R(8,8,8) wrong shape")
        rep_fsu3
    end)

    Z2Fib = SMod.deligne_product(SMod.ZNSector{2}, SMod.FibonacciAnyon)
    z2fib_secs = [
        Z2Fib(SMod.ZNSector{2}(0), SMod.FibonacciAnyon(:I)),
        Z2Fib(SMod.ZNSector{2}(1), SMod.FibonacciAnyon(:I)),
        Z2Fib(SMod.ZNSector{2}(0), SMod.FibonacciAnyon(:τ)),
        Z2Fib(SMod.ZNSector{2}(1), SMod.FibonacciAnyon(:τ)),
    ]
    run_report!(reports, () -> begin
        rep_z2fib = verify_sector_type("Product: Z2 ⊠ Fibonacci", Z2Fib, z2fib_secs)
        record_bool!(rep_z2fib, "anyonic_traits", SMod.has_dense_cg(Z2Fib) == false,
            "Z2 ⊠ Fibonacci has_dense_cg != false")
        record_bool!(rep_z2fib, "anyonic_traits", SMod.braiding_style(Z2Fib) isa SMod.Anyonic,
            "Z2 ⊠ Fibonacci braiding_style != Anyonic()")
        rep_z2fib
    end)

    # Summary Footer
    elapsed = time() - t0
    total_passed = sum(r.passed for r in reports)
    total_failed = sum(r.failed for r in reports)
    global_max_err = maximum(r.max_err for r in reports)

    println("-" ^ 90)
    @printf("  %-30s | %9d | %7d | %11.3e | %5.2fs | %s\n",
        "TOTAL", total_passed, total_failed, global_max_err, elapsed,
        total_failed == 0 ? "PASS" : "FAIL")
    println("=" ^ 90)

    if total_failed > 0
        println("\nFAILURE DETAILS:")
        for r in reports
            isempty(r.failures) && continue
            println("\n--- $(r.name) ($(r.failed) failed) ---")
            for msg in r.failures
                println("  ", msg)
            end
        end
        exit(1)
    else
        println("\nALL $(total_passed) CHECKS PASSED (max error = $(@sprintf("%.3e", global_max_err)) <= $(TOL)).")
    end
end

main()
