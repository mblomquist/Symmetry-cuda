using Test
using SymmetryCUDA

const TEST_FILTER = lowercase(strip(get(ENV, "SYMMETRY_TEST_FILTER", "")))

function should_run_suite(name::String)
    isempty(TEST_FILTER) && return true
    return occursin(TEST_FILTER, lowercase(name))
end

@testset "SymmetryCUDA Verification Suite" begin
    if should_run_suite("sectors")
        @testset "Sectors" begin
            include("test_sectors.jl")
        end
    end
    if should_run_suite("tensors")
        @testset "Tensors & Contractions" begin
            include("test_tensors.jl")
        end
    end
    if should_run_suite("dmrg")
        @testset "DMRG & MPI Real-Space Parallel" begin
            include("test_dmrg.jl")
        end
    end
end
