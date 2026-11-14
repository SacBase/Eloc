"""
Tiny Eloc benchmark on random weights and random spin states, Julia counterpart of
benchmark_eloc.py. Times UltraFast.jl's own Eloc (`Eloc_sequential`, pinned in
Manifest.toml to the `dynamics` branch) on `ExperimentalFTIRBM`, the lookup-table RBM
used in CPU training (ExperimentalFastTranslationInvariantRBM.jl, copied from the
ultrafast-intel-bench project).

    julia --project=. -e 'using Pkg; Pkg.instantiate()'
    julia --project=. benchmark_eloc.jl

The model's independent weights are drawn from N(0, 0.1^2), spins uniformly +-1, and the
same inputs timed MEASURED_RUNS times after WARMUP_RUNS untimed runs (which also trigger
JIT compilation). log psi(s) of every sample is computed beforehand and not timed: in
training it comes from the sampler.

Every timed call becomes one row of results/benchmark_eloc_julia.csv, in the same
columns as benchmark_eloc.py, with mode = "julia".
"""

using Printf
using Random
using Statistics: median
using UltraFast
using UltraFast.Hamiltonians: Heisenberg, Eloc_parallel
using UltraFast.Models: set_weights!, wavefunction_value

include("ExperimentalFastTranslationInvariantRBM.jl")

const ALPHAS = [2]
const LS = [32, 48]
const N_SAMPLES = 1024
const WARMUP_RUNS = 3
const MEASURED_RUNS = 7

const RESULTS_DIR = joinpath(@__DIR__, "results")
const COLUMNS = "alpha,L,nspins,nhidden,nsamples,mode,run_index,warmup_runs,measured_runs,runtime_ms"

"""Random (H, model, states, logpsis): independent weights from N(0, 0.1^2), spins uniformly +-1."""
function random_inputs(L, alpha, n_samples)
    lattice = LatticeConfig(Lx = L, Ly = L)
    H = Heisenberg(lattice = lattice)
    model = ExperimentalFTIRBM(lattice, alpha)
    Random.seed!(0)
    set_weights!(model, 0.1 .* randn(alpha * (L * L + 1)))
    Random.seed!(1)
    states = rand([-1, 1], L * L, n_samples)
    logpsis = [wavefunction_value(model, states[:, k]) for k in 1:n_samples]
    return H, model, states, logpsis
end

"""Wall times of MEASURED_RUNS calls f(args...) in ms, after WARMUP_RUNS untimed calls."""
function run_times_ms(f, args...)
    for _ in 1:WARMUP_RUNS
        f(args...)
    end
    return [1e3 * @elapsed(f(args...)) for _ in 1:MEASURED_RUNS]
end

"""One CSV row per timed call; print the median of the cell."""
function record(io, alpha, L, n_samples, mode, times)
    for (run_index, t) in enumerate(times)
        println(io, join([alpha, L, L * L, alpha * L * L, n_samples, mode,
                          run_index, WARMUP_RUNS, MEASURED_RUNS, @sprintf("%.6f", t)], ","))
    end
    flush(io)
    m = median(times)
    @printf("alpha=%d L=%2d nsamples=%5d %6s: %12.3f ms/call %10.5f ms/sample\n",
            alpha, L, n_samples, mode, m, m / n_samples)
end

function main()
    mkpath(RESULTS_DIR)
    path = joinpath(RESULTS_DIR, "benchmark_eloc_julia.csv")
    println("writing $path")
    open(path, "w") do io
        println(io, COLUMNS)
        for alpha in ALPHAS, L in LS
            H, model, states, logpsis = random_inputs(L, alpha, N_SAMPLES)
            @assert all(isfinite, Eloc_parallel(H, model, states, logpsis))
            record(io, alpha, L, N_SAMPLES, "julia", run_times_ms(Eloc_parallel, H, model, states, logpsis))
        end
    end
end

main()
