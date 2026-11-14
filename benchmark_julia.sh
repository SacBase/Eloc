#!/bin/bash

#SBATCH --account=csmpi
#SBATCH --partition=csmpi_fpga_long
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:0
#SBATCH --time=10:00:00
#SBATCH --output=results/slurm/julia-%j.out
#SBATCH --error=results/slurm/julia-%j.err

JULIA_PKG_USE_CLI_GIT=true julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. benchmark_eloc.jl