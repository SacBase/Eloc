#include <assert.h>
#include <limits.h>
#include <math.h>

#include <cuda_runtime.h>
#include <cuda_utils.h>

#include "eloc_batched.h"

namespace {

// Computes rbm_energy = 0.5 * sum_h log(2*cosh(weighted_sum[h])) once per
// sample. One block per sample (no atomics needed - each block owns exactly
// one output slot). This value used to be recomputed redundantly by every
// one of the blocks_per_sample*block_size threads assigned to a sample in
// eloc_batched_kernel below, since it doesn't depend on tid at all.
__global__ void rbm_energy_kernel(const float *weighted_sum,
                                  float *rbm_energy_out,
                                  int nhidden) {
    const int sample_index = blockIdx.x;
    const float *sample_weighted_sum = weighted_sum + sample_index * nhidden;

    extern __shared__ double energy_sums[];
    const int thread_index = threadIdx.x;
    const int threads_per_block = blockDim.x;

    float rbm_energy = 0.0f;
    float rbm_compensation = 0.0f;
    for (int hidden_index = thread_index; hidden_index < nhidden; hidden_index += threads_per_block) {
        const float term = logf(2.0f * coshf(sample_weighted_sum[hidden_index]));
        const float y = term - rbm_compensation;
        const float t = rbm_energy + y;
        rbm_compensation = (t - rbm_energy) - y;
        rbm_energy = t;
    }

    energy_sums[thread_index] = (double)rbm_energy;
    __syncthreads();

    for (int offset = threads_per_block >> 1; offset > 32; offset >>= 1) {
        if (thread_index < offset) {
            energy_sums[thread_index] += energy_sums[thread_index + offset];
        }
        __syncthreads();
    }
    int offset = min(32, threads_per_block >> 1);
    for (; offset > 0; offset >>= 1) {
        if (thread_index < offset) {
            energy_sums[thread_index] += energy_sums[thread_index + offset];
        }
        __syncwarp(0xffffffff);
    }

    if (thread_index == 0) {
        rbm_energy_out[sample_index] = (float)(0.5 * energy_sums[0]);
    }
}

__global__ void eloc_batched_kernel(float *weights,
                                    float *samples,
                                    int *bonds,
                                    float *weighted_sum,
                                    const float *rbm_energy_per_sample,
                                    double *elocs,
                                    int nspins,
                                    int nhidden,
                                    int blocks_per_sample) {

    // The samples are parallized over the grid and each sample has blocks_per_sample blocks to compute the local energy.
    // The sample_index is determined by the block index and the number of blocks per sample.
    //

    const int sample_index = blockIdx.x / blocks_per_sample;
    const int sample_block = blockIdx.x - sample_index * blocks_per_sample; // can also be written as blockIdx.x % blocks_per_sample
    const int tid = sample_block * blockDim.x + threadIdx.x;

    const float *sample_spins = samples + sample_index * nspins;
    const float *sample_weighted_sum = weighted_sum + sample_index * nhidden;
    double *sample_eloc = elocs + sample_index;

    const float rbm_energy = rbm_energy_per_sample[sample_index];

    float local_energy = 0.0f;
    if (tid < 2 * nspins) {
        const int bond_1 = bonds[2 * tid];
        const int bond_2 = bonds[2 * tid + 1];
        const float spin_1 = sample_spins[bond_1];
        const float spin_2 = sample_spins[bond_2];

        local_energy = spin_1 * spin_2;

        if (spin_1 != spin_2) {
            float flipped_rbm_energy = 0.0f;
            float flipped_compensation = 0.0f;
            for (int hidden_index = 0; hidden_index < nhidden; ++hidden_index) {
                const float flip_sum = 2.0f * weights[bond_1 + hidden_index * nspins] * spin_1
                    + 2.0f * weights[bond_2 + hidden_index * nspins] * spin_2;
                const float term = logf(2.0f * coshf(sample_weighted_sum[hidden_index] - flip_sum));
                const float y = term - flipped_compensation;
                const float t = flipped_rbm_energy + y;
                flipped_compensation = (t - flipped_rbm_energy) - y;
                flipped_rbm_energy = t;
            }
            flipped_rbm_energy *= 0.5f;
            local_energy -= 2.0f * expf(flipped_rbm_energy - rbm_energy);
        }
    }

    extern __shared__ double sums[];
    const int thread_index = threadIdx.x;
    const int threads_per_block = blockDim.x;

    sums[thread_index] = (double)local_energy;
    __syncthreads();

    for (int offset = threads_per_block >> 1; offset > 32; offset >>= 1) {
        if (thread_index < offset) {
            sums[thread_index] += sums[thread_index + offset];
        }
        __syncthreads();
    }

    int offset = min(32, threads_per_block >> 1);
    for (; offset > 0; offset >>= 1) {
        if (thread_index < offset) {
            sums[thread_index] += sums[thread_index + offset];
        }
        __syncwarp(0xffffffff);
    }

    if (thread_index == 0) {
        atomicAdd(sample_eloc, sums[0]);
    }
}

// Unlike eloc_batched_kernel above, this still recomputes rbm_energy
// redundantly per-thread - intentionally not updated to match, since this
// path is unreachable from any Julia wrapper in this sampler (dead code).
__global__ void eloc_single_sample_kernel(float *weights,
                                          float *sample_spins,
                                          int *bonds,
                                          float *sample_weighted_sum,
                                          double *sample_eloc,
                                          int nspins,
                                          int nhidden) {

    // blockIdx.x gives the block index within the grid, and threadIdx.x gives the thread index within the block.
    // The blockDim.x gives the number of threads in each block, and gridDim.x gives the total number of blocks in the grid.
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float rbm_energy = 0.0f;
    float rbm_compensation = 0.0f;
    for (int hidden_index = 0; hidden_index < nhidden; ++hidden_index) {
        const float term = logf(2.0f * coshf(sample_weighted_sum[hidden_index]));
        const float y = term - rbm_compensation;
        const float t = rbm_energy + y;
        rbm_compensation = (t - rbm_energy) - y;
        rbm_energy = t;
    }
    rbm_energy *= 0.5f;

    float local_energy = 0.0f;
    if (tid < 2 * nspins) {
        const int bond_1 = bonds[2 * tid];
        const int bond_2 = bonds[2 * tid + 1];
        const float spin_1 = sample_spins[bond_1];
        const float spin_2 = sample_spins[bond_2];

        local_energy = spin_1 * spin_2;

        if (spin_1 != spin_2) {
            float flipped_rbm_energy = 0.0f;
            float flipped_compensation = 0.0f;
            for (int hidden_index = 0; hidden_index < nhidden; ++hidden_index) {
                const float flip_sum = 2.0f * weights[bond_1 + hidden_index * nspins] * spin_1
                    + 2.0f * weights[bond_2 + hidden_index * nspins] * spin_2;
                const float term = logf(2.0f * coshf(sample_weighted_sum[hidden_index] - flip_sum));
                const float y = term - flipped_compensation;
                const float t = flipped_rbm_energy + y;
                flipped_compensation = (t - flipped_rbm_energy) - y;
                flipped_rbm_energy = t;
            }
            flipped_rbm_energy *= 0.5f;
            local_energy -= 2.0f * expf(flipped_rbm_energy - rbm_energy);
        }
    }

    extern __shared__ double sums[];
    const int thread_index = threadIdx.x;
    const int threads_per_block = blockDim.x;

    sums[thread_index] = (double)local_energy;
    __syncthreads();

    for (int offset = threads_per_block >> 1; offset > 32; offset >>= 1) {
        if (thread_index < offset) {
            sums[thread_index] += sums[thread_index + offset];
        }
        __syncthreads();
    }

    int offset = min(32, threads_per_block >> 1);
    for (; offset > 0; offset >>= 1) {
        if (thread_index < offset) {
            sums[thread_index] += sums[thread_index + offset];
        }
        __syncwarp(0xffffffff);
    }

    if (thread_index == 0) {
        atomicAdd(sample_eloc, sums[0]);
    }
}

}  // namespace

void launch_rbm_energy_reduction(const float *d_weighted_sum,
                                 float *d_rbm_energy,
                                 int nhidden,
                                 int nsteps,
                                 int block_size,
                                 int shared_memory_size) {
    assert(nsteps > 0);

    rbm_energy_kernel<<<nsteps, block_size, shared_memory_size>>>(
        d_weighted_sum,
        d_rbm_energy,
        nhidden);
    CUDA_CHECK(cudaGetLastError());
}

void launch_batched_eloc(float *d_weights,
                         float *d_samples,
                         int *d_bonds,
                         float *d_weighted_sum,
                         float *d_rbm_energy,
                         double *d_elocs,
                         int nspins,
                         int nhidden,
                         int nsteps,
                         int block_size,
                         int blocks_per_sample,
                         int shared_memory_size) {
    const long long total_blocks = static_cast<long long>(blocks_per_sample)
        * static_cast<long long>(nsteps);
    assert(total_blocks > 0);
    assert(total_blocks <= INT_MAX);
    assert(nsteps > 0);

    launch_rbm_energy_reduction(d_weighted_sum, d_rbm_energy, nhidden, nsteps, block_size, shared_memory_size);

    eloc_batched_kernel<<<static_cast<unsigned int>(total_blocks), block_size, shared_memory_size>>>(
        d_weights,
        d_samples,
        d_bonds,
        d_weighted_sum,
        d_rbm_energy,
        d_elocs,
        nspins,
        nhidden,
        blocks_per_sample);

    CUDA_CHECK(cudaGetLastError());
}

void launch_non_batched_eloc(float *d_weights,
                             float *d_samples,
                             int *d_bonds,
                             float *d_weighted_sum,
                             double *d_elocs,
                             int nspins,
                             int nhidden,
                             int nsteps,
                             int block_size,
                             int blocks_per_sample,
                             int shared_memory_size) {
    for (int sample_index = 0; sample_index < nsteps; ++sample_index) {
        eloc_single_sample_kernel<<<blocks_per_sample, block_size, shared_memory_size>>>(
            d_weights,
            d_samples + sample_index * nspins,
            d_bonds,
            d_weighted_sum + sample_index * nhidden,
            d_elocs + sample_index,
            nspins,
            nhidden);
    }

    CUDA_CHECK(cudaGetLastError());
}