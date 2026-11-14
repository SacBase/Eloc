// C entry point for calling the batched Eloc kernel (eloc_batched.cu) from
// Python via ctypes, see ../sampling_cuda.py.
//
// All arrays are HOST arrays owned by the caller; this function copies them
// to the GPU, runs the kernel, copies the local energies back and frees all
// GPU memory before returning. It returns a cudaError_t (0 = success) instead
// of aborting, so Python can raise an exception with eloc_cuda_error_string.

#include <cuda_runtime.h>

#include "eloc_batched.h"

extern "C" const char *eloc_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

extern "C" int eloc_cuda(const float *W_T,     // (M, N): W transposed, row-major
                         const float *samples, // (n_samples, N): +-1 spins
                         const float *theta,   // (n_samples, M): b + s @ W per sample
                         const int *bonds,     // (2N, 2): site pairs, flattened
                         double *elocs,        // (n_samples,): output E_loc
                         int nspins,
                         int nhidden,
                         int n_samples) {
    const int nbonds = 2 * nspins;  // the kernel assumes a periodic square lattice
    const int block_size = 256;     // power of two, required by the block reduction
    const int blocks_per_sample = (nbonds + block_size - 1) / block_size;  // one thread per bond
    const int shared_memory_size = block_size * sizeof(double);

    float *d_weights = nullptr, *d_samples = nullptr, *d_theta = nullptr, *d_logpsi = nullptr;
    int *d_bonds = nullptr;
    double *d_elocs = nullptr;
    cudaError_t err;

    // Allocate GPU buffers (d_logpsi is filled by the kernel: log psi(s) per sample).
    if ((err = cudaMalloc(&d_weights, sizeof(float) * nhidden * nspins))) goto cleanup;
    if ((err = cudaMalloc(&d_samples, sizeof(float) * n_samples * nspins))) goto cleanup;
    if ((err = cudaMalloc(&d_theta, sizeof(float) * n_samples * nhidden))) goto cleanup;
    if ((err = cudaMalloc(&d_logpsi, sizeof(float) * n_samples))) goto cleanup;
    if ((err = cudaMalloc(&d_bonds, sizeof(int) * nbonds * 2))) goto cleanup;
    if ((err = cudaMalloc(&d_elocs, sizeof(double) * n_samples))) goto cleanup;

    // Copy inputs host -> device; zero the output, the kernel atomicAdds into it.
    if ((err = cudaMemcpy(d_weights, W_T, sizeof(float) * nhidden * nspins, cudaMemcpyHostToDevice))) goto cleanup;
    if ((err = cudaMemcpy(d_samples, samples, sizeof(float) * n_samples * nspins, cudaMemcpyHostToDevice))) goto cleanup;
    if ((err = cudaMemcpy(d_theta, theta, sizeof(float) * n_samples * nhidden, cudaMemcpyHostToDevice))) goto cleanup;
    if ((err = cudaMemcpy(d_bonds, bonds, sizeof(int) * nbonds * 2, cudaMemcpyHostToDevice))) goto cleanup;
    if ((err = cudaMemset(d_elocs, 0, sizeof(double) * n_samples))) goto cleanup;

    // Run the kernel and wait for it, so execution errors surface here.
    launch_batched_eloc(d_weights, d_samples, d_bonds, d_theta, d_logpsi, d_elocs,
                        nspins, nhidden, n_samples, block_size, blocks_per_sample,
                        shared_memory_size);
    if ((err = cudaGetLastError())) goto cleanup;
    if ((err = cudaDeviceSynchronize())) goto cleanup;

    // Copy the result device -> host.
    err = cudaMemcpy(elocs, d_elocs, sizeof(double) * n_samples, cudaMemcpyDeviceToHost);

cleanup:
    cudaFree(d_weights);
    cudaFree(d_samples);
    cudaFree(d_theta);
    cudaFree(d_logpsi);
    cudaFree(d_bonds);
    cudaFree(d_elocs);
    return static_cast<int>(err);
}
