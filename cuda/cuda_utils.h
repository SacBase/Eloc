#pragma once

// Minimal stand-in for the production `cuda_utils.h`
// (ultrafast_intel_interop/samplers/cuda/pairing-parallel-gpu/src/cuda/utils/),
// which also pulls in cuBLAS/cuSOLVER. eloc_batched.cu only needs CUDA_CHECK,
// so this lets it build standalone while staying identical to production.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime_api.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = call;                                              \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr,                                                   \
                    "[CUDA ERROR] %s (%d)\n  at %s:%d\n",                     \
                    cudaGetErrorString(err_), err_, __FILE__, __LINE__);      \
            fflush(stderr);                                                   \
            std::abort();                                                     \
        }                                                                     \
    } while (0)
