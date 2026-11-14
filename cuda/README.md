# CUDA reference: `eloc_batched.cu`

## Mapping to `eloc.py` + `nqs_helpers.py` / README.md

| Math / Python (`eloc.py`, `nqs_helpers.py`) | CUDA (`eloc_batched.cu`) |
|---|---|
| `s`, one spin configuration | `samples + sample_index * nspins` — one of a batch |
| `W`, `b` | `weights` (see layout note below); bias is pre-folded into `weighted_sum` |
| `theta` (`logpsi`'s pre-activation) | `weighted_sum`, precomputed on the host/by an earlier kernel per sample |
| `logpsi_s` | `rbm_energy_per_sample[sample_index]`, precomputed once per sample by `rbm_energy_kernel` |
| bond loop `for k in range(bonds.shape[0])` | one CUDA thread per bond: `tid < 2 * nspins` (`bonds` holds `2*nspins` entries — both bond directions, one per site, for a periodic square lattice, see `square_lattice_bonds` in `../nqs_helpers.py`) |
| `delta_theta_pair_flip`: `delta_theta[h] = 2*W[i,h]*s[i] + 2*W[j,h]*s[j]` | `flip_sum = 2*weights[bond_1 + h*nspins]*spin_1 + 2*weights[bond_2 + h*nspins]*spin_2` |
| `E_loc -= 2*exp(logpsi_s_prime - logpsi_s)` | `local_energy -= 2.0f * expf(flipped_rbm_energy - rbm_energy)` |
| final reduction over bonds | block-level shared-memory reduction + `atomicAdd` into `elocs[sample_index]` |

## Calling it from Python

`../sampling_cuda.py` calls the kernel through
[ctypes](https://docs.python.org/3/library/ctypes.html), with no extra
dependencies:

- **`eloc_python.cu`** exports `eloc_cuda(...)` with `extern "C"` linkage. It
  takes *host* arrays, copies them to the GPU, runs `launch_batched_eloc`,
  copies `E_loc` back and frees everything. It returns a `cudaError_t`
  (0 = success) instead of aborting; `eloc_cuda_error_string(code)` gives
  the message, which Python raises as a `RuntimeError`.
- **θ is computed on the host** (`b + samples @ W` in NumPy), as the kernel
  expects it precomputed.
- **`cuda_utils.h`** is a minimal stand-in for the production header (only
  `CUDA_CHECK`), so that `eloc_batched.cu` builds here unchanged.
- Python declares `argtypes`/`restype` with `np.ctypeslib.ndpointer`, so an
  array with the wrong dtype, rank or memory layout is rejected before it
  reaches C. Python owns all host memory.

Build (no GPU needed; change `-arch` in the `Makefile` for other hardware):

```bash
make -C cuda    # nvcc -O3 -arch=sm_89 -shared -Xcompiler -fPIC -> cuda/libeloc.so
```

## What it adds beyond the Python reference

- **Batching**: computes `E_loc` for many samples in one kernel launch —
  `eloc.py` only handles one spin configuration at a time.
- **Precision**: weights/activations are `float` (`float32`); the running
  sums use **Kahan compensated summation** (`term`/`y`/`t`/`compensation`)
  to control float32 rounding error over many hidden units, then
  accumulate into a `double` per sample.
- **Weight layout**: `weights[bond + hidden_index * nspins]` is `W`
  transposed and flattened row-major over hidden units — i.e. the same
  matrix as `W.T`, so `W[i, h]` is stored at `weights[i + h * nspins]`.
