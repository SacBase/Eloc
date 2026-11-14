#ifndef ELOC_BATCHED_H
#define ELOC_BATCHED_H

// Computes rbm_energy_kernel's per-sample reduction (see eloc_batched.cu) -
// shared by launch_batched_eloc and the independent-weights eloc path in
// eloc_batched_independent.cu, which needs the same rbm_energy values but
// doesn't touch the dense weight matrix at all.
void launch_rbm_energy_reduction(const float *d_weighted_sum,
                                 float *d_rbm_energy,
                                 int nhidden,
                                 int nsteps,
                                 int block_size,
                                 int shared_memory_size);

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
                         int shared_memory_size);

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
                             int shared_memory_size);

#endif