"""Shared building blocks for the NQS reference kernels (`eloc.py`, `sampling.py`).

The RBM wavefunction and the lookup-table trick, plus small helpers to build
inputs (lattice bonds, random or pre-trained weights, spin configurations).

Notation, matching README.md symbol-for-symbol:

    s, s_prime     spin configuration s (+-1 valued, shape (N,)) and a flipped s'
    N, M           number of spins, number of hidden units (M = alpha*N)
    W, b           RBM weights W_ih (shape (N, M)) and biases b_h (shape (M,))
    theta          pre-activation theta_h = b_h + sum_i W_ih s_i
    theta_prime    theta' for s'
    delta_theta    theta - theta' for a two-spin flip
    gamma          prefactor in log psi (0.5 throughout)
    logpsi_s       log psi(s)
"""

import os

from numba import njit
import numpy as np

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "weights")


# ---------------------------------------------------------------------------
# The RBM wavefunction
# ---------------------------------------------------------------------------


@njit
def logpsi_from_theta(theta, gamma=0.5):
    """log psi = gamma * sum_h log(2 cosh(theta_h))."""
    return gamma * np.sum(np.log(2 * np.cosh(theta)))


@njit
def logpsi(s, W, b, gamma=0.5):
    """log(psi(s)) for the RBM ansatz, along with theta and its activation.

    theta_h = b_h + sum_i W_ih * s_i
    log psi(s) = gamma * sum_h log(2 cosh(theta_h))
    """
    M = W.shape[1]
    theta = np.zeros(M, dtype=np.float64)
    for h in range(M):
        acc = 0.0
        for i in range(s.shape[0]):
            acc += s[i] * W[i, h]
        theta[h] = acc + b[h]

    activation = 2 * np.cosh(theta)
    logpsi_s = logpsi_from_theta(theta, gamma)
    return logpsi_s, theta, activation


@njit
def delta_theta_pair_flip(s, i, j, W):
    """theta - theta' when spins i and j of s are both flipped.

    Only the two flipped spins change the sum over i in theta_h, so
    delta_theta_h = 2 W_ih s_i + 2 W_jh s_j -- O(M) instead of O(N*M).
    This is the lookup-table update shared by Eloc (flip a bond) and
    Metropolis-Hastings sampling (propose a spin exchange).
    """
    return 2 * W[i, :] * s[i] + 2 * W[j, :] * s[j]


# ---------------------------------------------------------------------------
# Inputs: lattice, weights, spin configurations
# ---------------------------------------------------------------------------


def square_lattice_bonds(Lx, Ly, periodic=True):
    """Nearest-neighbour bonds of an Lx*Ly square lattice, 0-indexed sites.

    Site (x, y) is flattened to index y * Lx + x (x fastest-varying), and
    bonds are returned as all x-bonds followed by all y-bonds. This matches
    UltraFast.jl's `Lattice.LatticeConfig` (`InitLattice_` in
    `Lattice/Heisenberg_lattice.jl`) for the periodic, Lx > 2 and Ly > 2
    case.
    """
    def index(x, y):
        return y * Lx + x

    bonds_x = []
    for y in range(Ly):
        for x in range(Lx):
            if periodic or x + 1 < Lx:
                bonds_x.append((index(x, y), index((x + 1) % Lx, y)))

    bonds_y = []
    for y in range(Ly):
        for x in range(Lx):
            if periodic or y + 1 < Ly:
                bonds_y.append((index(x, y), index(x, (y + 1) % Ly)))

    return np.array(bonds_x + bonds_y, dtype=np.int64)


def random_rbm(N, alpha, seed=0, scale=0.001):
    """A random RBM (W, b) with the shapes eloc expects, for smoke tests
    and benchmarking."""
    rng = np.random.default_rng(seed)
    M = N * alpha
    W = rng.normal(scale=scale, size=(N, M))
    b = rng.normal(scale=scale, size=M)
    return W, b


def load_trained_rbm(N, alpha, data_dir=WEIGHTS_DIR):
    """Load a real, trained RBM (W, b) -- a physically meaningful
    (state, W, b) input to check eloc against, not just a random one.

    Reads `Ising_{N}_{alpha}_ti_J.csv`/`..._ti_h.csv` and applies the same
    slice as the original numba_eloc.py: the raw CSVs store the full
    network parameters, and only a (N, M) block of the weight matrix and
    the first M entries of the bias vector are the RBM weights/biases
    eloc.py expects (M = alpha*N).
    """
    M = alpha * N
    W_full = np.genfromtxt(
        os.path.join(data_dir, f"Ising_{N}_{alpha}_ti_J.csv"), delimiter=",", dtype=np.float64
    )
    b_full = np.genfromtxt(
        os.path.join(data_dir, f"Ising_{N}_{alpha}_ti_h.csv"), delimiter=",", dtype=np.float64
    )
    W = W_full[M : M + N, :M].copy()
    b = b_full[:M].copy()
    return W, b


def random_state(N, seed=0):
    """A random +-1 configuration (any magnetization)."""
    rng = np.random.default_rng(seed)
    return (rng.integers(low=0, high=2, size=N) * 2 - 1).astype(np.float64)


@njit
def random_state_in_sector(N, magnetization=0):
    """A random +-1 configuration with sum(s) = magnetization, shuffled.

    It has (N + magnetization) / 2 spins up and the rest down, so
    magnetization must have the same parity as N and |magnetization| <= N.
    The default, magnetization = 0, is the sector of the Heisenberg ground
    state.

    Uses numba's global random state, so seed it with np.random.seed inside
    the calling @njit function.
    """
    if abs(magnetization) > N or (N + magnetization) % 2 != 0:
        raise ValueError("magnetization must satisfy |m| <= N and have the parity of N")
    n_up = (N + magnetization) // 2
    s = -np.ones(N, dtype=np.float64)
    s[:n_up] = 1.0
    return np.random.permutation(s)
