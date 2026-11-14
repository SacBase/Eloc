"""Generation of random RBM for local energy calculations."""

import sys
import numpy as np

def random_weights(N, alpha, seed=0, scale=0.001):
    rng = np.random.default_rng(seed)
    M = N * alpha
    W = rng.normal(scale=scale, size=(N, M))
    return W

def random_bias(N, alpha, seed=0, scale=0.001):
    rng = np.random.default_rng(seed)
    M = N * alpha
    b = rng.normal(scale=scale, size=M)
    return b

if __name__ == "__main__":
    args = sys.argv
    alpha, L, runs, seed = int(args[1]), int(args[2]), int(args[3]), int(args[4])

    N = L * L 

    W = random_weights(N, alpha, seed=seed)
    b = random_bias(N, alpha, seed=seed)


    np.savetxt(f"data/weights/weights_{N}_{alpha}_ti_J.csv", W, fmt="%.18e", delimiter=",")
    np.savetxt(f"data/weights/weights_{N}_{alpha}_ti_h.csv", b, fmt="%.18e", delimiter=",")

