"""Multi-seed check of MRD factorisation with the doubly stochastic model.

Two views share one factor; each has one private factor. Per seed we measure
  recovery: for each true factor, the best |correlation| with any latent dimension;
  leakage:  the ARD relevance (normalised 1/lengthscale^2) a view puts on the latent dimension
            that best matches the *other* view's private factor (0 is clean, 1/3 is uniform);
  own:      the relevance a view puts on the shared plus its own private dimension.
Usage: python mrd_doubly_stochastic_seeds.py [seeds] [steps]
"""
import sys
import numpy as np
from deepgp.models.uncollapsed import DoublyStochasticDeepGP


def run(seed, steps, bc):
    rng = np.random.RandomState(seed)
    N = 120
    ph = rng.uniform(0, 2 * np.pi, 3)
    t = np.linspace(0, 1, N)
    shared = np.sin(8 * t + ph[0])
    pa = np.cos(20 * t + ph[1])
    pb = np.sign(np.sin(13 * t + ph[2])) * 0.8
    A = np.stack([shared, pa], 1).dot(rng.randn(2, 6)) + 0.05 * rng.randn(N, 6)
    B = np.stack([shared, pb], 1).dot(rng.randn(2, 5)) + 0.05 * rng.randn(N, 5)
    m = DoublyStochasticDeepGP([[6, 5], 3], [A, B], None, num_inducing=20, noise_var=0.05,
                               seed=seed, back_constraint=bc, q_sqrt_x=0.3)
    m.fit_minibatch(steps=steps, batch_size=60, lr=0.02)
    C = np.abs(np.corrcoef(m.latent_mean().T, np.stack([shared, pa, pb]))[:3, 3:])  # dim x factor
    recovery = C.max(0)
    match = C.argmax(0)                                   # latent dim for each factor
    rel = []
    for h in m.heads:
        r = 1. / np.asarray(h.kern.lengthscale.values) ** 2
        rel.append(r / r.sum())
    leak = [rel[0][match[2]], rel[1][match[1]]]
    own = [rel[0][match[0]] + rel[0][match[1]], rel[1][match[0]] + rel[1][match[2]]]
    distinct = len(set(match)) == 3
    return recovery, leak, own, distinct


def main(seeds=10, steps=1500):
    for bc in (False, True):
        rows = [run(s, steps, bc) for s in range(seeds)]
        rec = np.array([r[0] for r in rows]); leak = np.array([r[1] for r in rows])
        own = np.array([r[2] for r in rows]); dist = np.array([r[3] for r in rows])
        print('back_constraint=%s  (%d seeds, %d steps)' % (bc, seeds, steps))
        print('  factor recovery (shared, privA, privB) mean %s min %s'
              % (np.round(rec.mean(0), 2), np.round(rec.min(0), 2)))
        print('  factors on distinct dims: %d/%d' % (dist.sum(), seeds))
        print('  leakage A, B: mean %s median %s max %s' % (np.round(leak.mean(0), 2),
              np.round(np.median(leak, 0), 2), np.round(leak.max(0), 2)))
        print('  own relevance A, B: mean %s' % np.round(own.mean(0), 2))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 1500)
