#!/usr/bin/env python
"""§4.2 / figs. 4–5 — CMU high-five shared MRD (Matlab ``demHighFiveDemonstration.m``).

Defaults match hsvargplvm experiment 9 (``demHighFiveHsvargplvm9.mat``):

* ``Q = [12, 6]``, inducing capped at N (=78)
* ``initSNR = [100, 1000]``
* ``initVardistIters = 800``, ``itNo = [500, 500, 1000, 1000]``
  (a shortened schedule relative to the 18k-iteration logged Matlab run)

Loads ``demHighFiveHgplvm1.mat`` (subjects A/B) and compares ARD / shared
latents to the stored hgplvm reference spaces when present.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import deepgp

from _common import (
    add_common_args,
    ard_weights,
    dominant_dims,
    ensure_outdir,
    linear_r2,
    optimize_matlab_schedule,
    optimize_staged,
    rbf_bias,
    save_or_show,
)
from _matlab_data import (
    HIGHFIVE_INIT_SNR,
    HIGHFIVE_INIT_VARDIST_ITERS,
    HIGHFIVE_IT_NO,
    HIGHFIVE_Q,
    load_highfive,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--q1", type=int, default=None, help="Shared-layer latent dim (Matlab: 12).")
    p.add_argument("--q2", type=int, default=None, help="Top-layer latent dim (Matlab: 6).")
    p.add_argument("--num-inducing", type=int, default=None, help="Matlab: 100 (capped at N).")
    p.add_argument(
        "--snr",
        type=float,
        nargs=2,
        default=None,
        help="Initial SNR (data layer, top). Default: Matlab 100 1000.",
    )
    p.add_argument("--iters-fixed", type=int, default=None, help="Only used with --no-matlab-schedule.")
    p.add_argument("--iters-free", type=int, default=None, help="Only used with --no-matlab-schedule.")
    p.add_argument(
        "--no-matlab-schedule",
        action="store_true",
        help="Use a short fix-then-free schedule instead of the Matlab staging.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    outdir = ensure_outdir(args.outdir)

    np.random.seed(args.seed)
    data = load_highfive()
    YA, YB = data["YA"].copy(), data["YB"].copy()
    # Matlab demos typically leave high-five channels un-normalised (normaliseData=0);
    # we still centre/scale jointly-ish per view for numerical stability under GPy.
    YA = (YA - YA.mean(0)) / (YA.std() + 1e-12)
    YB = (YB - YB.mean(0)) / (YB.std() + 1e-12)
    print(f"Loaded demHighFiveHgplvm1: YA={YA.shape} YB={YB.shape}")

    if args.quick:
        q1, q2 = 4, 3
        num_inducing = 15
        snr = [100.0, 1000.0]
        vardist_iters, it_no = 40, [80, 80]
    else:
        q1, q2 = HIGHFIVE_Q
        num_inducing = YA.shape[0]
        snr = list(HIGHFIVE_INIT_SNR)
        vardist_iters, it_no = HIGHFIVE_INIT_VARDIST_ITERS, list(HIGHFIVE_IT_NO)

    q1 = args.q1 or q1
    q2 = args.q2 or q2
    num_inducing = args.num_inducing or num_inducing
    if args.snr is not None:
        snr = list(args.snr)
    print(f"Q=({q1},{q2}) M={num_inducing} SNR={snr}")

    m = deepgp.DeepGP(
        [[YA.shape[1], YB.shape[1]], q1, q2],
        [YA, YB],
        kernels=[[rbf_bias(q1), rbf_bias(q1)], rbf_bias(q2)],
        num_inducing=num_inducing,
        back_constraint=False,
        inits="PCA",
    )
    if args.no_matlab_schedule:
        iters_fixed = args.iters_fixed if args.iters_fixed is not None else (40 if args.quick else 200)
        iters_free = args.iters_free if args.iters_free is not None else (80 if args.quick else 1500)
        optimize_staged(m, iters_fixed, iters_free, messages=args.messages)
    else:
        optimize_matlab_schedule(
            m,
            snr=snr,
            vardist_iters=vardist_iters,
            it_no=it_no,
            messages=args.messages,
        )
    print(f"MRD DeepGP ELBO: {float(m.log_likelihood()):.3f}")

    for i, view in enumerate(m.layers[0].views):
        w = ard_weights(view.kern)
        print(f"View {i} ARD (1/lengthscale): {np.array2string(w, precision=3)}")
    print(f"Top ARD: {np.array2string(ard_weights(m.layers[-1].kern), precision=3)}")

    if "Xparent" in data:
        Xs = np.asarray(m.layers[0].X.mean)
        Xt = np.asarray(m.layers[-1].X.mean)
        Yc = np.hstack([YA, YB])
        U, S, _ = np.linalg.svd(Yc - Yc.mean(0), full_matrices=False)
        pca2 = U[:, :2] * S[:2]
        dt = dominant_dims(ard_weights(m.layers[-1].kern), k=2)
        d0 = dominant_dims(ard_weights(m.layers[0].views[0].kern), k=2)
        d1 = dominant_dims(ard_weights(m.layers[0].views[1].kern), k=2)
        print(
            "REFERENCE AGREEMENT (linear R^2 of Matlab latents on ours)  "
            f"parent: top-2 ARD dims {linear_r2(Xt[:, dt], data['Xparent']):.3f}, "
            f"all top dims {linear_r2(Xt, data['Xparent']):.3f}, PCA(2) {linear_r2(pca2, data['Xparent']):.3f} | "
            f"child1: {linear_r2(Xs[:, d0], data['Xchild1']):.3f} child2: {linear_r2(Xs[:, d1], data['Xchild2']):.3f}"
        )
        a0, a1 = ard_weights(m.layers[0].views[0].kern), ard_weights(m.layers[0].views[1].kern)
        on = lambda w: set(np.where(w > 0.25 * w.max())[0].tolist())
        print(
            f"ACTIVE shared dims (>25% of max ARD): view0 {sorted(on(a0))} view1 {sorted(on(a1))} "
            f"overlap {sorted(on(a0) & on(a1))}"
        )

    if not args.no_plot or outdir:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
        for i, view in enumerate(m.layers[0].views):
            w = ard_weights(view.kern)
            axes[i].bar(np.arange(1, len(w) + 1), w)
            axes[i].set_title(f"view {i} ARD (fY)")
            axes[i].set_xlabel("shared dim")
        w_top = ard_weights(m.layers[-1].kern)
        axes[2].bar(np.arange(1, len(w_top) + 1), w_top)
        axes[2].set_title("top ARD (fX)")
        fig.suptitle("High-five MRD ARD (fig. 4 style)")
        fig.tight_layout()
        save_or_show(fig, outdir, "highfive_ard.png", args.no_plot)

        Xshare = np.asarray(m.layers[0].X.mean)
        Xtop = np.asarray(m.layers[-1].X.mean)
        d_share = dominant_dims(ard_weights(m.layers[0].views[0].kern), k=2)
        d_top = dominant_dims(ard_weights(m.layers[-1].kern), k=2)

        fig2, axes = plt.subplots(1, 2, figsize=(8, 3.5))
        axes[0].plot(Xshare[:, d_share[0]], Xshare[:, d_share[1]], ".-")
        axes[0].set_title("DeepGP shared (dominant)")
        axes[1].plot(Xtop[:, d_top[0]], Xtop[:, d_top[1]], ".-")
        axes[1].set_title("DeepGP top (dominant)")
        fig2.suptitle("Latent projections (fig. 5 style)")
        fig2.tight_layout()
        save_or_show(fig2, outdir, "highfive_latents.png", args.no_plot)

        if "Xparent" in data:
            fig3, axes = plt.subplots(1, 3, figsize=(10, 3.2))
            axes[0].plot(data["Xparent"][:, 0], data["Xparent"][:, 1], ".-")
            axes[0].set_title("hgplvm Xparent (ref)")
            axes[1].plot(data["Xchild1"][:, 0], data["Xchild1"][:, 1], ".-")
            axes[1].set_title("hgplvm Xchild1 (ref)")
            axes[2].plot(data["Xchild2"][:, 0], data["Xchild2"][:, 1], ".-")
            axes[2].set_title("hgplvm Xchild2 (ref)")
            fig3.suptitle("Reference latents from demHighFiveHgplvm1.mat")
            fig3.tight_layout()
            save_or_show(fig3, outdir, "highfive_hgplvm_ref.png", args.no_plot)

    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(main())
