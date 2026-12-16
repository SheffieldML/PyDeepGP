#!/usr/bin/env python
"""§4.3 / figs. 6–8 — USPS {0,1,6} (Matlab ``demUsps.m`` / ``demDigitsDemonstration.m``).

Matches experiment 19 in ``demDigitsDemonstration.m``:

* ``dataMerge = 'vercat2'`` (50 each of digits 0, 6, 1)
* ``H = 5``, ``Q = {15, 12, 10, 8, 6}``, ``K = 80``
* ``baseKern = 'rbfardjit'`` → RBF ARD + Bias
* ``initSNR = {70, 100, 300, 2000, 3000}``
* ``initVardistIters = 500``, ``itNo = [3000, 3000]``

Reports the ELBO, ARD scales, and leave-one-out 1-NN error **at every layer**
(ARD-retained dims and the top-2 ARD dims), as in the Matlab NN block.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

import numpy as np

import deepgp

from _common import (
    add_common_args,
    ard_weights,
    dominant_dims,
    ensure_outdir,
    nearest_neighbour_error,
    optimize_matlab_schedule,
    optimize_staged,
    print_ard,
    rbf_bias,
    retained_dims,
    save_or_show,
)
from _matlab_data import (
    USPS_DEPTH_Q,
    USPS_INIT_SNR,
    USPS_INIT_VARDIST_ITERS,
    USPS_IT_NO,
    USPS_K,
    USPS_Q,
    load_usps_vercat2,
)


def depth_dimensions(depth: int, data_dim: int) -> List[int]:
    if depth not in USPS_DEPTH_Q:
        raise ValueError(f"depth must be in {sorted(USPS_DEPTH_Q)}")
    return [data_dim] + list(USPS_DEPTH_Q[depth])


def layer_nn_errors(model: deepgp.DeepGP, labels: np.ndarray) -> List[tuple]:
    """Per-layer 1-NN as in ``demDigitsDemonstration.m`` (retained ARD | top-2)."""
    rows = []
    for h, layer in enumerate(model.layers):
        X = np.asarray(layer.X.mean)
        w = ard_weights(layer.kern)
        keep = retained_dims(w)
        top2 = dominant_dims(w, k=min(2, X.shape[1]))
        err_q, rate_q = nearest_neighbour_error(X[:, keep], labels)
        err_2, rate_2 = nearest_neighbour_error(X[:, top2], labels)
        rows.append((h, keep, top2, err_q, rate_q, err_2, rate_2))
        print(
            f"  layer {h}: 1-NN retained-{len(keep)}D dims {keep}: "
            f"{err_q}/{X.shape[0]} ({rate_q:.3%}) | "
            f"2-D dims {top2}: {err_2}/{X.shape[0]} ({rate_2:.3%})"
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument(
        "--compare-depths",
        type=int,
        nargs="+",
        default=None,
        metavar="H",
        help="Optional bake-off across truncated depths (not the paper demo). "
        "Default without this flag: train the H=5 model only.",
    )
    p.add_argument("--per-class", type=int, default=50)
    p.add_argument("--num-inducing", type=int, default=USPS_K)
    p.add_argument(
        "--no-matlab-schedule",
        action="store_true",
        help="Use the short fix-then-free schedule instead of demUsps staging.",
    )
    return p


def train_one(
    Y: np.ndarray,
    q_list: List[int],
    num_inducing: int,
    snr: List[float],
    vardist_iters: int,
    it_no: List[int],
    use_matlab: bool,
    messages: bool,
) -> deepgp.DeepGP:
    dims = [Y.shape[1]] + list(q_list)
    m = deepgp.DeepGP(
        dims,
        Y,
        kernels=[rbf_bias(q) for q in q_list],
        num_inducing=num_inducing,
        back_constraint=False,
        inits="PCA",
    )
    if use_matlab:
        optimize_matlab_schedule(
            m,
            snr=snr[: len(q_list)],
            vardist_iters=vardist_iters,
            it_no=it_no,
            messages=messages,
        )
    else:
        optimize_staged(m, it_no[0] if it_no else 500, it_no[-1] if it_no else 3000, messages=messages)
    return m


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    outdir = ensure_outdir(args.outdir)

    np.random.seed(args.seed)
    # Match Matlab randn('seed', 1e5) used in the demonstration load path when not overridden.
    if args.seed == 42 and not args.quick:
        np.random.seed(100000)

    per_class = 20 if args.quick else args.per_class
    num_inducing = 25 if args.quick else args.num_inducing
    use_matlab = not args.no_matlab_schedule
    if args.quick:
        vardist_iters, it_no = 40, [80, 80]
        snr = [70.0, 100.0, 300.0, 200.0, 300.0]
    else:
        vardist_iters, it_no = USPS_INIT_VARDIST_ITERS, list(USPS_IT_NO)
        snr = list(USPS_INIT_SNR)

    Y, labels = load_usps_vercat2(per_class=per_class)
    Y = Y - Y.mean(0)
    Y = Y / (Y.std() + 1e-12)
    print(f"USPS vercat2-style: Y={Y.shape}, classes={sorted(set(labels.tolist()))}")

    depths = args.compare_depths
    if depths is None:
        # Paper demo: one H=5 stack.
        q_runs = [(5, list(USPS_Q if not args.quick else [max(2, q // 2) for q in USPS_Q]))]
    else:
        q_runs = []
        for depth in depths:
            q = list(USPS_DEPTH_Q[depth])
            if args.quick:
                q = [max(2, qi // 2) for qi in q]
            q_runs.append((depth, q))

    results = []
    models = {}
    for depth, q_list in q_runs:
        print(f"\n=== H={depth}  Q={q_list}  K={num_inducing}  SNR={snr[: len(q_list)]} ===")
        print(
            f"  schedule: initVardistIters={vardist_iters if use_matlab else 0}, "
            f"itNo={it_no if use_matlab else 'staged'}"
        )
        m = train_one(
            Y,
            q_list,
            num_inducing,
            snr,
            vardist_iters,
            it_no,
            use_matlab,
            args.messages,
        )
        bound = float(m.log_likelihood())
        print(f"ELBO (log_likelihood)={bound:.3f}")
        print_ard(m)
        print("Per-layer 1-NN (Matlab demDigitsDemonstration):")
        nn_rows = layer_nn_errors(m, labels)
        top_err = nn_rows[-1][3]
        results.append((depth, bound, nn_rows, top_err))
        models[depth] = m

    print("\nSummary")
    print("H      ELBO       top-layer 1-NN (retained)")
    for depth, bound, nn_rows, top_err in results:
        n = Y.shape[0]
        print(f"{depth:5d}  {bound:9.3f}  {top_err:3d}/{n}")

    deepest = max(models)
    m = models[deepest]
    if not args.no_plot or outdir:
        import matplotlib.pyplot as plt

        fig2, axes = plt.subplots(1, len(m.layers), figsize=(3.0 * len(m.layers), 3))
        if len(m.layers) == 1:
            axes = [axes]
        for i, layer in enumerate(m.layers):
            w = ard_weights(layer.kern)
            axes[i].bar(np.arange(1, len(w) + 1), w)
            axes[i].set_title(f"layer {i}")
        fig2.suptitle("ARD scales (fig. 6 style)")
        fig2.tight_layout()
        save_or_show(fig2, outdir, "usps_ard.png", args.no_plot)

        # Scatter of each layer's top-2 ARD dims (class labels).
        colors = {0: "C0", 1: "C1", 6: "C2"}
        markers = {0: "o", 1: "s", 6: "^"}
        fig, axes = plt.subplots(1, len(m.layers), figsize=(3.2 * len(m.layers), 3.2))
        if len(m.layers) == 1:
            axes = [axes]
        for i, layer in enumerate(m.layers):
            X = np.asarray(layer.X.mean)
            d = dominant_dims(ard_weights(layer.kern), k=min(2, X.shape[1]))
            ax = axes[i]
            for lab in (0, 1, 6):
                mask = labels == lab
                if d[0] == d[-1]:
                    ax.scatter(X[mask, d[0]], np.zeros(mask.sum()), c=colors[lab], marker=markers[lab], s=28, label=str(lab))
                else:
                    ax.scatter(X[mask, d[0]], X[mask, d[1]], c=colors[lab], marker=markers[lab], s=28, label=str(lab))
            ax.set_title(f"layer {i} dims {d}")
            if i == 0:
                ax.legend()
        fig.suptitle(f"USPS latents (H={deepest})")
        fig.tight_layout()
        save_or_show(fig, outdir, "usps_latents_per_layer.png", args.no_plot)

        if len(results) > 1:
            fig3, ax = plt.subplots(figsize=(5, 3.5))
            ax.plot([r[0] for r in results], [r[1] for r in results], "o-", label="ELBO")
            ax.set_xlabel("H")
            ax.set_ylabel("ELBO")
            ax2 = ax.twinx()
            ax2.plot([r[0] for r in results], [r[3] for r in results], "s--", color="C1", label="top 1-NN")
            ax2.set_ylabel("top-layer 1-NN mistakes")
            ax.set_title("Optional depth bake-off")
            fig3.tight_layout()
            save_or_show(fig3, outdir, "usps_depth.png", args.no_plot)

    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(main())
