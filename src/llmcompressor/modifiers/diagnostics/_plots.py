"""Plot helpers shared by ``WeightMetricsModifier`` and ``ActivationProbe``.

Matplotlib is imported lazily inside ``plot_diagnostics`` so that missing
matplotlib does not break the JSON-write path — a warning is logged and
plotting is skipped.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import torch
from loguru import logger

__all__ = ["plot_diagnostics", "downsample_maxabs_2d"]

_TYPE_COLOR = {"attn": "#4c78a8", "mlp": "#f58518", "other": "#54a24b"}


def downsample_maxabs_2d(
    t: torch.Tensor, max_h: int = 128, max_w: int = 128
) -> torch.Tensor:
    """
    Downsample a 2D tensor to at most ``(max_h, max_w)`` using signed
    max-abs pooling: for each output block, return the input element
    with the largest absolute magnitude (keeping its sign).

    Preferred over stride subsampling and average pooling for **outlier
    visualization**: stride subsampling can silently miss outlier
    coordinates, and average pooling attenuates them. Max-abs keeps
    outlier structure intact at the cost of some fine-grained bulk
    detail — the right trade-off for a "where are the extreme values"
    picture.
    """
    if t.dim() != 2:
        return t
    H, W = t.shape
    if H <= max_h and W <= max_w:
        return t.contiguous()
    import torch.nn.functional as F

    x = t.detach().to(torch.float32).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    tgt_h = min(H, max_h)
    tgt_w = min(W, max_w)
    pos = F.adaptive_max_pool2d(x, (tgt_h, tgt_w))
    neg = -F.adaptive_max_pool2d(-x, (tgt_h, tgt_w))
    result = torch.where(pos.abs() >= neg.abs(), pos, neg)
    return result.squeeze(0).squeeze(0).contiguous()


def _load_tensors_pt(path: str | None) -> dict[str, torch.Tensor] | None:
    if not path or not os.path.exists(path):
        return None
    try:
        return torch.load(path, map_location="cpu")
    except Exception as e:  # pragma: no cover
        logger.warning(f"plot_diagnostics: failed to load tensors {path}: {e}")
        return None


def _short_name(name: str) -> str:
    """`model.layers.5.self_attn.q_proj` -> `L5.attn.q`."""
    m = re.search(r"layers\.(\d+)\.(.+)", name)
    if not m:
        return name
    idx, rest = m.group(1), m.group(2)
    rest = rest.replace("self_attn", "attn").replace("_proj", "")
    return f"L{idx}.{rest}"


def _module_type(name: str) -> str:
    if "attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    return "other"


def _load_json_if_exists(path: str) -> dict | None:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"plot_diagnostics: failed to read {path}: {e}")
        return None


def _plot_top_3d(
    plt,
    ranked_names: list[str],
    tensor_dict: dict[str, torch.Tensor],
    out_path: str,
    title: str,
    xlabel: str,
    ylabel: str,
    ncols: int = 4,
) -> str | None:
    """
    3D surface subplot grid of ``tensor_dict[name]`` for each name in
    ``ranked_names`` (in ranking order).

    Color mapping choices tuned for outlier visibility:

    - **``seismic`` diverging cmap** with symmetric ``[-vmax, +vmax]``
      so positive/negative outliers are distinguishable at a glance.
      Chosen over ``RdBu_r`` because ``seismic`` stays saturated much
      closer to zero — with ``RdBu_r`` a typical weight matrix (bulk
      at |w|~0.01–0.05) renders nearly white and washes out completely.
    - **``vmax`` = 95th percentile of ``|arr|``**, not raw ``max|arr|``.
      Percentile clipping lets the bulk of the distribution occupy the
      full color range; the ~5% outliers saturate at the extremes,
      which is fine — their z-axis spikes stay visible and their
      color remains unambiguous. Using raw max means a single
      400-magnitude outlier compresses every other value into near-
      zero color, hiding all structure.
    - **Thin dark edgecolors** so grid cells outline the surface even
      where values are small (near-zero cells otherwise render as
      colorless patches that visually merge with the background).

    Each subplot title carries the layer's short name and the observed
    raw ``[min, max]`` so per-layer scale differences remain readable.
    """
    import numpy as np

    # mpl_toolkits.mplot3d registers the '3d' projection as a side effect.
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    plotted = [n for n in ranked_names if n in tensor_dict]
    if not plotted:
        return None

    n = len(plotted)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols

    fig = plt.figure(figsize=(4.5 * ncols, 3.6 * nrows))
    for i, name in enumerate(plotted):
        t = tensor_dict[name]
        if hasattr(t, "detach"):
            arr = t.detach().to("cpu").to(torch.float32).numpy()
        else:
            arr = np.asarray(t, dtype=np.float32)
        if arr.ndim != 2 or arr.size == 0:
            continue
        H, W = arr.shape
        X, Y = np.meshgrid(np.arange(W), np.arange(H))

        # Percentile-based color clip so bulk gets full contrast; see
        # docstring. Fall back to raw max if percentile is degenerate
        # (e.g. all-zero or all-identical block after downsampling).
        abs_arr = np.abs(arr)
        vmax_color = float(np.percentile(abs_arr, 95))
        if not (vmax_color > 0):
            vmax_color = float(abs_arr.max()) or 1.0

        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        ax.plot_surface(
            X,
            Y,
            arr,
            cmap="seismic",
            vmin=-vmax_color,
            vmax=vmax_color,
            linewidth=0.15,
            edgecolors=(0, 0, 0, 0.15),
            antialiased=True,
            rstride=1,
            cstride=1,
            shade=True,
        )
        ax.set_title(
            f"{_short_name(name)}\n[{arr.min():.2f}, {arr.max():.2f}]",
            fontsize=8,
        )
        ax.set_xlabel(xlabel, fontsize=6)
        ax.set_ylabel(ylabel, fontsize=6)
        ax.set_zlabel("value", fontsize=6)
        ax.tick_params(labelsize=6)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return out_path


def plot_diagnostics(
    out_dir: str,
    weight_metrics: dict[str, dict[str, Any]] | None = None,
    activation_metrics: dict[str, dict[str, Any]] | None = None,
    companion_weight_json: str | None = None,
    companion_activation_json: str | None = None,
    companion_weight_tensors: str | None = None,
    companion_activation_tensors: str | None = None,
    top_n: int = 15,
    top_n_3d: int = 12,
) -> list[str]:
    """
    Emit per-layer bar-chart PNGs into ``out_dir``.

    :param weight_metrics: results from ``WeightMetricsModifier``. Supplies
        ``weight_kurtosis`` and ``weight_rel_mse`` (NMSE, i.e. ``MSE /
        mean(w_fp^2)`` -- normalized so it is directly comparable across
        layers and against the activation-side ``activation_nmse``).
    :param activation_metrics: results from ``ActivationProbe``. Supplies
        ``activation_nmse`` / ``cosine_sim_mean`` / activation mu (QuIP
        incoherence) / channel-scale kurtosis.
    :param companion_weight_json: optional path — if ``weight_metrics`` is
        None and this file exists, its contents are used (lets the probe
        pick up modifier output written earlier in the run).
    :param companion_activation_json: analogous for activation metrics.
    :param companion_weight_tensors: optional path to a ``.pt`` file mapping
        Linear name -> downsampled FP weight tensor. When present alongside
        NMSE ranking, a 3D surface figure ``top_layers_weights_3d.png`` is
        emitted covering the top-N NMSE layers.
    :param companion_activation_tensors: analogous for activation tensors
        (a ``.pt`` file mapping Linear name -> FP activation buffer
        [tokens, channels]). Produces ``top_layers_activations_3d.png``.
    :param top_n: number of worst layers shown in ``top_layers.png``.
    :param top_n_3d: number of worst layers shown in the 3D surface grids
        (kept smaller than ``top_n`` because 3D subplots are expensive
        and small subplots become unreadable past ~12).
    :returns: list of written PNG paths (empty on matplotlib import failure).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        logger.warning("plot_diagnostics: matplotlib not available; skipping plots")
        return []

    if weight_metrics is None:
        weight_metrics = _load_json_if_exists(companion_weight_json)
    if activation_metrics is None:
        activation_metrics = _load_json_if_exists(companion_activation_json)

    w = weight_metrics or {}
    a = activation_metrics or {}
    if not w and not a:
        logger.warning("plot_diagnostics: no metrics to plot")
        return []

    # union of names in insertion order (weights first)
    names: list[str] = list(w.keys())
    for n in a:
        if n not in names:
            names.append(n)
    if not names:
        return []

    short = [_short_name(n) for n in names]
    colors = [_TYPE_COLOR[_module_type(n)] for n in names]
    kurt = [w.get(n, {}).get("weight_kurtosis", float("nan")) for n in names]
    # Weight-side NMSE (`weight_rel_mse = MSE / mean(w_fp^2)`) rather than raw
    # `weight_mse`, so the weight and activation panels use the same
    # normalization -- both are unitless "fraction of signal energy lost" and
    # comparable across layers. This matches how `analyze_diagnostics.py`
    # scores risk on both sides.
    w_nmse = [w.get(n, {}).get("weight_rel_mse", float("nan")) for n in names]
    cos = [a.get(n, {}).get("cosine_sim_mean", float("nan")) for n in names]
    nmse = [a.get(n, {}).get("activation_nmse", float("nan")) for n in names]

    # Activation incoherence mu (QuIP-style) — direct causal predictor of
    # Hadamard-rotation payoff. Plotted as ``mu_p95 / mu_ref_iso`` (with
    # ``mu_ref_iso = sqrt(log C)``) so different-C projections (e.g.
    # qkv_proj output 27136 vs down_proj output 6144) share the same
    # y-axis: 1.0 = isotropic, > 5 = rotation-relevant, sqrt(C/log C) ≈
    # 30 for C=6144 = near-one-hot. Replaces per-channel kurtosis, which
    # measures the wrong axis for per-token quantization.
    #
    # Split into output-side (``amu``) and input-side (``amu_in``): input
    # mu is what predicts activation-quant damage (W8A8 fake-quants
    # Linear inputs, not outputs) and is where rotation / smoothing
    # effects on non-residual-writing Linears become visible.
    def _make_mu_ratio_reader(p95_key: str, ref_key: str, ratio_key: str):
        """Build a ``row -> mu_ratio`` reader with fallbacks:
        prefer ``ratio_key`` if present (pre-computed by analyzer),
        else compute ``p95 / ref`` from row fields."""

        def _ratio(row: dict) -> float:
            r = row.get(ratio_key)
            if isinstance(r, (int, float)) and r == r:
                return float(r)
            p95 = row.get(p95_key)
            ref = row.get(ref_key)
            if (
                isinstance(p95, (int, float))
                and isinstance(ref, (int, float))
                and ref
                and ref == ref
            ):
                return float(p95) / float(ref)
            return float("nan")

        return _ratio

    _mu_ratio_out = _make_mu_ratio_reader(
        "activation_mu_p95", "activation_mu_ref_iso", "activation_mu_ratio"
    )
    _mu_ratio_in = _make_mu_ratio_reader(
        "activation_mu_p95_input",
        "activation_mu_ref_iso_input",
        "activation_mu_ratio_input",
    )

    amu = [_mu_ratio_out(a.get(n, {})) for n in names]
    amu_in = [_mu_ratio_in(a.get(n, {})) for n in names]

    def _isreal(vs: list[float]) -> bool:
        return any(v == v for v in vs)  # any non-NaN

    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    def _plot_bars(ax, ys, title, ylabel, log_y=False, hline=None):
        ax.bar(range(len(short)), ys, color=colors, width=0.85)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(short)))
        ax.set_xticklabels(short, rotation=90, fontsize=6)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        if log_y:
            ax.set_yscale("log")
        if hline is not None:
            ax.axhline(hline, color="crimson", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.margins(x=0.005)

    def _plot_line(ax, ys, title, ylabel, log_y=False, hline=None):
        """
        Line + per-point scatter. Better than bars when values are packed
        against a ceiling (e.g. cosine similarity near 1.0), since matplotlib
        auto-tightens the y-limits to the data range.
        """
        xs = list(range(len(short)))
        # Neutral connecting line so trends are visible across module types.
        ax.plot(xs, ys, color="#555555", linewidth=1.0, alpha=0.6, zorder=1)
        # Per-point scatter keeps the attn/mlp/other color coding.
        ax.scatter(xs, ys, c=colors, s=18, zorder=2, edgecolors="none")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs)
        ax.set_xticklabels(short, rotation=90, fontsize=6)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        if log_y:
            ax.set_yscale("log")
        if hline is not None:
            ax.axhline(hline, color="crimson", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.margins(x=0.005)

    def _legend(ax):
        ax.legend(
            handles=[Patch(color=c, label=k) for k, c in _TYPE_COLOR.items()],
            loc="best",
            fontsize=8,
            framealpha=0.9,
        )

    width = max(14, len(names) * 0.14)

    # ---- single-metric PNGs ----
    def _save_single(
        vals, filename, title, ylabel, log_y=False, hline=None, kind="bar"
    ):
        if not _isreal(vals):
            return
        f, ax = plt.subplots(figsize=(width, 4.2), constrained_layout=True)
        plot_fn = _plot_line if kind == "line" else _plot_bars
        plot_fn(ax, vals, title, ylabel, log_y=log_y, hline=hline)
        _legend(ax)
        p = os.path.join(out_dir, filename)
        f.savefig(p, dpi=150)
        plt.close(f)
        written.append(p)

    _save_single(kurt, "kurtosis.png", "Weight kurtosis (excess)", "kurtosis")
    _save_single(
        w_nmse,
        "weight_nmse.png",
        "Weight NMSE (MSE / mean(w_fp^2))",
        "NMSE (log)",
        log_y=True,
    )
    _save_single(
        amu,
        "activation_mu.png",
        "Activation incoherence μ — Linear OUTPUT (p95 / sqrt(log C))",
        "μ ratio (1=isotropic, >5=rotation-relevant)",
        hline=5.0,
    )
    # Companion input-side μ figure when the probe hooked Linear inputs.
    # This is the causally-correct signal for W8A8 activation-quant
    # damage: inputs are what get fake-quantized. It also exposes R1 /
    # R4 / SmoothQuant effects that are invariant on the output side.
    _save_single(
        amu_in,
        "activation_mu_input.png",
        "Activation incoherence μ — Linear INPUT (p95 / sqrt(log C))",
        "μ ratio (1=isotropic, >5=rotation-relevant)",
        hline=5.0,
    )
    # Paired input+output figure — makes the "output looks fine but
    # input is hot" pattern (e.g. after SpinQuant when gate/up outputs
    # are invariant but their inputs got flattened by R1) obvious at a
    # glance.
    if _isreal(amu) and _isreal(amu_in):
        f, axes = plt.subplots(
            2,
            1,
            figsize=(width, 8.0),
            sharex=True,
            constrained_layout=True,
        )
        _plot_bars(
            axes[0],
            amu,
            "Activation μ — Linear OUTPUT",
            "μ ratio",
            hline=5.0,
        )
        _plot_bars(
            axes[1],
            amu_in,
            "Activation μ — Linear INPUT (what gets W8A8-quantized)",
            "μ ratio",
            hline=5.0,
        )
        _legend(axes[0])
        p = os.path.join(out_dir, "activation_mu_paired.png")
        f.savefig(p, dpi=150)
        plt.close(f)
        written.append(p)
    _save_single(
        nmse,
        "activation_nmse.png",
        "Activation NMSE (fp vs quant, MSE / mean(fp^2))",
        "NMSE (log)",
        log_y=True,
    )
    _save_single(
        cos,
        "cos.png",
        "Cosine similarity (fp vs quant)",
        "cosine",
        hline=1.0,
        kind="line",
    )

    # ---- combined 4-panel figure (only when we have both weight and act) ----
    # tuple: (title, values, ylabel, _reserved, log_y, hline, kind)
    panels: list[tuple[str, list, str, str, bool, float | None, str]] = []
    if _isreal(kurt):
        panels.append(
            ("Weight kurtosis (excess)", kurt, "kurtosis", "", False, None, "bar")
        )
    if _isreal(w_nmse):
        panels.append(
            ("Weight NMSE (fp vs quant)", w_nmse, "NMSE", "", True, None, "bar")
        )
    if _isreal(amu):
        panels.append(
            (
                "Activation μ ratio — OUTPUT (FP, p95 / sqrt(log C))",
                amu,
                "μ ratio",
                "",
                False,
                5.0,
                "bar",
            )
        )
    if _isreal(amu_in):
        panels.append(
            (
                "Activation μ ratio — INPUT (FP, p95 / sqrt(log C_in))",
                amu_in,
                "μ ratio",
                "",
                False,
                5.0,
                "bar",
            )
        )
    if _isreal(nmse):
        panels.append(
            (
                "Activation NMSE (fp vs W+A quant)",
                nmse,
                "NMSE",
                "",
                True,
                None,
                "bar",
            )
        )
    if _isreal(cos):
        panels.append(
            ("Cosine sim (fp vs W+A quant)", cos, "cosine", "", False, 1.0, "line")
        )

    if len(panels) >= 2:
        f, axes = plt.subplots(
            len(panels),
            1,
            figsize=(width, 3.5 * len(panels)),
            constrained_layout=True,
        )
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, vals, ylabel, _, log_y, hline, kind) in zip(axes, panels):
            plot_fn = _plot_line if kind == "line" else _plot_bars
            plot_fn(ax, vals, title, ylabel, log_y=log_y, hline=hline)
        _legend(axes[0])
        p = os.path.join(out_dir, "combined.png")
        f.savefig(p, dpi=150)
        plt.close(f)
        written.append(p)

    # ---- top-N worst layers (ranked by combined weight + activation NMSE,
    # needs both sides). Uses the geometric mean sqrt(a_nmse * w_nmse) as
    # the "both are bad" severity score: a layer with hot activation but
    # negligible weight damage (or vice versa) drops out of the top-N,
    # because it is remediable with a single-sided fix and doesn't need to
    # appear as a top offender. Only layers with *both* sides in trouble —
    # the ones that need multi-front attention (rotation + algo swap +
    # bit-width bump) — bubble to the top.
    #
    # Skipped entirely when either metric is missing (e.g. when this is
    # called from WeightMetricsModifier.on_calibration_end, inside oneshot,
    # before the activation probe's quant pass has run). The activation
    # probe will call plot_diagnostics again on dump() with both JSONs
    # present, and this figure gets drawn properly then.
    if _isreal(nmse) and _isreal(w_nmse):

        def _combined_severity(an: float, wm: float) -> float:
            """Geometric mean of activation and weight NMSE.

            Returns ``-inf`` when either side is NaN so those layers fall
            to the bottom of the sort. Clips negatives (should not happen
            for NMSE but defends against numerical noise).
            """
            if an != an or wm != wm:
                return float("-inf")
            return math.sqrt(max(0.0, an) * max(0.0, wm))

        ranked = sorted(
            [
                (n, an, c, wm, _combined_severity(an, wm))
                for n, an, c, wm in zip(names, nmse, cos, w_nmse)
                if an == an and wm == wm  # need both sides finite
            ],
            key=lambda t: t[4],
            reverse=True,
        )[:top_n]
        if ranked:
            rn = [_short_name(t[0]) for t in ranked]
            rc = [_TYPE_COLOR[_module_type(t[0])] for t in ranked]
            ranmse = [t[1] for t in ranked]
            rcos = [t[2] for t in ranked]
            rwnmse = [t[3] for t in ranked]

            f, axes = plt.subplots(
                1,
                3,
                figsize=(16, max(4, len(rn) * 0.28)),
                constrained_layout=True,
            )
            y = range(len(rn))
            for ax, vals, title, xlabel, kind, log_x in (
                (axes[0], ranmse, "Activation NMSE", "NMSE (log)", "bar", True),
                (axes[1], rcos, "Cosine similarity", "cosine", "line", False),
                (axes[2], rwnmse, "Weight NMSE", "NMSE (log)", "bar", True),
            ):
                if kind == "line":
                    # Lollipop-style: neutral stem from min value + colored dot.
                    # Auto x-limits tighten to the data range, exposing spread
                    # when values are packed near 1.0.
                    vmin = min(v for v in vals if v == v)
                    ax.hlines(
                        y,
                        xmin=vmin,
                        xmax=vals,
                        color="#555555",
                        linewidth=1.0,
                        alpha=0.6,
                    )
                    ax.scatter(vals, y, c=rc, s=28, zorder=3, edgecolors="none")
                else:
                    ax.barh(y, vals, color=rc)
                if log_x:
                    ax.set_xscale("log")
                    # Default LogFormatter emits wide mathtext labels
                    # like ``3.2 × 10⁻¹`` — for narrow log ranges (data
                    # spanning < 1 decade, which is typical for our NMSE
                    # panels), 5+ of these labels get packed into a
                    # ~5-inch subplot and overlap even at 30° rotation.
                    # Switch to plain decimal ScalarFormatter (produces
                    # ``0.32`` instead), which is 3-4x narrower.
                    from matplotlib.ticker import ScalarFormatter

                    fmt = ScalarFormatter(useMathText=False)
                    fmt.set_scientific(False)
                    ax.xaxis.set_major_formatter(fmt)
                    ax.xaxis.set_minor_formatter(fmt)
                ax.set_yticks(y)
                ax.set_yticklabels(rn, fontsize=8)
                ax.invert_yaxis()
                ax.set_title(title)
                ax.set_xlabel(xlabel)
                ax.grid(axis="x", alpha=0.3, linestyle=":")
                # Rotate x-tick labels. Use ``tick_params(labelrotation)``
                # rather than mutating label Text objects directly: on log
                # axes matplotlib regenerates labels during layout and
                # would otherwise discard our rotation.
                #
                # ``which="both"`` is critical for log axes with narrow
                # ranges (< 1 decade): the visible tick labels are all
                # *minor* ticks (at 2·10ⁿ, 3·10ⁿ, ...), because major
                # ticks live at decade boundaries which fall outside the
                # data range. Default ``tick_params`` only touches
                # majors, so without ``which="both"`` narrow-range log
                # panels look completely un-rotated.
                ax.tick_params(axis="x", labelrotation=45, labelsize=7, which="both")
                plt.setp(
                    ax.xaxis.get_majorticklabels(),
                    ha="right",
                    rotation_mode="anchor",
                )
                plt.setp(
                    ax.xaxis.get_minorticklabels(),
                    ha="right",
                    rotation_mode="anchor",
                )
            axes[1].axvline(
                1.0, color="crimson", linewidth=0.8, linestyle="--", alpha=0.7
            )
            p = os.path.join(out_dir, "top_layers.png")
            f.savefig(p, dpi=150)
            plt.close(f)
            written.append(p)

        # ---- 3D value surfaces for top-N layers (weights + activations) ----
        # Loads tensor sidecars written by WeightMetricsModifier /
        # ActivationProbe (if present), and renders the ranked layers as a
        # grid of 3D surfaces where z = tensor value. Downsampled to keep
        # PNG size / render time reasonable; downsampling preserves signed
        # outlier magnitudes.
        ranked_names = [t[0] for t in ranked]
        w_tensors = _load_tensors_pt(companion_weight_tensors)
        if w_tensors:
            p = _plot_top_3d(
                plt,
                ranked_names[:top_n_3d],
                w_tensors,
                os.path.join(out_dir, "top_layers_weights_3d.png"),
                title="Top layers by combined W+A NMSE — FP weight surface",
                xlabel="in-channel",
                ylabel="out-channel",
            )
            if p:
                written.append(p)

        a_tensors = _load_tensors_pt(companion_activation_tensors)
        if a_tensors:
            p = _plot_top_3d(
                plt,
                ranked_names[:top_n_3d],
                a_tensors,
                os.path.join(out_dir, "top_layers_activations_3d.png"),
                title="Top layers by combined W+A NMSE — FP activation surface",
                xlabel="channel",
                ylabel="token",
            )
            if p:
                written.append(p)

    if written:
        logger.info(f"plot_diagnostics: wrote {len(written)} PNG(s) to {out_dir}")
    return written
