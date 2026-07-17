"""Plot helpers shared by ``WeightMetricsModifier`` and ``ActivationKLProbe``.

Matplotlib is imported lazily inside ``plot_diagnostics`` so that missing
matplotlib does not break the JSON-write path — a warning is logged and
plotting is skipped.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from loguru import logger

__all__ = ["plot_diagnostics"]

_TYPE_COLOR = {"attn": "#4c78a8", "mlp": "#f58518", "other": "#54a24b"}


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


def plot_diagnostics(
    out_dir: str,
    weight_metrics: dict[str, dict[str, Any]] | None = None,
    activation_metrics: dict[str, dict[str, Any]] | None = None,
    companion_weight_json: str | None = None,
    companion_activation_json: str | None = None,
    top_n: int = 15,
) -> list[str]:
    """
    Emit per-layer bar-chart PNGs into ``out_dir``.

    :param weight_metrics: results from ``WeightMetricsModifier``. Supplies
        ``weight_kurtosis`` and ``weight_rel_mse`` (NMSE, i.e. ``MSE /
        mean(w_fp^2)`` -- normalized so it is directly comparable across
        layers and against the activation-side ``activation_nmse``).
    :param activation_metrics: results from ``ActivationKLProbe``. Supplies
        ``activation_kl`` and ``cosine_sim_mean``.
    :param companion_weight_json: optional path — if ``weight_metrics`` is
        None and this file exists, its contents are used (lets the probe
        pick up modifier output written earlier in the run).
    :param companion_activation_json: analogous for activation metrics.
    :param top_n: number of worst layers shown in ``top_layers.png``.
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
    kl = [a.get(n, {}).get("activation_kl", float("nan")) for n in names]
    cos = [a.get(n, {}).get("cosine_sim_mean", float("nan")) for n in names]
    nmse = [a.get(n, {}).get("activation_nmse", float("nan")) for n in names]
    # Activation kurtosis: per-channel excess kurtosis reduced by ``max``
    # (worst-channel signal — the one that drives rotation / smoothing
    # decisions, matching how per-channel quantizers assign scales).
    akurt = [a.get(n, {}).get("activation_kurtosis_max", float("nan")) for n in names]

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
    _save_single(kl, "kl.png", "Activation KL(fp || quant)", "KL")
    _save_single(
        akurt,
        "activation_kurtosis.png",
        "Activation kurtosis (FP, excess, per-channel max)",
        "kurtosis",
    )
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
    if _isreal(kl):
        panels.append(
            ("Activation KL(fp || W+A quant)", kl, "KL", "", False, None, "bar")
        )
    if _isreal(akurt):
        panels.append(
            (
                "Activation kurtosis (FP, per-channel max)",
                akurt,
                "kurtosis",
                "",
                False,
                None,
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

    # ---- top-N worst layers (KL-ranked, needs both activation and weight data)
    # Skip entirely when either side is missing — e.g. when this is called from
    # WeightMetricsModifier.on_calibration_end (inside oneshot, before the
    # activation probe's quant pass has run). The activation probe will call
    # plot_diagnostics again on dump() with the companion weight JSON, at which
    # point both sides are present and this figure gets drawn properly.
    if _isreal(kl) and _isreal(w_nmse):
        ranked = sorted(
            [
                (n, k, c, m)
                for n, k, c, m in zip(names, kl, cos, w_nmse)
                if k == k  # non-NaN KL
            ],
            key=lambda t: t[1],
            reverse=True,
        )[:top_n]
        if ranked:
            rn = [_short_name(t[0]) for t in ranked]
            rc = [_TYPE_COLOR[_module_type(t[0])] for t in ranked]
            rk = [t[1] for t in ranked]
            rcos = [t[2] for t in ranked]
            rwnmse = [t[3] for t in ranked]

            f, axes = plt.subplots(
                1,
                3,
                figsize=(16, max(4, len(rn) * 0.28)),
                constrained_layout=True,
            )
            y = range(len(rn))
            for ax, vals, title, xlabel, kind in (
                (axes[0], rk, "Activation KL", "KL", "bar"),
                (axes[1], rcos, "Cosine similarity", "cosine", "line"),
                (axes[2], rwnmse, "Weight NMSE", "NMSE", "bar"),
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
                ax.set_yticks(y)
                ax.set_yticklabels(rn, fontsize=8)
                ax.invert_yaxis()
                ax.set_title(title)
                ax.set_xlabel(xlabel)
                ax.grid(axis="x", alpha=0.3, linestyle=":")
            axes[1].axvline(
                1.0, color="crimson", linewidth=0.8, linestyle="--", alpha=0.7
            )
            p = os.path.join(out_dir, "top_layers.png")
            f.savefig(p, dpi=150)
            plt.close(f)
            written.append(p)

    if written:
        logger.info(f"plot_diagnostics: wrote {len(written)} PNG(s) to {out_dir}")
    return written
