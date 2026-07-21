"""
Diagnostics modifier: per-Linear weight metrics recorded around quantization.

For every targeted ``torch.nn.Linear``:

- ``weight_kurtosis`` / ``weight_absmax``: statistics of the *original*
  weight, computed lazily on the first forward pass before the primary
  quantization modifier compresses it. The reduction axis matches the
  ``quant_granularity`` option:

  - ``"per_channel"`` (default): computed per output channel (rows of
    the ``(out_features, in_features)`` matrix); the reported scalar is
    the max across channels. Per-channel weight quantization uses one
    scale per output channel, so the heaviest-tailed channel — not the
    aggregate distribution — governs quantization error.
  - ``"per_tensor"``: computed over the flattened weight, matching a
    single tensor-wide scale.
- ``weight_mse`` (and normalized ``weight_rel_mse``): mean-squared error
  between the original and the (fake-)quantized weight tensor.

For **activation** metrics (paired FP-vs-quant cosine / NMSE / kurtosis /
channel-scale kurtosis), use :class:`ActivationProbe` around the
``oneshot`` call instead — those metrics cannot be measured accurately
from inside the calibration lifecycle because compression is progressive
(by the time subgraph K runs its FP pass, subgraphs 0..K-1 already carry
fake-quant weights in-place).

Placement in the recipe: **after** the primary quantization modifier
(``QuantizationModifier``, ``GPTQModifier``, ``AWQModifier``, ...). Modifier
event dispatch iterates ``recipe.modifiers`` in order
(see ``llmcompressor/core/lifecycle.py::event``), so by the time this
modifier's ``on_sequential_epoch_end`` runs, the primary modifier has
already attached ``weight_scale`` / ``weight_zero_point`` (and possibly
``weight_global_scale`` / ``weight_g_idx``) buffers to each targeted
module. We compute the deployment-equivalent fake-quantized weight
explicitly via :func:`compressed_tensors.quantization.fake_quantize`
using those buffers, rather than reading ``module.weight`` directly —
different primary modifiers leave ``module.weight`` in different states
(``GPTQModifier`` overwrites it with ``dequant(quant(W))``,
``QuantizationModifier`` leaves the original FP weight and applies
fake-quant lazily in the patched forward, ``AWQModifier`` writes a
smoothing-scaled FP weight), so reading it directly gives incorrect MSE
for two out of three.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterable
from typing import Any, Literal

import torch
import torch.nn.functional as F
from compressed_tensors.quantization import fake_quantize
from compressed_tensors.utils import align_module_device, match_named_modules
from loguru import logger
from pydantic import Field, PrivateAttr

from llmcompressor.core import Event, State
from llmcompressor.modifiers import Modifier

from ._plots import downsample_maxabs_2d, plot_diagnostics
from ._sinks import MetricSink

__all__ = ["WeightMetricsModifier"]


class WeightMetricsModifier(Modifier):
    """
    Records kurtosis and MSE of weights around quantization.

    :param targets: module class or name patterns to record (default ``Linear``).
    :param ignore: name patterns to skip. Should mirror the quantization
        modifier's ``ignore`` list so we do not try to record MSE against
        modules that were never compressed.
    :param output_json: optional path to dump the collected metrics as JSON.
        When set, per-layer bar-chart PNGs (``kurtosis.png``, ``mse.png``,
        ``combined.png``, ``top_layers.png``) are also written to the same
        directory if ``plot`` is enabled and matplotlib is available.
    :param plot: emit bar-chart PNGs alongside the JSON. Silently skipped if
        matplotlib is unavailable.
    :param log_metrics: emit a ``METRIC`` loguru line per module at the end
        of calibration.
    :param wandb_run: optional already-``wandb.init``'d run to fan metrics
        into. Pass ``None`` (default) to disable W&B.
    :param quant_granularity: matches the primary quantizer's weight
        granularity so ``weight_kurtosis`` and ``weight_absmax`` are computed
        the same way scales are.

        - ``"per_channel"`` (default): kurtosis and absmax are computed
          per output channel (row of the ``(out_features, in_features)``
          matrix); the reported scalar is the **max across channels**,
          i.e. the worst channel — the one that will dominate quantization
          error / drive its own scale.
        - ``"per_tensor"``: kurtosis and absmax are computed over the
          flattened weight, matching a single tensor-wide scale.
    """

    # --- user options ------------------------------------------------------
    targets: list[str] | str = Field(default_factory=lambda: ["Linear"])
    ignore: list[str] = Field(default_factory=list)
    output_json: str | None = None
    plot: bool = True
    log_metrics: bool = True
    wandb_run: Any = None
    quant_granularity: Literal["per_channel", "per_tensor"] = "per_channel"
    save_tensors: bool = True
    tensor_max_dim: int = 128

    # --- runtime state (private, not part of pydantic schema) --------------
    _module_names: dict[torch.nn.Module, str] = PrivateAttr(default_factory=dict)
    _handles: list = PrivateAttr(default_factory=list)
    _weight_orig: dict[str, torch.Tensor] = PrivateAttr(default_factory=dict)
    _weight_snapshots: dict[str, torch.Tensor] = PrivateAttr(default_factory=dict)
    _results: dict[str, dict[str, float]] = PrivateAttr(
        default_factory=lambda: defaultdict(dict)
    )
    _snapshotted: set[str] = PrivateAttr(default_factory=set)

    # ------------------------------------------------------------ lifecycle
    def on_initialize(self, state: State, **kwargs) -> bool:
        targets: Iterable[str] = (
            [self.targets] if isinstance(self.targets, str) else list(self.targets)
        )
        self._module_names = {
            m: name
            for name, m in match_named_modules(state.model, targets, self.ignore)
            if isinstance(m, torch.nn.Linear)
        }
        if not self._module_names:
            logger.warning(
                "WeightMetricsModifier: no Linear modules matched "
                f"targets={list(targets)} ignore={self.ignore}"
            )
        return True

    def on_calibration_start(self, state: State, event: Event, **kwargs):
        for module in self._module_names:
            handle = module.register_forward_hook(
                self._make_snapshot_hook(self._module_names[module])
            )
            self._handles.append(handle)

    def on_sequential_epoch_end(
        self,
        state: State,
        event: Event,
        modules: list[torch.nn.Module],
        **kwargs,
    ):
        """After the primary modifier compressed ``modules``, compute weight MSE.

        We do **not** rely on ``module.weight`` being already fake-quantized
        (only ``GPTQModifier`` writes it back in place). Instead we run
        ``fake_quantize`` ourselves against the attached ``weight_scale`` /
        ``weight_zero_point`` (/ ``weight_g_idx`` / ``weight_global_scale``)
        buffers, which the primary modifier will have set regardless.
        """
        for module in modules:
            name = self._module_names.get(module)
            if name is None or name not in self._snapshotted:
                continue
            w_orig = self._weight_orig.pop(name, None)
            if w_orig is None:
                continue

            scheme = getattr(module, "quantization_scheme", None)
            qargs = getattr(scheme, "weights", None) if scheme is not None else None
            weight_scale = getattr(module, "weight_scale", None)
            if qargs is None or weight_scale is None:
                # Matched by diagnostics but never got a weight quantization
                # scheme (e.g. lives in the primary modifier's ignore list).
                # Skip MSE, keep kurtosis/absmax that we already recorded.
                self._snapshotted.discard(name)
                self._snapshotted.add(f"__done__/{name}")
                continue

            with align_module_device(module):
                w_q = (
                    fake_quantize(
                        module.weight.detach(),
                        weight_scale,
                        getattr(module, "weight_zero_point", None),
                        qargs,
                        g_idx=getattr(module, "weight_g_idx", None),
                        global_scale=getattr(module, "weight_global_scale", None),
                    )
                    .to(torch.float32)
                    .cpu()
                )

            mse = F.mse_loss(w_q, w_orig).item()
            self._results[name]["weight_mse"] = mse
            self._results[name]["weight_rel_mse"] = mse / (
                w_orig.pow(2).mean().item() + 1e-12
            )
            # Downsampled FP weight snapshot for the 3D value-surface
            # plot. Kept here (not in the snapshot hook) so we only pay
            # the downsample cost for modules that made it through
            # quantization.
            if self.save_tensors:
                self._weight_snapshots[name] = (
                    downsample_maxabs_2d(
                        w_orig, self.tensor_max_dim, self.tensor_max_dim
                    )
                    .to(torch.float16)
                    .contiguous()
                )
            # mark as done so hook stops snapshotting
            self._snapshotted.discard(name)
            self._snapshotted.add(f"__done__/{name}")

    def on_calibration_end(self, state: State, event: Event, **kwargs):
        for h in self._handles:
            h.remove()
        self._handles.clear()

        if self.log_metrics:
            for name, row in self._results.items():
                fields = " ".join(
                    f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in row.items()
                )
                logger.log("METRIC", f"{name} | {fields}")

        if self.output_json:
            parent = os.path.dirname(self.output_json)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.output_json, "w") as f:
                json.dump(self._results, f, indent=2, sort_keys=True)
                logger.info(
                    f"WeightMetricsModifier: wrote {len(self._results)} rows -> "
                    f"{self.output_json}"
                )

            # Persist downsampled FP weight snapshots as a sidecar so the
            # 3D value-surface plot can pick them up on the next
            # ``plot_diagnostics`` pass (typically ActivationProbe.dump()).
            tensor_pt_path: str | None = None
            if self.save_tensors and self._weight_snapshots:
                tensor_pt_path = os.path.join(parent, "weight_tensors.pt")
                torch.save(dict(self._weight_snapshots), tensor_pt_path)
                logger.info(
                    f"WeightMetricsModifier: wrote {len(self._weight_snapshots)} "
                    f"tensor snapshots -> {tensor_pt_path}"
                )

            if self.plot:
                plot_diagnostics(
                    out_dir=os.path.join(parent, "plots") if parent else "plots",
                    weight_metrics=dict(self._results),
                    companion_weight_tensors=tensor_pt_path,
                )

        if self.wandb_run is not None:
            sink = MetricSink(wandb_run=self.wandb_run)
            sink.push(self._results)
            sink.close()

    def on_finalize(self, state: State, **kwargs) -> bool:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._weight_orig.clear()
        self._weight_snapshots.clear()
        return True

    # ------------------------------------------------------------- internals
    def _make_snapshot_hook(self, name: str):
        def hook(module, _args, _output):
            # lazy weight snapshot + kurtosis (once per module, right before
            # the primary modifier compresses this module in its subgraph)
            if name in self._snapshotted or f"__done__/{name}" in self._snapshotted:
                return
            with torch.no_grad():
                w = module.weight.detach().to(torch.float32).cpu().clone()
            self._weight_orig[name] = w
            kurt, absmax = _weight_stats(w, self.quant_granularity)
            self._results[name]["weight_kurtosis"] = kurt
            self._results[name]["weight_absmax"] = absmax
            self._snapshotted.add(name)

        return hook


# --------------------------------------------------------------- statistics
def _weight_stats(
    w: torch.Tensor, granularity: Literal["per_channel", "per_tensor"]
) -> tuple[float, float]:
    """
    Return ``(weight_kurtosis, weight_absmax)`` under the requested weight
    quantization granularity.

    - ``per_tensor``: both stats are computed over the flattened tensor,
      matching a single tensor-wide scale.
    - ``per_channel``: both stats are computed per output channel (row of a
      ``(out_features, in_features)`` matrix). The reported scalar is the
      **max across channels** — the worst channel drives its own scale
      resolution and dominates quantization error. (Note: for absmax,
      per-channel-max is numerically equal to the overall ``max|W|``; the
      distinction only matters for kurtosis, but we keep the code paths
      symmetric so the reported values always come from the same axis
      convention as the quantizer's scales.)
    """
    if granularity == "per_tensor":
        flat = w.flatten()
        return _excess_kurtosis(flat), float(flat.abs().max().item())
    if granularity == "per_channel":
        rows = w.reshape(-1, w.shape[-1]) if w.dim() > 1 else w.unsqueeze(0)
        kurt = _per_channel_max_kurtosis(rows)
        absmax = float(rows.abs().amax(dim=1).max().item())
        return kurt, absmax
    raise ValueError(f"unknown quant_granularity: {granularity!r}")


def _excess_kurtosis(x: torch.Tensor) -> float:
    """Excess (Fisher) kurtosis of a 1D tensor. Returns 0.0 if variance is 0."""
    x = x.to(torch.float64)
    x = x - x.mean()
    var = x.pow(2).mean()
    if float(var.item()) <= 0.0:
        return 0.0
    return float((x.pow(4).mean() / (var * var) - 3.0).item())


def _per_channel_max_kurtosis(w: torch.Tensor) -> float:
    """
    Excess (Fisher) kurtosis computed per output channel of a Linear weight
    (rows of the ``(out_features, in_features)`` matrix), returning the
    maximum across channels.

    Per-channel weight quantization assigns one scale per output channel, so
    the *worst* channel — the one with the heaviest tails relative to its
    own variance — dominates the quantization error budget. A single
    flattened kurtosis blends easy and hard rows together and understates
    that risk.

    Channels with zero variance (constant rows) are skipped; if every row
    is constant the function returns ``0.0``.
    """
    x = w.to(torch.float64)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    else:
        # Collapse any leading dims into the output-channel axis; keep the
        # last dim (in_features) as the reduction axis.
        x = x.reshape(-1, x.shape[-1])
    x = x - x.mean(dim=1, keepdim=True)
    var = x.pow(2).mean(dim=1)
    valid = var > 0
    if not bool(valid.any().item()):
        return 0.0
    fourth = x.pow(4).mean(dim=1)
    kurt = fourth[valid] / var[valid].pow(2) - 3.0
    return float(kurt.max().item())
