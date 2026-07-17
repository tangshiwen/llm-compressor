"""
Standalone probe for measuring activation-output KL divergence and cosine
similarity between the FP baseline and the fully-quantized (W+A) deployment
path of a model.

Why a probe (not a modifier)? Compression is destructive and progressive:
by the time the calibration pipeline reaches subgraph K, subgraphs 0..K-1
already carry fake-quant weights in-place, so a "first pass" during
calibration is not a pure FP baseline. To get an unambiguous FP-vs-quant
comparison, the FP-side statistics must be captured **before** ``oneshot``
runs, and the quant-side statistics **after** ``oneshot`` returns (at which
point ``QuantizationMixin.end_calibration`` has enabled W+A fake-quant on
forward).

Metrics reported per targeted Linear:
- ``activation_kl`` / ``activation_kl_reverse`` / ``activation_kl_symmetric``:
  per-tensor KL between FP and quant output distributions, estimated via a
  TensorRT-style shared, symmetric ``[-R, R]`` histogram.
- ``cosine_sim_mean`` / ``cosine_sim_min``: token-wise cosine similarity
  between paired FP and quant outputs. Cosine is more stable than KL when
  a bin's population is near zero (KL blows up on zero-support bins).
- ``activation_mse`` / ``activation_nmse``: paired L2 error and normalized
  MSE (``MSE / mean(fp^2)``) between FP and quant outputs, computed from
  the same deterministic first-N buffer that powers cosine. NMSE is the
  cross-layer-comparable form.
- ``activation_kurtosis_max`` / ``_mean`` / ``_median`` / ``_p95``:
  excess (Fisher) kurtosis of the **FP** activation, computed per output
  channel via streaming raw moments and reduced across channels. Only the
  FP-side kurtosis is reported: this metric drives *pre-quant* decisions
  (whether to enable rotation / SmoothQuant), so measuring it post-quant
  would be circular. ``_max`` is the worst-channel value — the signal that
  matches how per-channel/per-token quantizers assign scales, and the one
  that should gate rotation. ``_p95`` is the recommended input to global
  triggers ("fraction of layers whose worst channels exceed threshold X").
- If ``per_channel=True``: per-channel KL over each output channel, plus
  the ``top_k_channels`` list of worst channels by KL, plus the full
  ``activation_kurtosis_per_channel`` array.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from compressed_tensors.utils import match_named_modules
from loguru import logger

from ._plots import plot_diagnostics
from ._sinks import MetricSink

__all__ = ["ActivationKLProbe"]


class ActivationKLProbe:
    """
    Histogram-based KL + paired cosine probe over the output of every targeted
    ``torch.nn.Linear``.

    :param targets: name/class patterns to match (default ``("Linear",)``).
    :param ignore: name patterns to skip.
    :param num_bins: per-tensor histogram bin count.
    :param max_tokens: cap on tokens used for the per-tensor histogram (per
        module, per phase).
    :param per_channel: if True, additionally maintain per-channel histograms
        and report top-K worst channels per module.
    :param per_channel_num_bins: bin count for per-channel histograms
        (typically smaller than ``num_bins`` for memory).
    :param top_k_channels: number of worst channels to report per module.
    :param cosine_max_tokens: number of paired tokens stored (fp16) per
        module for cosine similarity. Uses deterministic first-N ordering
        so FP and quant passes align even without shared RNG state.
    :param wandb_run: an already-``wandb.init``'d run object; if provided,
        results are logged there.
    :param plot: emit bar-chart PNGs alongside JSON when ``dump()`` is called.
        Reads a sibling ``weight_metrics.json`` in the same directory (if
        present) so the combined figure also includes weight kurtosis/MSE.
        Silently skipped if matplotlib is unavailable.
    :param sequential_targets: layer class names / regex patterns that define
        the per-subgraph unit for sequential execution. When ``None``, targets
        are auto-inferred from the model's ``_no_split_modules`` (matches the
        default used by ``oneshot`` / ``SequentialPipeline``). Set this to
        e.g. ``["LlamaDecoderLayer"]`` or ``["MiMoV2DecoderLayer"]`` only
        when the model doesn't advertise ``_no_split_modules``.
    :param sequential_offload_device: where activations between subgraphs are
        parked between fetches. ``"cpu"`` is the memory-safe default; set to
        the onload device (or ``None``) if activations fit comfortably.
    :param sequential_ignore: regex patterns for functions/methods the fx
        tracer should skip during ``trace_subgraphs``. Same semantics as
        ``DatasetArguments.tracing_ignore``.
    """

    def __init__(
        self,
        targets: str | Iterable[str] = ("Linear",),
        ignore: Iterable[str] | None = None,
        num_bins: int = 2048,
        max_tokens: int = 8192,
        per_channel: bool = False,
        per_channel_num_bins: int = 128,
        top_k_channels: int = 10,
        cosine_max_tokens: int = 512,
        wandb_run: Any = None,
        plot: bool = True,
        sequential_targets: str | Iterable[str] | None = None,
        sequential_offload_device: str | torch.device | None = "cpu",
        sequential_ignore: Iterable[str] | None = None,
    ) -> None:
        self.targets: list[str] = (
            [targets] if isinstance(targets, str) else list(targets)
        )
        self.ignore: list[str] = list(ignore) if ignore else []
        self.num_bins = num_bins
        self.max_tokens = max_tokens
        self.per_channel = per_channel
        self.per_channel_num_bins = per_channel_num_bins
        self.top_k_channels = top_k_channels
        self.cosine_max_tokens = cosine_max_tokens
        self.plot = plot

        # sequential-execution knobs; see class docstring for semantics.
        if sequential_targets is None:
            self.sequential_targets: list[str] | None = None
        elif isinstance(sequential_targets, str):
            self.sequential_targets = [sequential_targets]
        else:
            self.sequential_targets = list(sequential_targets)
        self.sequential_offload_device = (
            torch.device(sequential_offload_device)
            if isinstance(sequential_offload_device, str)
            else sequential_offload_device
        )
        self.sequential_ignore: list[str] = (
            list(sequential_ignore) if sequential_ignore else []
        )

        # per-tensor histograms
        self._hist_fp: dict[str, torch.Tensor] = {}
        self._hist_q: dict[str, torch.Tensor] = {}
        self._hist_range: dict[str, float] = {}
        # per-tensor token counters
        self._t_fp: dict[str, int] = defaultdict(int)
        self._t_q: dict[str, int] = defaultdict(int)

        # per-channel histograms (only allocated if per_channel)
        self._ch_hist_fp: dict[str, torch.Tensor] = {}  # [C, B_ch]
        self._ch_hist_q: dict[str, torch.Tensor] = {}
        self._ch_range: dict[str, torch.Tensor] = {}  # [C]

        # paired cosine buffers (deterministic first-N tokens)
        self._cos_fp: dict[str, torch.Tensor] = {}  # [<=T, C] fp16
        self._cos_q: dict[str, torch.Tensor] = {}
        self._cos_fp_n: dict[str, int] = defaultdict(int)
        self._cos_q_n: dict[str, int] = defaultdict(int)

        # per-channel activation kurtosis (FP phase only) via streaming
        # raw moments in float64. Kurtosis drives pre-quant decisions
        # (rotation / smoothing), so we do not accumulate a Q-side copy.
        self._k_n: dict[str, int] = defaultdict(int)
        self._k_sum: dict[str, torch.Tensor] = {}  # [C]
        self._k_sum2: dict[str, torch.Tensor] = {}  # [C]
        self._k_sum3: dict[str, torch.Tensor] = {}  # [C]
        self._k_sum4: dict[str, torch.Tensor] = {}  # [C]

        self._results: dict[str, dict[str, Any]] = {}

        self._sink = MetricSink(wandb_run=wandb_run)

    # ------------------------------------------------------------- public API
    def record_fp(
        self,
        model: torch.nn.Module,
        dataloader,
        num_batches: int | None = None,
    ) -> None:
        """Capture FP baseline. Call **before** ``oneshot``."""
        self._record(model, dataloader, num_batches, phase="fp")

    def record_quant(
        self,
        model: torch.nn.Module,
        dataloader,
        num_batches: int | None = None,
    ) -> None:
        """Capture W+A quantized outputs. Call **after** ``oneshot`` returns."""
        if not self._hist_fp:
            logger.warning(
                "ActivationKLProbe.record_quant called before record_fp; "
                "KL / cosine will not be computable."
            )
        self._record(model, dataloader, num_batches, phase="q")

    def compute(self) -> dict[str, dict[str, Any]]:
        """Materialize per-module metrics and return the results dict."""
        results: dict[str, dict[str, Any]] = {}
        for name, hf in self._hist_fp.items():
            row: dict[str, Any] = {
                "fp_tokens": float(self._t_fp[name]),
                "q_tokens": float(self._t_q[name]),
                "hist_range": float(self._hist_range.get(name, 0.0)),
            }
            hq = self._hist_q.get(name)
            if hq is not None and hf.sum() > 0 and hq.sum() > 0:
                row["activation_kl"] = _hist_kl(hf, hq)
                row["activation_kl_reverse"] = _hist_kl(hq, hf)
                row["activation_kl_symmetric"] = 0.5 * (
                    row["activation_kl"] + row["activation_kl_reverse"]
                )

            # paired token-wise metrics (cosine + MSE / NMSE) from the
            # deterministic first-N buffers.
            paired = _paired_metrics(
                self._cos_fp.get(name),
                self._cos_q.get(name),
                min(self._cos_fp_n[name], self._cos_q_n[name]),
            )
            if paired is not None:
                row["cosine_sim_mean"] = paired["cos_mean"]
                row["cosine_sim_min"] = paired["cos_min"]
                row["cosine_sim_p1"] = paired["cos_p1"]
                row["cosine_paired_tokens"] = float(paired["n"])
                row["activation_mse"] = paired["mse"]
                row["activation_nmse"] = paired["nmse"]

            # per-channel
            if self.per_channel and name in self._ch_hist_fp:
                per_ch = _per_channel_kl(
                    self._ch_hist_fp[name], self._ch_hist_q.get(name)
                )
                if per_ch is not None:
                    kl_arr = per_ch  # [C] tensor
                    row["per_channel_kl_mean"] = float(kl_arr.mean().item())
                    row["per_channel_kl_max"] = float(kl_arr.max().item())
                    row["per_channel_kl_median"] = float(kl_arr.median().item())
                    # top-K channels
                    k = min(self.top_k_channels, int(kl_arr.numel()))
                    top_vals, top_idx = torch.topk(kl_arr, k, largest=True)
                    row["top_k_channels"] = [
                        {
                            "channel": int(top_idx[i].item()),
                            "kl": float(top_vals[i].item()),
                        }
                        for i in range(k)
                    ]
                    row["per_channel_kl"] = kl_arr.tolist()

            # activation kurtosis (FP-only, per-channel)
            if name in self._k_sum and self._k_n[name] > 3:
                kurt_ch = _kurtosis_from_moments(
                    self._k_sum[name],
                    self._k_sum2[name],
                    self._k_sum3[name],
                    self._k_sum4[name],
                    self._k_n[name],
                )
                if kurt_ch is not None and kurt_ch.numel() > 0:
                    row["activation_kurtosis_max"] = float(kurt_ch.max().item())
                    row["activation_kurtosis_mean"] = float(kurt_ch.mean().item())
                    row["activation_kurtosis_median"] = float(kurt_ch.median().item())
                    if kurt_ch.numel() >= 20:
                        row["activation_kurtosis_p95"] = float(
                            torch.quantile(kurt_ch, 0.95).item()
                        )
                    else:
                        row["activation_kurtosis_p95"] = float(kurt_ch.max().item())
                    row["activation_kurtosis_tokens"] = float(self._k_n[name])
                    if self.per_channel:
                        row["activation_kurtosis_per_channel"] = kurt_ch.tolist()

            results[name] = row
        self._results = results
        return results

    def dump(self, path: str) -> dict[str, dict[str, Any]]:
        """Compute, write JSON to ``path``, and push to configured sinks."""
        results = self.compute()

        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2, sort_keys=True)
        logger.info(f"ActivationKLProbe: wrote {len(results)} rows -> {path}")

        self._sink.push(results)
        self._sink.close()

        if self.plot:
            # Emit PNGs into <parent>/plots/. Look for a sibling
            # weight_metrics.json so the combined figure also carries weight
            # kurtosis / MSE.
            plot_diagnostics(
                out_dir=os.path.join(parent, "plots") if parent else "plots",
                activation_metrics=results,
                companion_weight_json=(
                    os.path.join(parent, "weight_metrics.json")
                    if parent
                    else "weight_metrics.json"
                ),
            )
        return results

    # -------------------------------------------------------------- internals
    def _select_modules(self, model: torch.nn.Module) -> dict[torch.nn.Module, str]:
        selected: dict[torch.nn.Module, str] = {}
        for name, m in match_named_modules(model, self.targets, self.ignore):
            if isinstance(m, torch.nn.Linear):
                selected[m] = name
        if not selected:
            logger.warning(
                "ActivationKLProbe: no Linear modules matched "
                f"targets={self.targets} ignore={self.ignore}"
            )
        return selected

    def _record(
        self,
        model: torch.nn.Module,
        dataloader,
        num_batches: int | None,
        phase: str,
    ) -> None:
        modules = self._select_modules(model)
        handles = []
        for m, name in modules.items():
            handles.append(m.register_forward_hook(self._make_hook(name, phase)))

        was_training = model.training
        model.eval()
        try:
            self._run_sequential(model, dataloader, num_batches)
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()

    def _run_sequential(
        self,
        model: torch.nn.Module,
        dataloader,
        num_batches: int | None,
    ) -> None:
        """
        Drive the model one subgraph (== one sequential target, typically one
        DecoderLayer) at a time, feeding cached activations between subgraphs.

        Rationale: for multi-GPU dispatch (``device_map="auto"``), running
        ``model(**batch)`` end-to-end relies on accelerate's container-level
        hooks to migrate ``hidden_states`` across the device boundary between
        adjacent layers. When those hooks are stripped or bypassed (e.g. after
        a ``compressed_tensors`` offload conversion that only wraps leaves),
        ``residual = hidden_states`` captures the tensor on the previous
        layer's device while inner Linears move it to the current layer's
        device, and the eventual ``residual + hidden_states`` crashes with a
        device-mismatch error.

        The sequential pipeline avoids that entirely: each subgraph is invoked
        in isolation with its inputs staged on the target device by
        ``IntermediatesCache``, so all tensors inside one layer share one
        device. Forward hooks on Linears still fire normally.
        """
        # Delay imports so importing this module doesn't force llmcompressor's
        # sequential pipeline stack (torch.fx tracing, etc.) at module load.
        from compressed_tensors.offload import disable_offloading, set_onload_device

        from llmcompressor.pipelines.cache import IntermediatesCache
        from llmcompressor.pipelines.sequential.helpers import trace_subgraphs
        from llmcompressor.utils.dev import get_main_device
        from llmcompressor.utils.helpers import calibration_forward_context
        from llmcompressor.utils.pytorch.module import infer_sequential_targets

        # 1) Materialize up to ``n`` batches into an in-memory list. Both
        #    ``from_dataloader`` and ``trace_subgraphs`` iterate this same
        #    source. Each batch must be a dict-like ``Mapping``.
        n = num_batches if num_batches is not None else 4
        cached_batches: list[dict] = []
        for i, batch in enumerate(dataloader):
            if i >= n:
                break
            if not isinstance(batch, Mapping):
                raise TypeError(
                    "ActivationKLProbe sequential mode requires dict-like "
                    f"batches (got {type(batch).__name__}). Wrap your "
                    "dataloader with a collate_fn that yields a dict."
                )
            cached_batches.append(dict(batch))

        if not cached_batches:
            return

        # 2) Force a single onload device across the whole model. This mirrors
        #    ``SequentialPipeline`` (pipeline.py:87) and is what makes
        #    subgraph-by-subgraph execution device-safe on an accelerate
        #    ``device_map="auto"`` model: without it, ``embed_tokens.weight``
        #    might live on cuda:7 while ``IntermediatesCache`` onloads
        #    ``input_ids`` to ``onload_device`` (cuda:0) and the first
        #    ``F.embedding`` call crashes with a cross-device error.
        #
        #    ``set_onload_device`` is idempotent: modules already wrapped by
        #    compressed_tensors' ``OffloadCache`` just get their
        #    ``onload_device`` field updated; unwrapped (accelerate-managed)
        #    modules get wrapped with their current device as the offload
        #    target.
        onload_device = get_main_device()
        offload_device = self.sequential_offload_device
        set_onload_device(model, onload_device)

        # 3) Resolve sequential targets. ``None`` -> ``_no_split_modules``,
        #    matching the default used by ``oneshot(pipeline='sequential')``.
        sequential_targets = infer_sequential_targets(model, self.sequential_targets)

        # 4) Trace subgraphs. This is a symbolic (torch.fx) trace that walks
        #    ``model.forward`` with the sample batch and cuts the graph at
        #    each ``sequential_target`` boundary.
        sample_input = cached_batches[0]
        subgraphs = trace_subgraphs(
            model,
            sample_input,
            sequential_targets,
            self.sequential_ignore,
        )
        num_subgraphs = len(subgraphs)
        if num_subgraphs == 0:
            logger.warning(
                "ActivationKLProbe: trace_subgraphs produced 0 subgraphs for "
                f"targets={sequential_targets}. Falling back to plain forward."
            )
            with torch.no_grad():
                for batch in cached_batches:
                    batch = _to_device(batch, model)
                    model(**batch)
            return

        # 5) Populate the intermediates cache from our sliced batch list.
        activations = IntermediatesCache.from_dataloader(
            cached_batches, onload_device, offload_device
        )

        # 6) Iterate subgraphs; within each, iterate batches. All tensors
        #    inside a ``subgraph.forward`` call live on ``onload_device``.
        #    ``calibration_forward_context`` disables grads / KV cache / lm
        #    head (mirrors what ``SequentialPipeline`` does).
        #    ``disable_offloading`` keeps params onloaded across batches of
        #    the same subgraph to cut memory movement. It MUST be scoped
        #    inside the subgraph loop (not around it): otherwise every
        #    subgraph's weights accumulate on ``onload_device`` for the
        #    duration of the whole probe run and OOM on large models.
        with calibration_forward_context(model), torch.no_grad():
            for sg_idx, subgraph in enumerate(subgraphs):
                with disable_offloading():
                    for batch_idx in range(len(cached_batches)):
                        inputs = activations.fetch(batch_idx, subgraph.input_names)
                        outputs = subgraph.forward(model, **inputs)
                        if sg_idx < num_subgraphs - 1:
                            activations.update(batch_idx, outputs)
                            activations.delete(batch_idx, subgraph.consumed_names)

    def _make_hook(self, name: str, phase: str):
        def hook(_module, _args, output):
            if not torch.is_tensor(output) or not torch.is_floating_point(output):
                return
            x = output.detach()
            flat = x.reshape(-1, x.shape[-1])  # [T, C]
            self._acc_tensor_hist(name, flat, phase)
            if self.per_channel:
                self._acc_channel_hist(name, flat, phase)
            self._capture_cosine(name, flat, phase)
            self._acc_kurtosis(name, flat, phase)

        return hook

    # -- per-tensor histogram (random subsample for i.i.d. estimate) ----
    def _acc_tensor_hist(self, name: str, flat: torch.Tensor, phase: str):
        counter = self._t_fp if phase == "fp" else self._t_q
        if counter[name] >= self.max_tokens:
            return

        remaining = self.max_tokens - counter[name]
        rows = flat
        if rows.shape[0] > remaining:
            idx = torch.randperm(rows.shape[0], device=rows.device)[:remaining]
            rows = rows[idx]

        vals = rows.flatten().to(torch.float32).cpu()
        if vals.numel() == 0:
            return

        if phase == "fp" and name not in self._hist_range:
            r = float(vals.abs().max().item() * 1.05 + 1e-6)
            self._hist_range[name] = r
            self._hist_fp[name] = torch.zeros(self.num_bins, dtype=torch.float64)
            self._hist_q[name] = torch.zeros(self.num_bins, dtype=torch.float64)

        r = self._hist_range.get(name)
        if r is None:
            return
        h = torch.histc(vals.clamp(-r, r), bins=self.num_bins, min=-r, max=r)
        target = self._hist_fp if phase == "fp" else self._hist_q
        target[name] += h.to(torch.float64)
        counter[name] += rows.shape[0]

    # -- per-channel histogram --------------------------------------------
    def _acc_channel_hist(self, name: str, flat: torch.Tensor, phase: str):
        # flat: [T, C]
        C = int(flat.shape[-1])
        B = self.per_channel_num_bins

        # allocate + set per-channel range on first FP batch
        if phase == "fp" and name not in self._ch_range:
            # per-channel absmax over rows in this batch (with 10% margin)
            r = (flat.abs().amax(dim=0).to(torch.float32).cpu() * 1.10) + 1e-6
            self._ch_range[name] = r  # [C]
            self._ch_hist_fp[name] = torch.zeros(C, B, dtype=torch.float32)
            self._ch_hist_q[name] = torch.zeros(C, B, dtype=torch.float32)

        r = self._ch_range.get(name)
        if r is None:
            return

        rows = flat.to(torch.float32).cpu()  # [T, C]
        # normalize each column into [0, B-1] then use one-hot scatter accumulation
        # bin = clamp(round((x + r_c) / (2 r_c) * B), 0, B-1)
        denom = (2.0 * r).clamp_min(1e-12)  # [C]
        norm = ((rows + r) / denom).clamp(0.0, 1.0) * (B - 1)
        bins = norm.round().to(torch.long)  # [T, C]

        # scatter-add per column: for each column c, count occurrences of each bin
        # cheapest: use torch.zeros(C, B) and scatter_add on dim=1
        target = self._ch_hist_fp if phase == "fp" else self._ch_hist_q
        # accumulate: for each row, +1 to (c, bins[t, c])
        ones = torch.ones_like(bins, dtype=torch.float32)
        target[name].scatter_add_(dim=1, index=bins.T, src=ones.T)

    # -- deterministic paired cosine buffer -------------------------------
    def _capture_cosine(self, name: str, flat: torch.Tensor, phase: str):
        cap = self.cosine_max_tokens
        counter = self._cos_fp_n if phase == "fp" else self._cos_q_n
        buf = self._cos_fp if phase == "fp" else self._cos_q

        if counter[name] >= cap:
            return

        remaining = cap - counter[name]
        take = flat[:remaining].to(torch.float16).cpu()  # deterministic first-N
        C = int(take.shape[-1])
        if name not in buf:
            buf[name] = torch.zeros(cap, C, dtype=torch.float16)
        buf[name][counter[name] : counter[name] + take.shape[0]] = take
        counter[name] += int(take.shape[0])

    # -- per-channel activation kurtosis (FP phase only) ------------------
    def _acc_kurtosis(self, name: str, flat: torch.Tensor, phase: str):
        """
        Stream per-channel raw moments (E[X^k], k=1..4) in float64.

        Only the FP baseline is accumulated: this metric feeds pre-quant
        decisions (rotation / SmoothQuant), so a Q-side copy would be
        circular. Reuses ``max_tokens`` as the token-count cap for
        consistency with ``_acc_tensor_hist``. Sampling is deterministic
        first-N (unlike ``_acc_tensor_hist``'s random subsample); an
        unbiased subsample is fine for moment estimation and the head
        ordering avoids re-materializing indices on every batch.
        """
        if phase != "fp":
            return
        if self._k_n[name] >= self.max_tokens:
            return

        remaining = self.max_tokens - self._k_n[name]
        rows = flat[:remaining] if flat.shape[0] > remaining else flat
        x = rows.to(torch.float64).cpu()  # [T, C]
        if x.numel() == 0:
            return

        if name not in self._k_sum:
            C = int(x.shape[-1])
            self._k_sum[name] = torch.zeros(C, dtype=torch.float64)
            self._k_sum2[name] = torch.zeros(C, dtype=torch.float64)
            self._k_sum3[name] = torch.zeros(C, dtype=torch.float64)
            self._k_sum4[name] = torch.zeros(C, dtype=torch.float64)

        x2 = x.pow(2)
        self._k_sum[name] += x.sum(dim=0)
        self._k_sum2[name] += x2.sum(dim=0)
        self._k_sum3[name] += (x2 * x).sum(dim=0)
        self._k_sum4[name] += x2.pow(2).sum(dim=0)
        self._k_n[name] += int(x.shape[0])


# --------------------------------------------------------------- statistics
def _hist_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-10) -> float:
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return float((p * (p.log() - q.log())).sum().item())


def _per_channel_kl(
    hf: torch.Tensor, hq: torch.Tensor | None, eps: float = 1e-10
) -> torch.Tensor | None:
    """Per-row KL(P||Q) for a [C, B] histogram pair. Returns [C] tensor."""
    if hq is None:
        return None
    hf = hf.to(torch.float64)
    hq = hq.to(torch.float64)
    row_sum_f = hf.sum(dim=1, keepdim=True).clamp_min(eps)
    row_sum_q = hq.sum(dim=1, keepdim=True).clamp_min(eps)
    p = (hf / row_sum_f).clamp_min(eps)
    q = (hq / row_sum_q).clamp_min(eps)
    kl = (p * (p.log() - q.log())).sum(dim=1)
    # zero out channels with no support in either pass
    valid = (row_sum_f.squeeze(1) > eps) & (row_sum_q.squeeze(1) > eps)
    kl = torch.where(valid, kl, torch.zeros_like(kl))
    return kl


def _kurtosis_from_moments(
    s1: torch.Tensor,
    s2: torch.Tensor,
    s3: torch.Tensor,
    s4: torch.Tensor,
    n: int,
    var_eps: float = 1e-12,
) -> torch.Tensor | None:
    """
    Per-channel excess (Fisher) kurtosis from streaming raw-moment sums.

    Given ``s_k = sum_t x_t^k`` collected in float64, define raw moments
    ``m_k = s_k / n`` and the central fourth moment

        E[(X - mu)^4] = m4 - 4 m1 m3 + 6 m1^2 m2 - 3 m1^4.

    Excess kurtosis is that divided by ``var^2 = (m2 - m1^2)^2`` minus 3.

    This is the two-pass identity applied to a single pass of raw moments.
    It is exact in exact arithmetic; in float64 it is stable when
    ``m1^2`` is not enormous relative to ``m2`` — which holds for
    post-LayerNorm activations (roughly zero mean, unit-ish variance).
    Channels whose variance falls below ``var_eps`` are treated as
    degenerate and set to 0 to avoid divide-by-zero blow-ups (a constant
    channel has no meaningful kurtosis and, more importantly, presents no
    quantization difficulty).
    """
    if n <= 3:
        return None
    n_f = float(n)
    m1 = s1 / n_f
    m2 = s2 / n_f
    m3 = s3 / n_f
    m4 = s4 / n_f
    var = m2 - m1.pow(2)
    central_m4 = m4 - 4.0 * m1 * m3 + 6.0 * m1.pow(2) * m2 - 3.0 * m1.pow(4)
    kurt = torch.zeros_like(var)
    valid = var > var_eps
    kurt[valid] = central_m4[valid] / var[valid].pow(2) - 3.0
    return kurt


def _paired_metrics(
    fp: torch.Tensor | None,
    q: torch.Tensor | None,
    n: int,
    eps: float = 1e-8,
) -> dict[str, float] | None:
    """
    Paired token-wise metrics from the deterministic first-N buffers.

    Returns cosine similarity stats plus MSE / NMSE, all computed from the
    same aligned ``fp[:n]``, ``q[:n]`` tensors — the extra cost over cosine
    alone is negligible.

    - MSE  = mean over token × channel of (fp - q)^2, in activation units^2.
    - NMSE = MSE / mean(fp^2). Scale-invariant, cross-layer comparable.
      Equivalent to ``1 - R^2`` when fp has zero mean; typical range is
      1e-6 (near-lossless) to 1e-1 (heavy damage).
    """
    if fp is None or q is None or n <= 0:
        return None
    a = fp[:n].to(torch.float32)
    b = q[:n].to(torch.float32)

    # ---- cosine (token-wise) ----
    dot = (a * b).sum(dim=-1)
    na = a.norm(dim=-1).clamp_min(eps)
    nb = b.norm(dim=-1).clamp_min(eps)
    cos = dot / (na * nb)
    cos = torch.nan_to_num(cos, nan=0.0, posinf=1.0, neginf=-1.0)
    cos_p1 = (
        float(torch.quantile(cos, 0.01).item()) if n >= 100 else float(cos.min().item())
    )

    # ---- paired MSE / NMSE ----
    diff = a - b
    mse = float(diff.pow(2).mean().item())
    fp_energy = float(a.pow(2).mean().item())
    nmse = mse / (fp_energy + eps)

    return {
        "cos_mean": float(cos.mean().item()),
        "cos_min": float(cos.min().item()),
        "cos_p1": cos_p1,
        "mse": mse,
        "nmse": nmse,
        "n": int(n),
    }


def _to_device(batch, model: torch.nn.Module):
    """Move a batch to the model's primary device. Best-effort for offloaded models."""
    try:
        device = next(model.parameters()).device
    except StopIteration:
        return batch

    def _move(t):
        return t.to(device) if isinstance(t, torch.Tensor) else t

    if isinstance(batch, Mapping):
        return {k: _move(v) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_move(v) for v in batch)
    return _move(batch)
