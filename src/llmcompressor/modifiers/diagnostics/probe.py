"""
Standalone probe for measuring per-Linear activation statistics comparing the
FP baseline and the fully-quantized (W+A) deployment path of a model.

Why a probe (not a modifier)? Compression is destructive and progressive:
by the time the calibration pipeline reaches subgraph K, subgraphs 0..K-1
already carry fake-quant weights in-place, so a "first pass" during
calibration is not a pure FP baseline. To get an unambiguous FP-vs-quant
comparison, the FP-side statistics must be captured **before** ``oneshot``
runs, and the quant-side statistics **after** ``oneshot`` returns (at which
point ``QuantizationMixin.end_calibration`` has enabled W+A fake-quant on
forward).

Metrics reported per targeted Linear:

- ``cosine_sim_mean`` / ``cosine_sim_min`` / ``cosine_sim_p1``: token-wise
  cosine similarity between paired FP and quant outputs. Direction-only,
  scale-invariant — the sensitive detector of "quantization slightly
  rotated every token".
- ``activation_mse`` / ``activation_nmse``: paired L2 error and normalized
  MSE (``MSE / mean(fp^2)``) between FP and quant outputs, computed from
  the same deterministic first-N buffer that powers cosine. NMSE is the
  cross-layer-comparable, primary damage indicator.
- ``activation_kurtosis_max`` / ``_mean`` / ``_median`` / ``_p95``:
  excess (Fisher) kurtosis of the **FP** activation, computed per output
  channel via streaming raw moments and reduced across channels. Only the
  FP-side kurtosis is reported: this metric drives *pre-quant* decisions
  (whether to enable rotation / SmoothQuant), so measuring it post-quant
  would be circular. ``_max`` is the worst-channel value; ``_p95`` is the
  robust cross-layer signal that reflects *how widespread* the heavy-
  tailedness is.
- ``channel_scale_kurtosis``: excess kurtosis of the *channel-scale*
  distribution (i.e. kurtosis of the [C] vector of per-channel absmax).
  Heavy-tailed channel-scale distributions imply outlier magnitude is
  concentrated in a small number of channels — the precondition for
  rotation (SpinQuant / QuaRot) and SmoothQuant benefit.
- ``activation_mu_mean`` / ``_median`` / ``_p95`` / ``_max``: per-token
  QuIP-style incoherence ``mu(x_t) = max_c|x[t,c]| * sqrt(C) / ||x_t||_2``,
  aggregated across tokens. Computed on the Linear's **output** activation.
  Direct, causally-exact predictor of Hadamard-rotation payoff: an
  isotropic vector has mu ≈ sqrt(log C) (~3 for C=6144), a single-channel
  outlier has mu = sqrt(C) (~78), and Hadamard is designed to collapse mu
  back to O(sqrt(log C)). Prefer this over channel-wise kurtosis when
  deciding R1 / R2 / R4 enablement.
- ``activation_mu_*_input`` (only when ``hook_inputs=True``): same mu
  statistics but on the Linear's **input** activation. This is what
  actually gets fake-quantized in W8A8 (dynamic per-token INT8), so
  input-side mu is the quantitatively correct predictor of activation
  quantization damage. It also exposes rotation / smoothing effects that
  are invisible on the output side: R1 shows up as low mu on
  qkv/gate/up **inputs** (LN output), R4 as low mu on down_proj
  **input** (SwiGLU product), SmoothQuant as low mu on qkv/gate/up
  **inputs**. ``activation_mu_ref_iso_input`` uses the Linear's *input*
  dimension (not output), so cross-layer normalisation still works when
  in/out shapes differ (e.g. down_proj: in=16384, out=6144).
- If ``per_channel=True``: also dumps the full
  ``activation_kurtosis_per_channel`` array so you can locate exactly
  which channel indices are the outlier features (index-consistency
  across layers is the classic outlier-feature signature).
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from compressed_tensors.utils import match_named_modules
from loguru import logger

from ._plots import downsample_maxabs_2d, plot_diagnostics
from ._sinks import MetricSink

__all__ = ["ActivationProbe"]


class ActivationProbe:
    """
    Paired FP-vs-quant activation diagnostics over every targeted
    ``torch.nn.Linear`` output.

    :param targets: name/class patterns to match (default ``("Linear",)``).
    :param ignore: name patterns to skip.
    :param max_tokens: cap on FP tokens used for streaming per-channel
        kurtosis moments (per module).
    :param per_channel: if True, dumps the full per-channel kurtosis array
        alongside the reduced scalars, so you can identify individual
        outlier-feature channel indices. Off by default because these
        arrays can be large (C floats per targeted Linear).
    :param cosine_max_tokens: number of paired tokens stored (fp16) per
        module for cosine similarity + NMSE. Uses deterministic first-N
        ordering so FP and quant passes align even without shared RNG
        state.
    :param hook_inputs: also capture per-token incoherence mu on the
        Linear's *input* activation via a forward-pre-hook. This is
        strictly recommended: input-side mu is what predicts activation
        quantization damage (W8A8 quantizes Linear inputs, not outputs),
        and it exposes rotation / smoothing effects that are invisible
        on outputs due to mathematical invariance of those transforms.
        Cost is negligible (one ``amax`` + one ``norm`` per batch per
        module). Default ``True``.
    :param wandb_run: an already-``wandb.init``'d run object; if provided,
        results are logged there.
    :param plot: emit bar-chart PNGs alongside JSON when ``dump()`` is
        called. Reads a sibling ``weight_metrics.json`` in the same
        directory (if present) so the combined figure also includes
        weight kurtosis/MSE. Silently skipped if matplotlib is
        unavailable.
    :param sequential_targets: layer class names / regex patterns that
        define the per-subgraph unit for sequential execution. When
        ``None``, targets are auto-inferred from the model's
        ``_no_split_modules`` (matches the default used by ``oneshot`` /
        ``SequentialPipeline``). Set this to e.g.
        ``["LlamaDecoderLayer"]`` or ``["MiMoV2DecoderLayer"]`` only when
        the model doesn't advertise ``_no_split_modules``.
    :param sequential_offload_device: where activations between subgraphs
        are parked between fetches. ``"cpu"`` is the memory-safe default;
        set to the onload device (or ``None``) if activations fit
        comfortably.
    :param sequential_ignore: regex patterns for functions/methods the fx
        tracer should skip during ``trace_subgraphs``. Same semantics as
        ``DatasetArguments.tracing_ignore``.
    """

    def __init__(
        self,
        targets: str | Iterable[str] = ("Linear",),
        ignore: Iterable[str] | None = None,
        max_tokens: int = 8192,
        per_channel: bool = False,
        cosine_max_tokens: int = 512,
        hook_inputs: bool = True,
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
        self.max_tokens = max_tokens
        self.per_channel = per_channel
        self.cosine_max_tokens = cosine_max_tokens
        self.hook_inputs = hook_inputs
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

        # per-channel running absmax (FP phase only). Feeds
        # ``channel_scale_kurtosis`` — a rotation / SmoothQuant benefit
        # predictor based on heavy-tailedness of the channel-scale
        # distribution.
        self._ch_absmax_fp: dict[str, torch.Tensor] = {}  # [C], float32

        # per-token QuIP incoherence mu (FP phase only). Stored as a list
        # of small CPU float32 tensors that are concatenated at compute
        # time — one scalar per token so memory is O(max_tokens) per
        # module. Distinct from ``activation_kurtosis`` which reduces on
        # the *token* axis: mu reduces on the *channel* axis and is the
        # metric that actually predicts Hadamard-rotation benefit.
        self._mu_n: dict[str, int] = defaultdict(int)
        self._mu_vals: dict[str, list[torch.Tensor]] = defaultdict(list)

        # Parallel mu accumulators for the Linear *input* side, populated
        # only when ``hook_inputs=True``. Input mu is what actually
        # predicts activation quant damage (W8A8 fake-quants Linear
        # inputs, not outputs), and is the only place where rotation /
        # smoothing effects are visible on non-residual-writing Linears
        # (qkv/gate/up outputs are invariant under R1; R4 leaves down
        # output invariant; SmoothQuant leaves all Linear outputs
        # invariant). ``_c_in[name]`` tracks the input dim so
        # ``mu_ref_iso_input = sqrt(log C_in)`` is normalised against the
        # correct C (differs from output for e.g. down_proj).
        self._mu_n_in: dict[str, int] = defaultdict(int)
        self._mu_vals_in: dict[str, list[torch.Tensor]] = defaultdict(list)
        self._c_in: dict[str, int] = {}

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
        if not self._cos_fp:
            logger.warning(
                "ActivationProbe.record_quant called before record_fp; "
                "cosine / NMSE will not be computable."
            )
        self._record(model, dataloader, num_batches, phase="q")

    def compute(self) -> dict[str, dict[str, Any]]:
        """Materialize per-module metrics and return the results dict."""
        results: dict[str, dict[str, Any]] = {}
        # Canonical layer set: everything that saw an FP forward pass.
        # ``_ch_absmax_fp`` is populated unconditionally on the FP hook,
        # so its key set is the authoritative "what layers we saw".
        for name in self._ch_absmax_fp.keys():
            row: dict[str, Any] = {}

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

            # cross-channel kurtosis on the per-channel absmax vector —
            # rotation / SmoothQuant benefit predictor. High values mean
            # the channel-scale distribution has a heavy top-K tail,
            # which is exactly what these interventions redistribute.
            ch_max = self._ch_absmax_fp[name]
            if ch_max.numel() > 3:
                s = ch_max.to(torch.float64)
                s = s - s.mean()
                v = s.pow(2).mean()
                if float(v.item()) > 1e-12:
                    row["channel_scale_kurtosis"] = float(
                        (s.pow(4).mean() / v.pow(2) - 3.0).item()
                    )

            # per-token QuIP incoherence mu — direct Hadamard-rotation
            # benefit predictor. Reference points:
            #   isotropic Gaussian : mu ~ sqrt(log C)   (~2.9 for C=6144)
            #   one-hot            : mu = sqrt(C)       (~78 for C=6144)
            # ``activation_mu_ref_iso`` is provided for cross-layer
            # normalisation (C differs across projections, e.g. qkv vs
            # down_proj input).
            mu_chunks = self._mu_vals.get(name)
            if mu_chunks:
                mu_all = torch.cat(mu_chunks)
                if mu_all.numel() > 0:
                    row["activation_mu_mean"] = float(mu_all.mean().item())
                    row["activation_mu_median"] = float(mu_all.median().item())
                    row["activation_mu_max"] = float(mu_all.max().item())
                    if mu_all.numel() >= 20:
                        row["activation_mu_p95"] = float(
                            torch.quantile(mu_all, 0.95).item()
                        )
                    else:
                        row["activation_mu_p95"] = float(mu_all.max().item())
                    row["activation_mu_tokens"] = float(mu_all.numel())
                    # sqrt(log C) reference for the module's own C
                    # (recorded on the absmax accumulator, which sees the
                    # same output channel count).
                    row["activation_mu_ref_iso"] = float(
                        math.sqrt(math.log(max(2, ch_max.numel())))
                    )

            # Input-side mu (parallel to output-side). Kept under
            # ``_input`` suffixed keys so backward-compat consumers that
            # read the plain ``activation_mu_*`` keys continue to see
            # output values. ``mu_ref_iso_input`` uses the input dim
            # recorded in ``_c_in[name]``, which for asymmetric
            # projections (down_proj: in=intermediate, out=hidden) is
            # meaningfully different from the output-side ref.
            mu_chunks_in = self._mu_vals_in.get(name)
            if mu_chunks_in:
                mu_all_in = torch.cat(mu_chunks_in)
                if mu_all_in.numel() > 0:
                    row["activation_mu_mean_input"] = float(mu_all_in.mean().item())
                    row["activation_mu_median_input"] = float(mu_all_in.median().item())
                    row["activation_mu_max_input"] = float(mu_all_in.max().item())
                    if mu_all_in.numel() >= 20:
                        row["activation_mu_p95_input"] = float(
                            torch.quantile(mu_all_in, 0.95).item()
                        )
                    else:
                        row["activation_mu_p95_input"] = float(mu_all_in.max().item())
                    row["activation_mu_tokens_input"] = float(mu_all_in.numel())
                    c_in = self._c_in.get(name, 0)
                    if c_in > 1:
                        row["activation_mu_ref_iso_input"] = float(
                            math.sqrt(math.log(c_in))
                        )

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
        logger.info(f"ActivationProbe: wrote {len(results)} rows -> {path}")

        self._sink.push(results)
        self._sink.close()

        # Persist a downsampled FP activation buffer per Linear (sidecar
        # ``activation_tensors.pt``). Feeds the 3D activation-surface plot.
        # Uses ``_cos_fp`` (already fp16, up to ``cosine_max_tokens`` rows
        # of the FP-side output), trimmed to the actually-filled range and
        # channel-downsampled with max-abs pooling.
        activation_tensors_path: str | None = None
        if self._cos_fp:
            snapshots: dict[str, torch.Tensor] = {}
            for name, buf in self._cos_fp.items():
                n_filled = min(self._cos_fp_n.get(name, 0), buf.shape[0])
                if n_filled <= 0:
                    continue
                # Trim to filled tokens; downsample channels only (keep
                # token axis intact so users can see per-token outlier
                # spikes, which is where "massive activations" appear).
                trimmed = buf[:n_filled].to(torch.float32)
                snapshots[name] = (
                    downsample_maxabs_2d(trimmed, max_h=n_filled, max_w=128)
                    .to(torch.float16)
                    .contiguous()
                )
            if snapshots:
                activation_tensors_path = os.path.join(
                    parent or ".", "activation_tensors.pt"
                )
                torch.save(snapshots, activation_tensors_path)
                logger.info(
                    f"ActivationProbe: wrote {len(snapshots)} tensor snapshots "
                    f"-> {activation_tensors_path}"
                )

        if self.plot:
            # Emit PNGs into <parent>/plots/. Look for sibling sidecar
            # files so the combined figure carries weight metrics and the
            # top-layer 3D value surfaces get drawn.
            weight_tensors_path = (
                os.path.join(parent, "weight_tensors.pt")
                if parent
                else "weight_tensors.pt"
            )
            plot_diagnostics(
                out_dir=os.path.join(parent, "plots") if parent else "plots",
                activation_metrics=results,
                companion_weight_json=(
                    os.path.join(parent, "weight_metrics.json")
                    if parent
                    else "weight_metrics.json"
                ),
                companion_weight_tensors=weight_tensors_path,
                companion_activation_tensors=activation_tensors_path,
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
                "ActivationProbe: no Linear modules matched "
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
            if self.hook_inputs:
                handles.append(
                    m.register_forward_pre_hook(self._make_pre_hook(name, phase))
                )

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
                    "ActivationProbe sequential mode requires dict-like "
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
                "ActivationProbe: trace_subgraphs produced 0 subgraphs for "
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
            self._capture_cosine(name, flat, phase)
            self._acc_kurtosis(name, flat, phase)
            self._acc_channel_absmax(name, flat, phase)
            self._acc_mu(name, flat, phase)

        return hook

    def _make_pre_hook(self, name: str, phase: str):
        """Forward-pre-hook: captures per-token mu on the Linear *input*.

        Only computes mu (no kurtosis / cosine / channel absmax) — those
        are output-side by design (kurtosis is a distributional shape
        indicator on module output, and paired cosine / NMSE compare
        FP vs quant outputs). Input mu is the extra signal that
        specifically enables seeing rotation / smoothing effects.
        """

        def hook(_module, args):
            if not args:
                return
            x = args[0]
            if not torch.is_tensor(x) or not torch.is_floating_point(x):
                return
            flat = x.detach().reshape(-1, x.shape[-1])  # [T, C_in]
            self._acc_mu_input(name, flat, phase)

        return hook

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
        circular. Sampling is deterministic first-N; an unbiased
        subsample is fine for moment estimation.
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

    # -- per-channel running absmax (FP phase only) ------------------------
    def _acc_channel_absmax(self, name: str, flat: torch.Tensor, phase: str):
        """
        Running max of |x| per output channel. Feeds
        ``channel_scale_kurtosis`` — a rotation / SmoothQuant benefit
        predictor.

        FP-only: rotation is a pre-quant transform, so the channel-scale
        distribution is defined on the FP-side. Cheap (one ``amax`` per
        batch).
        """
        if phase != "fp":
            return
        batch_absmax = flat.abs().amax(dim=0).to(torch.float32).cpu()  # [C]
        prev = self._ch_absmax_fp.get(name)
        if prev is None:
            self._ch_absmax_fp[name] = batch_absmax
        else:
            self._ch_absmax_fp[name] = torch.maximum(prev, batch_absmax)

    # -- per-token QuIP incoherence mu (FP phase only) ---------------------
    def _acc_mu(self, name: str, flat: torch.Tensor, phase: str):
        """
        Per-token incoherence

            mu(x_t) = max_c |x[t,c]| * sqrt(C) / ||x_t||_2

        collected as a stream of scalars (one per token). This is the
        direct predictor of Hadamard-rotation payoff: an isotropic
        vector has mu ~ sqrt(log C); a one-hot has mu = sqrt(C). Random
        Hadamard rotation forces mu to O(sqrt(log C)) w.h.p., so a
        layer with high pre-rotation mu is one where R1 / R2 / R4
        actually redistributes outlier mass instead of just re-hashing
        near-isotropic activations.

        FP-only: this metric drives a pre-quant decision (whether to
        enable rotation), so measuring it post-quant would be circular.
        Sampling is deterministic first-N to stay comparable across
        runs.
        """
        if phase != "fp":
            return
        if self._mu_n[name] >= self.max_tokens:
            return

        remaining = self.max_tokens - self._mu_n[name]
        rows = flat[:remaining] if flat.shape[0] > remaining else flat
        if rows.numel() == 0 or rows.shape[-1] < 2:
            return

        x = rows.to(torch.float32)
        C = int(x.shape[-1])
        absmax = x.abs().amax(dim=-1)  # [T]
        l2 = x.norm(dim=-1).clamp_min(1e-8)  # [T]
        mu = absmax * math.sqrt(C) / l2  # [T]
        # Tokens with all-zero activations (e.g. padding after a zeroed
        # LayerNorm) yield l2 ≈ eps and can spike mu artificially. Drop
        # them rather than clamping: they carry no rotation signal.
        keep = absmax > 1e-6
        if keep.any():
            mu = mu[keep]
            self._mu_vals[name].append(mu.detach().cpu())
            self._mu_n[name] += int(mu.numel())

    # -- per-token QuIP incoherence mu on Linear *input* (FP phase only) --
    def _acc_mu_input(self, name: str, flat: torch.Tensor, phase: str):
        """Same as ``_acc_mu`` but on the Linear's input tensor.

        Populated by the forward-pre-hook when ``hook_inputs=True``.
        Records the input channel count in ``_c_in[name]`` so that
        ``compute()`` can build ``mu_ref_iso_input = sqrt(log C_in)``
        against the correct dimension (which for e.g. ``down_proj`` is
        the intermediate size ``16384``, not the residual width).
        """
        if phase != "fp":
            return
        if self._mu_n_in[name] >= self.max_tokens:
            return

        remaining = self.max_tokens - self._mu_n_in[name]
        rows = flat[:remaining] if flat.shape[0] > remaining else flat
        if rows.numel() == 0 or rows.shape[-1] < 2:
            return

        x = rows.to(torch.float32)
        C = int(x.shape[-1])
        self._c_in.setdefault(name, C)
        absmax = x.abs().amax(dim=-1)
        l2 = x.norm(dim=-1).clamp_min(1e-8)
        mu = absmax * math.sqrt(C) / l2
        keep = absmax > 1e-6
        if keep.any():
            mu = mu[keep]
            self._mu_vals_in[name].append(mu.detach().cpu())
            self._mu_n_in[name] += int(mu.numel())


# --------------------------------------------------------------- statistics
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
