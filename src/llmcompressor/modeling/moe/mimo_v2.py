import torch
import torch.nn.functional as F
from compressed_tensors import align_module_device, get_execution_device
from loguru import logger
from transformers import PreTrainedModel

from llmcompressor.modeling.fuse import fuse_norm_linears


class LinearRouter(torch.nn.Module):
    """
    Router wrapper used at quantization time only.

    ``MiMoV2MoEGate`` stores its projection as a raw ``nn.Parameter`` (``weight``).
    SpinQuant needs an ``nn.Linear`` to fuse R1 into (the transform target regex
    is ``re:.*mlp\\.gate\\.linear$``), so this class exposes the router weight
    as a child ``nn.Linear`` named ``linear``.
    """

    def __init__(self, router: torch.nn.Module):
        super().__init__()
        self.top_k = router.top_k
        self.n_routed_experts = router.n_routed_experts
        self.routed_scaling_factor = router.routed_scaling_factor
        self.scoring_func = router.scoring_func
        self.topk_method = router.topk_method
        self.n_group = router.n_group
        self.topk_group = router.topk_group
        self.norm_topk_prob = router.norm_topk_prob
        self.gating_dim = router.gating_dim

        num_experts, hidden_size = router.weight.shape
        exec_device = get_execution_device(router)

        # SpinQuant can only fuse rotations into `nn.Linear`/ `nn.Embedding`, so
        # this exposes the router projection to R1 (keeping routing invariant).
        with align_module_device(router, exec_device):
            self.linear = torch.nn.Linear(
                hidden_size,
                num_experts,
                bias=False,
                dtype=router.weight.dtype,
                device=exec_device,
            )
            self.linear.weight.data.copy_(router.weight)

        if hasattr(router, "e_score_correction_bias"):
            src_bias = router.e_score_correction_bias
            with align_module_device(router, exec_device):
                self.e_score_correction_bias = torch.nn.Parameter(
                    src_bias.detach().clone().to(device=exec_device),
                    requires_grad=False,
                )

        # Rewrite outgoing state_dict keys so the saved checkpoint matches the
        # stock `MiMoV2MoEGate` layout (`mlp.gate.weight`, not
        # `mlp.gate.linear.weight`). See `_flatten_linear_state_dict_hook`.
        self._register_state_dict_hook(LinearRouter._flatten_linear_state_dict_hook)

    @staticmethod
    def _flatten_linear_state_dict_hook(module, state_dict, prefix, local_metadata):
        """
        Strip the ``linear.`` prefix from every key belonging to
        ``self.linear`` inside this router's state_dict, so the on-disk keys
        line up with the stock ``MiMoV2MoEGate`` (which stores the router
        projection as a raw ``nn.Parameter`` named ``weight``).

        Example:
          ``model.layers.7.mlp.gate.linear.weight`` -> ``model.layers.7.mlp.gate.weight``
        """
        inner_prefix = f"{prefix}linear."
        inner_keys = [k for k in state_dict.keys() if k.startswith(inner_prefix)]
        if not inner_keys:
            return

        non_weight_keys = [k for k in inner_keys if not k.endswith(".weight")]
        if non_weight_keys:
            raise RuntimeError(
                "LinearRouter._flatten_linear_state_dict_hook: found extra "
                f"state on `linear` besides `.weight` ({non_weight_keys}). "
                "This usually means QuantizationModifier compressed the "
                "router. Add `re:.*mlp\\.gate\\.linear$` to its `ignore` "
                "list so `mlp.gate` (via LinearRouter) stays unquantized, "
                "then re-run."
            )

        for old_key in inner_keys:
            new_key = f"{prefix}{old_key[len(inner_prefix):]}"
            state_dict[new_key] = state_dict.pop(old_key)

    def forward(self, hidden_states: torch.Tensor):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(
            hidden_states.type(torch.float32),
            self.linear.weight.type(torch.float32),
            None,
        )
        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        else:
            raise NotImplementedError(
                f"Unsupported scoring function for MoE gating: {self.scoring_func}"
            )

        if self.topk_method == "noaux_tc":
            if self.training:
                raise ValueError(
                    "MiMoV2 noaux_tc routing is only implemented for inference."
                )
            scores_for_choice = scores.view(
                bsz * seq_len, -1
            ) + self.e_score_correction_bias.unsqueeze(0)
            group_scores = (
                scores_for_choice.view(bsz * seq_len, self.n_group, -1)
                .topk(2, dim=-1)[0]
                .sum(dim=-1)
            )
            group_idx = torch.topk(
                group_scores, k=self.topk_group, dim=-1, sorted=False
            )[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(
                    bsz * seq_len,
                    self.n_group,
                    self.n_routed_experts // self.n_group,
                )
                .reshape(bsz * seq_len, -1)
            )
            tmp_scores = scores_for_choice.masked_fill(
                ~score_mask.bool(), float("-inf")
            )
            _, topk_idx = torch.topk(tmp_scores, k=self.top_k, dim=-1, sorted=False)
            topk_weight = scores.gather(1, topk_idx)
        else:
            raise NotImplementedError(
                f"Unsupported TopK function for MoE gating: {self.topk_method}"
            )

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight


def _is_mimo_moe_mlp(mlp: torch.nn.Module) -> bool:
    """Structural detection of an MoE ``mlp`` (``MiMoV2MoE``) vs a dense
    ``MiMoV2MLP``. We check the ``mlp`` object rather than the gate itself
    because gate detection via ``hasattr(gate, ...)`` is unreliable when the
    router is disk/CPU-offloaded (some accelerate/offload hooks make
    attribute probes on offloaded modules fail).

    An MoE layer always has ``mlp.experts`` (an ``nn.ModuleList``) and
    ``mlp.gate``. A dense layer has neither.
    """
    experts = getattr(mlp, "experts", None)
    return isinstance(experts, torch.nn.ModuleList) and hasattr(mlp, "gate")


def _input_layernorm_consumers(layer: torch.nn.Module) -> list[torch.nn.Linear]:
    """Only ``self_attn.qkv_proj`` reads from ``input_layernorm`` (sequential
    block). Fused QKV means a single consumer instead of q/k/v triplet."""
    return [layer.self_attn.qkv_proj]


def _post_attention_layernorm_consumers(
    layer: torch.nn.Module,
) -> list[torch.nn.Linear]:
    """All ``nn.Linear`` consumers of ``post_attention_layernorm``:
    * dense layer (``moe_layer_freq[0] == 0``): ``mlp.gate_proj`` + ``mlp.up_proj``.
    * MoE layer: the wrapped router ``mlp.gate.linear`` plus every expert's
      ``gate_proj`` + ``up_proj``. Expert ``down_proj``s are NOT consumers
      of the norm (they read the MLP activation, not the residual)."""
    mlp = layer.mlp
    if _is_mimo_moe_mlp(mlp):
        router = mlp.gate
        # Router MUST already be wrapped by the earlier router-wrapping pass.
        # Falling through to the dense branch here would (a) miss the R1
        # rotation of the router and (b) crash on `mlp.gate_proj` which does
        # not exist on ``MiMoV2MoE``. Raise loudly instead of silently
        # producing a wrong recipe.
        assert isinstance(router, LinearRouter), (
            "MoE layer's `mlp.gate` was not wrapped as LinearRouter. "
            "This is a bug in `prepare_mimo_v2_for_spinquant`."
        )
        linears: list[torch.nn.Linear] = [router.linear]
        for expert in mlp.experts:
            linears.append(expert.gate_proj)
            linears.append(expert.up_proj)
        return linears
    return [mlp.gate_proj, mlp.up_proj]


def prepare_mimo_v2_for_spinquant(model: PreTrainedModel):
    """
    Prepare a ``MiMoV2ForCausalLM`` model for SpinQuant R1 rotation.

    All transformations are lossless:

    1. Replace each MoE router ``MiMoV2MoEGate`` with :class:`LinearRouter`
       so R1 can be fused into the router weight. The router reads the
       (rotated) residual stream and must rotate with it.
    2. Fuse each ``input_layernorm`` scale into its only consumer
       ``self_attn.qkv_proj``. After fusion the norm is set to ones and
       commutes freely with R1.
    3. Fuse each ``post_attention_layernorm`` scale into all of its
       consumers per-layer (dense: gate/up; MoE: router.linear + every
       expert's gate/up).

    The final ``model.norm -> lm_head`` fusion is left to
    :class:`SpinQuantModifier` (must run after ``untie_word_embeddings``,
    hence not here).

    ONLY R1 IS SUPPORTED for MiMoV2 with ``attention_projection_layout ==
    "fused_qkv"``. R2/R3/R4 would touch the output side of ``qkv_proj``
    (which packs Q, K and V in TP8-interleaved order) and mix the three
    slices together, destroying attention. Callers must configure
    ``SpinQuantModifier(rotations=["R1"])``.

    Call BEFORE ``oneshot`` (or before instantiating ``SpinQuantModifier``).
    """
    # Precondition: layernorm_epsilon must be set. MiMoV2 uses MiMoV2RMSNorm
    # (variance-only, no mean-centering) so scale-fusion is exact.
    assert (
        getattr(model.config, "layernorm_epsilon", None) is not None
    ), "SpinQuant requires MiMoV2RMSNorm; config.layernorm_epsilon is None."
    # Sanity: warn (via assertion) if the checkpoint isn't fused-qkv. The
    # mapping in `spinquant/mappings.py` targets `self_attn.qkv_proj` and
    # would silently no-op on a `split` layout.
    layout = getattr(model.config, "attention_projection_layout", "split")
    assert layout == "fused_qkv", (
        "prepare_mimo_v2_for_spinquant expects "
        "`attention_projection_layout=='fused_qkv'` (got "
        f"'{layout}'). For the 'split' layout use the default Llama-style "
        "SpinQuant mapping instead."
    )

    num_routers = 0
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not _is_mimo_moe_mlp(mlp):
            continue
        gate = mlp.gate
        if isinstance(gate, LinearRouter):
            continue
        mlp.gate = LinearRouter(gate)
        num_routers += 1

    for layer in model.model.layers:
        fuse_norm_linears(layer.input_layernorm, _input_layernorm_consumers(layer))
        fuse_norm_linears(
            layer.post_attention_layernorm,
            _post_attention_layernorm_consumers(layer),
        )

    logger.info(f"Prepared {num_routers} MiMoV2 router(s) for SpinQuant")
    return model
