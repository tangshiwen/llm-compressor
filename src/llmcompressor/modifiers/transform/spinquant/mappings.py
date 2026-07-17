from loguru import logger
from pydantic import BaseModel, Field, field_validator
from transformers import PreTrainedModel

__all__ = ["SpinQuantMapping", "infer_mapping_from_model"]


class SpinQuantMapping(BaseModel):
    """
    SpinQuant needs to know the entire architecture of the model,
    as R1, R2, R3, and R4 rotations need to be applied to specific
    layers (https://arxiv.org/pdf/2405.16406 Fig. 1).

    :param embedding: name or regex of embedding layer
    :param attn: name or regex of attention block in decoder layer
    :param attn_q: name or regex of q_proj layer in attention block
    :param attn_k: name or regex of k_proj layer in attention block
    :param attn_v: name or regex of v_proj layer in attention block
    :param attn_o: name or regex of o_proj layer in attention block
    :param attn_head_dim: head_dim of the attention module, needed
        because R2 needs to be applied "head-wisely" to v_proj and
        o_proj
    :param mlp_in: list of names or regexes for the mlp blocks that
        receive the input to the MLP block, usually up_proj and gate_proj
    :param mlp_out: list of names or regexes for the mlp blocks that
        constitute the output of the MLP block, usually down_proj
    """

    embedding: str

    attn: str
    attn_q: str
    attn_k: str
    attn_v: str
    attn_o: str
    attn_head_dim: int | None = Field(default=None)

    mlp_in: list[str]  # up_proj, gate_proj
    mlp_out: list[str]  # down_proj

    lm_head: str

    @field_validator("mlp_in", "mlp_out", mode="before")
    def cast_to_list(cls, value):
        if isinstance(value, str):
            return [value]

        return value


_default_mappings = SpinQuantMapping(
    embedding="re:.*embed_tokens$",
    attn="re:.*self_attn$",
    attn_q="re:.*q_proj$",
    attn_k="re:.*k_proj$",
    attn_v="re:.*v_proj$",
    attn_o="re:.*o_proj$",
    mlp_in=["re:.*up_proj$", "re:.*gate_proj$"],
    mlp_out="re:.*down_proj$",
    lm_head="lm_head",
)


# Cohere2MoE: parallel block with batched MoE experts. Experts must be linearized and
# the router converted to an nn.Linear before use; see
# `llmcompressor.modeling.moe.cohere2_moe.prepare_cohere2_moe_for_spinquant`. The router
# (`mlp.gate.linear`) is in `mlp_in` so R1 applies to it, keeping routing invariant.
_cohere2_moe_mappings = SpinQuantMapping(
    embedding="re:.*embed_tokens$",
    attn="re:.*self_attn$",
    attn_q="re:.*q_proj$",
    attn_k="re:.*k_proj$",
    attn_v="re:.*v_proj$",
    attn_o="re:.*o_proj$",
    mlp_in=["re:.*gate_proj$", "re:.*up_proj$", r"re:.*mlp\.gate\.linear$"],
    mlp_out=["re:.*down_proj$"],
    lm_head="lm_head",
)


# MiMoV2 (Xiaomi MiMo v2.5 Pro / Flash): sequential decoder block with
#   * fused QKV projection: a single `self_attn.qkv_proj` of shape
#     `[q_size + k_size + v_size, hidden]`, whose output dim in the Pro
#     checkpoint is stored in TP8-interleaved layout
#     `[q0,k0,v0, q1,k1,v1, ..., q7,k7,v7]`;
#   * MoE MLP `MiMoV2MoE` with `experts = nn.ModuleList[MiMoV2MLP]` (already
#     per-expert `nn.Linear`, no batched-3D weights) and a router `mlp.gate` of
#     type `MiMoV2MoEGate` that stores its projection as a raw `nn.Parameter`.
#
# ONLY R1 IS SUPPORTED.
_mimo_v2_mappings = SpinQuantMapping(
    embedding="re:.*embed_tokens$",
    attn="re:.*self_attn$",
    attn_q=r"re:.*self_attn\.qkv_proj$",
    attn_k=r"re:.*self_attn\.qkv_proj$",
    attn_v=r"re:.*self_attn\.qkv_proj$",
    attn_o=r"re:.*self_attn\.o_proj$",
    mlp_in=[
        "re:.*gate_proj$",
        "re:.*up_proj$",
        r"re:.*mlp\.gate\.linear$",
    ],
    mlp_out=["re:.*down_proj$"],
    lm_head="lm_head",
)


SPINQUANT_MAPPING_REGISTRY: dict[str, SpinQuantMapping] = {
    "LlamaForCausalLM": _default_mappings,
    "Cohere2MoeForCausalLM": _cohere2_moe_mappings,
    "MiMoV2ForCausalLM": _mimo_v2_mappings,
}


def infer_mapping_from_model(model: PreTrainedModel) -> SpinQuantMapping:
    architecture = model.__class__.__name__
    if architecture not in SPINQUANT_MAPPING_REGISTRY:
        logger.info(
            f"Unrecognized model architecture {architecture}. "
            "Falling back to default mappings"
        )

    return SPINQUANT_MAPPING_REGISTRY.get(architecture, _default_mappings)
