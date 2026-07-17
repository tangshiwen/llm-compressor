"""Shared metric sink for W&B.

W&B is imported lazily; if unavailable, log calls are dropped with a warning
rather than raising.
"""

from __future__ import annotations

from typing import Any

from loguru import logger

__all__ = ["MetricSink"]


class MetricSink:
    """
    Fan-out sink that pushes per-layer results to a W&B run.

    Layer index (i.e., insertion order of ``results`` dict) is used as the
    global step, so each metric becomes a scalar-per-layer curve — the
    x-axis reads left-to-right as depth through the model, giving an
    immediate "which layer is worst" view in the W&B UI.
    """

    def __init__(
        self,
        wandb_run: Any = None,
        namespace: str = "quant_diag",
    ):
        self.namespace = namespace.rstrip("/")
        self._wandb = wandb_run

        if self._wandb is not None:
            logger.info(
                f"MetricSink: W&B logging to run {getattr(self._wandb, 'name', '?')}"
            )

    def push(self, results: dict[str, dict[str, Any]]) -> None:
        """Push a per-layer results mapping ``{name: {metric: value, ...}}``."""
        if not results or self._wandb is None:
            return

        ns = self.namespace
        layer_names = list(results.keys())

        # collect the set of scalar metric names across all layers
        scalar_metrics: set[str] = set()
        for row in results.values():
            for k, v in row.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    scalar_metrics.add(k)

        # per-layer scalar logging (x-axis == layer depth)
        for layer_idx, name in enumerate(layer_names):
            row = results[name]
            payload: dict[str, Any] = {"layer_name": name}
            for metric in scalar_metrics:
                v = row.get(metric)
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    continue
                payload[f"{ns}/{metric}"] = float(v)
            try:
                self._wandb.log(payload, step=layer_idx)
            except Exception as e:  # pragma: no cover
                logger.warning(f"MetricSink: wandb.log failed: {e}")

        # sortable summary table
        try:
            import wandb

            columns = ["layer"] + sorted(scalar_metrics)
            table = wandb.Table(columns=columns)
            for name in layer_names:
                row = results[name]
                values = [name] + [
                    row.get(m) if isinstance(row.get(m), (int, float)) else None
                    for m in sorted(scalar_metrics)
                ]
                table.add_data(*values)
            self._wandb.log({f"{ns}/summary_table": table})
        except Exception as e:  # pragma: no cover
            logger.warning(f"MetricSink: wandb table log failed: {e}")

        # top-K channel details as a wandb table (if present)
        if any("top_k_channels" in row for row in results.values()):
            try:
                import wandb

                table = wandb.Table(columns=["layer", "rank", "channel", "kl"])
                for name, row in results.items():
                    for rank, entry in enumerate(row.get("top_k_channels", []) or []):
                        table.add_data(
                            name,
                            rank,
                            int(entry.get("channel", -1)),
                            float(entry.get("kl", 0.0)),
                        )
                self._wandb.log({f"{ns}/top_k_channels": table})
            except Exception as e:  # pragma: no cover
                logger.warning(f"MetricSink: wandb top-K table log failed: {e}")

    def close(self) -> None:  # kept for API compatibility with prior versions
        return
