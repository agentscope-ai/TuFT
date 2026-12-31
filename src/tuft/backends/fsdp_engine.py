"""Torch-native forward/backward utilities for the FSDP training backend.

This module intentionally owns only the small model-execution surface TuFT needs:
model construction, contiguous micro-batching, next-token log-prob extraction, and
loss/backward execution. FSDP wrapping, adapter management, optimizers, checkpoints,
and distributed orchestration remain in :mod:`fsdp_training_backend`.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
from tinker import types
from torch.autograd.function import once_differentiable
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModelForCausalLM

from tuft.backends.loss_inputs import (
    FSDP_BACKEND_OWNED_LOSS_INPUTS,
    batch_loss_fn_input,
    validate_fsdp_loss_fn_inputs,
)
from tuft.loss_fn import get_loss_fn


_RLHF_LOSS_FNS = {"ppo", "grpo", "cispo", "importance_sampling", "dro"}


def _fsdp_world_size() -> int:
    """Number of ranks in the FSDP process group (1 when not distributed)."""

    import torch.distributed as dist

    return dist.get_world_size() if dist.is_initialized() else 1


@dataclass
class FSDPModelConfig:
    """Minimal serializable model configuration used by FSDP workers."""

    path: str
    max_model_len: int
    attn_implementation: str | None = None
    override_config: dict[str, Any] = field(default_factory=dict)
    trust_remote_code: bool = True


@dataclass
class MicroBatch:
    """Padded model inputs/labels plus the true per-sample sequence lengths."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    labels: torch.Tensor
    lengths: list[int]


def _explicit_target_tokens(datum: types.Datum, device: torch.device | str) -> torch.Tensor | None:
    value = (datum.loss_fn_inputs or {}).get("target_tokens")
    if value is None:
        return None
    return value.to_torch().to(device=device, dtype=torch.long).reshape(-1)


def build_base_model(config: FSDPModelConfig) -> Any:
    """Load a single CPU copy of the base model and enable checkpointed training."""

    override = dict(config.override_config)
    attn_implementation = override.pop("attn_implementation", config.attn_implementation)
    hf_config = AutoConfig.from_pretrained(
        config.path,
        trust_remote_code=config.trust_remote_code,
    )
    for key, value in override.items():
        setattr(hf_config, key, value)

    model_kwargs: dict[str, Any] = {
        "config": hf_config,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "trust_remote_code": config.trust_remote_code,
    }
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(config.path, **model_kwargs)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable({"use_reentrant": False})
    return model


def _prepare_micro_batch(data: list[types.Datum], device: torch.device | str) -> MicroBatch:
    """Pad model inputs and labels, honoring explicit Tinker target tokens."""

    if not data:
        raise ValueError("A micro-batch must contain at least one datum")

    sequences = [
        torch.tensor(datum.model_input.to_ints(), dtype=torch.long, device=device) for datum in data
    ]
    lengths = [int(sequence.numel()) for sequence in sequences]
    if any(length == 0 for length in lengths):
        raise ValueError("FSDP forward does not support empty token sequences")

    input_ids = pad_sequence(sequences, batch_first=True, padding_value=0)
    max_len = input_ids.size(1)
    token_positions = torch.arange(max_len, dtype=torch.long, device=device)
    length_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
    attention_mask = (token_positions.unsqueeze(0) < length_tensor.unsqueeze(1)).long()
    position_ids = token_positions.unsqueeze(0).expand(len(data), -1)

    # Standard TuFT/Tinker training data carries already-shifted target_tokens
    # in loss_fn_inputs. Use them when present so the final supervised token of
    # each sample is preserved; fall back to the prior flat-roll convention only
    # for legacy/RLHF-style rows that omit explicit targets.
    flat_labels = torch.roll(torch.cat(sequences), shifts=-1, dims=0)
    labels = []
    offset = 0
    for datum, length in zip(data, lengths, strict=True):
        explicit_targets = _explicit_target_tokens(datum, device)
        if explicit_targets is not None:
            if int(explicit_targets.numel()) != length:
                raise ValueError(
                    "target_tokens length must match model_input length: "
                    f"got {int(explicit_targets.numel())} vs {length}"
                )
            labels.append(explicit_targets)
        else:
            labels.append(flat_labels[offset : offset + length])
        offset += length
    labels_padded = pad_sequence(labels, batch_first=True, padding_value=0)

    return MicroBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        labels=labels_padded,
        lengths=lengths,
    )


# Bound temporary FP32 tensors by vocabulary elements, not only token count.
_LOGPROB_CHUNK_ELEMENTS = 4 * 1024 * 1024


class _TargetLogprobs(torch.autograd.Function):
    """Recompute softmax in backward instead of retaining FP32 vocabulary tensors."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        chunk_size = max(1, _LOGPROB_CHUNK_ELEMENTS // logits.size(-1))
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_labels = labels.reshape(-1)
        out = torch.empty(flat_labels.shape, dtype=dtype, device=logits.device)
        # Custom Function.forward runs without autograd recording, so no chunk's
        # FP32 log-softmax is retained for backward. Explicit dtype also keeps
        # the reduction in FP32 when called inside or outside autocast.
        for start in range(0, flat_logits.size(0), chunk_size):
            end = start + chunk_size
            logprobs = torch.log_softmax(flat_logits[start:end], dim=-1, dtype=dtype)
            out[start:end] = logprobs.gather(-1, flat_labels[start:end, None]).squeeze(-1)
            del logprobs
        ctx.save_for_backward(logits, labels)
        ctx.chunk_size = chunk_size
        return out.view(labels.shape)

    @staticmethod
    @once_differentiable
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        logits, labels = ctx.saved_tensors
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_labels = labels.reshape(-1)
        flat_grad_output = grad_output.reshape(-1)
        # The full input gradient is unavoidable, but stays in the input dtype.
        # Only one vocabulary chunk is promoted to FP32 at a time.
        grad_logits = torch.empty(flat_logits.shape, dtype=logits.dtype, device=logits.device)
        for start in range(0, flat_logits.size(0), ctx.chunk_size):
            end = start + ctx.chunk_size
            grad = torch.softmax(flat_logits[start:end], dim=-1, dtype=dtype)
            upstream = flat_grad_output[start:end, None].to(dtype)
            grad.neg_().mul_(upstream)
            grad.scatter_add_(-1, flat_labels[start:end, None], upstream)
            grad_logits[start:end] = grad
            del grad, upstream
        return grad_logits.view(logits.shape), None


def _compute_target_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute FP32 target logprobs with bounded workspace and first-order gradients.

    FP64 inputs retain their precision. FP16/BF16 inputs are promoted per chunk;
    backward recomputes probabilities so promoted chunks do not accumulate in
    the autograd graph. Only the original logits and labels are saved.
    """
    return _TargetLogprobs.apply(logits, labels)


def _datum_field(
    datum: types.Datum,
    key: str,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    value = (datum.loss_fn_inputs or {}).get(key)
    if value is None:
        return None
    return value.to_torch().to(device=device, dtype=dtype).reshape(-1)


def _copy_row(destination: torch.Tensor, row: int, value: torch.Tensor) -> None:
    width = min(destination.size(1), value.numel())
    if width:
        destination[row, :width] = value[:width]


def _prepare_loss_fn_inputs(
    data: list[types.Datum],
    target_logprobs: torch.Tensor,
    loss_fn_name: str,
    *,
    prepared_target_tokens: torch.Tensor,
    client_keys: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Build padded TuFT loss inputs directly from Datum objects.

    ``client_keys`` lets ``forward_backward`` describe the whole request while
    passing one micro-batch of it, so the returned key set is independent of how
    ``micro_batch_size`` happened to slice it.
    """

    batch_size, max_len = target_logprobs.shape
    device = target_logprobs.device
    if client_keys is None:
        client_keys = validate_fsdp_loss_fn_inputs(data, loss_fn_name)
    if loss_fn_name == "trinity_ppo":
        # Match HF's generic tensor padding. In particular, never infer response
        # masks from sequence lengths or invent old-policy logprobs/advantages.
        return {
            **{
                key: batch_loss_fn_input(data, key, device=device)
                for key in client_keys
                if key not in {"target_logprobs", "target_tokens"}
            },
            "target_tokens": prepared_target_tokens,
            "target_logprobs": target_logprobs,
        }
    client_key_set = set(client_keys)
    loss_fn_inputs = {
        key: batch_loss_fn_input(data, key, device=device)
        for key in client_keys
        if key not in FSDP_BACKEND_OWNED_LOSS_INPUTS
    }

    # target_tokens is the label tensor the model actually scored, so forward it
    # unconditionally: rows without explicit targets keep _prepare_micro_batch's
    # fallback labels, and the key cannot appear or vanish per micro-batch.
    loss_fn_inputs["target_tokens"] = prepared_target_tokens

    is_rlhf_loss = loss_fn_name.lower() in _RLHF_LOSS_FNS
    if is_rlhf_loss or "logprobs" in client_key_set:
        # detach() is critical: sampling_logprobs must be a constant (old policy logprobs),
        # NOT connected to the computation graph. Without detach(), clone() preserves the
        # autograd connection and the gradients of target_logprobs cancel out in
        # prob_ratio = exp(target_logprobs - sampling_logprobs), giving zero net gradient
        # and no weight updates (reward never grows in RL training).
        sampling_logprobs = target_logprobs.detach().clone()
        for row, datum in enumerate(data):
            old_logprobs = _datum_field(
                datum,
                "logprobs",
                device=device,
                dtype=torch.float32,
            )
            if old_logprobs is not None:
                _copy_row(sampling_logprobs, row, old_logprobs)
        loss_fn_inputs["logprobs"] = sampling_logprobs

    if is_rlhf_loss or "advantages" in client_key_set:
        advantages = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
        for row, datum in enumerate(data):
            advantage = _datum_field(
                datum,
                "advantages",
                device=device,
                dtype=torch.float32,
            )
            if advantage is not None:
                _copy_row(advantages, row, advantage)
        loss_fn_inputs["advantages"] = advantages

    if not is_rlhf_loss or "weights" in client_key_set:
        weights = torch.zeros((batch_size, max_len), dtype=torch.float32, device=device)
        for row, datum in enumerate(data):
            value = _datum_field(datum, "weights", device=device, dtype=torch.float32)
            if value is None:
                if is_rlhf_loss:
                    # weights is emitted here only because a client asked for it,
                    # so rows that omitted it are zero-filled like any other
                    # client field rather than being fully supervised.
                    continue
                length = len(datum.model_input.to_ints())
                value = torch.ones(length, dtype=torch.float32, device=device)
                # Flat-roll fallback: without explicit target_tokens, a sample's final
                # token receives the *next* sample's first token as its label (wrapping
                # to the first sample for the last row). That label is a garbage
                # supervision signal, so zero its weight so it does not enter the loss
                # (the HF backend fails fast instead of silently supervising it).
                if (datum.loss_fn_inputs or {}).get("target_tokens") is None and length > 0:
                    value[length - 1] = 0.0
            _copy_row(weights, row, value)
        loss_fn_inputs["weights"] = weights

    # The model-derived values always win over any client-supplied field of the
    # same name so custom losses cannot accidentally consume stale target values.
    loss_fn_inputs["target_logprobs"] = target_logprobs
    return loss_fn_inputs


def merge_fsdp_metrics(
    metric_list: list[dict[str, Any]], weights: list[int] | None = None
) -> dict[str, float]:
    """Merge numeric metrics from micro-batches or worker shards.

    Means are weighted by the number of real data points. Keep the existing
    additive fallback for counters without an explicit reduction suffix.
    """
    merged: dict[str, float] = {}
    mean_weights: dict[str, int] = {}
    for index, metrics in enumerate(metric_list):
        weight = weights[index] if weights is not None and index < len(weights) else 1
        for key, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            number = float(value)
            if key.endswith(":mean"):
                merged[key] = merged.get(key, 0.0) + number * weight
                mean_weights[key] = mean_weights.get(key, 0) + weight
            elif key.endswith(":min"):
                merged[key] = min(merged.get(key, number), number)
            elif key.endswith(":max"):
                merged[key] = max(merged.get(key, number), number)
            else:
                merged[key] = merged.get(key, 0.0) + number

    for key, total in mean_weights.items():
        merged[key] = merged[key] / total if total else 0.0
    return merged


def forward_backward(
    module: Any,
    data: list[types.Datum],
    loss_fn_name: str,
    loss_fn_config: dict[str, float] | None,
    micro_batch_size: int,
    *,
    forward_only: bool = False,
    client_keys: list[str] | None = None,
    replicated: bool = False,
    num_micro_batches: int | None = None,
) -> dict[str, Any]:
    """Run contiguous micro-batches while preserving summed gradient accumulation.

    In replicated mode every rank receives the full request, so FSDP's gradient
    average needs no world-size compensation. This keeps small requests active
    on every rank without counting their gradients once per replica.

    Distributed callers supply the same num_micro_batches to every rank. A
    rank with fewer real micro-batches runs zero-loss padding rounds, keeping
    collective counts equal without expanding its configured micro-batch size.
    """

    if not data:
        return {"model_output": {"log_probs": []}, "metrics": {}}
    if micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be positive, got {micro_batch_size}")
    real_batches = (len(data) + micro_batch_size - 1) // micro_batch_size
    rounds = real_batches if num_micro_batches is None else num_micro_batches
    if rounds < real_batches:
        raise ValueError("num_micro_batches must cover every local datum")

    device = next(module.parameters()).device
    loss_callable = get_loss_fn(loss_fn_name)
    config = loss_fn_config or {}
    # Validate before the first backward so malformed later rows cannot leave
    # partial accumulated gradients behind. Multi-actor callers pass the keys
    # derived from the unsharded request so every rank emits the same owned fields.
    local_keys = validate_fsdp_loss_fn_inputs(data, loss_fn_name)
    if client_keys is None:
        client_keys = local_keys
    elif unexpected_keys := set(local_keys).difference(client_keys):
        raise ValueError(f"Unexpected loss_fn_inputs fields: {sorted(unexpected_keys)}")
    per_sample_logprobs: list[torch.Tensor] = []
    metric_list: list[dict[str, Any]] = []
    micro_batch_weights: list[int] = []

    grad_context = torch.no_grad() if forward_only else nullcontext()
    with grad_context:
        for round_index in range(rounds):
            start = round_index * micro_batch_size
            padding_round = start >= len(data)
            micro_data = data[start : start + micro_batch_size]
            if padding_round:
                # Keep a real model graph for FSDP's forward/backward hooks.
                # One repeated datum bounds padding memory; it contributes
                # neither loss, metrics nor a duplicate result to the request.
                micro_data = data[-1:]
            batch = _prepare_micro_batch(micro_data, device)
            autocast = torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            )
            with autocast:
                outputs = module(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    position_ids=batch.position_ids,
                    use_cache=False,
                    return_dict=True,
                )
                logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
                # Match HFTrainingModel: honor loss_fn_config["temperature"]. Without
                # this, FSDP target_logprobs are computed at a different temperature
                # than the RL sampling distribution, biasing importance ratios.
                if "temperature" in config and config["temperature"]:
                    logits = logits / config["temperature"]
                target_logprobs = _compute_target_logprobs(logits, batch.labels)

            if padding_round:
                loss = target_logprobs.sum() * 0
                metrics = {}
            else:
                loss_inputs = _prepare_loss_fn_inputs(
                    micro_data,
                    target_logprobs,
                    loss_fn_name,
                    prepared_target_tokens=batch.labels,
                    client_keys=client_keys,
                )
                loss, metrics = loss_callable(loss_inputs, config)
            if not forward_only:
                # FSDP2 `fully_shard` averages gradients across ranks during the
                # reduce-scatter, but our loss functions are sum-reductions. Without
                # compensation the effective gradient is 1/world_size of the
                # single-GPU / HF value, silently rescaling the effective learning
                # rate whenever the GPU count changes. Multiply back by world_size so
                # the reduced gradient equals the full-batch sum gradient.
                world_size = _fsdp_world_size()
                if world_size > 1 and not replicated:
                    (loss * world_size).backward()
                else:
                    loss.backward()
            if not padding_round:
                metric_list.append(metrics)
                micro_batch_weights.append(len(micro_data))
                per_sample_logprobs.extend(
                    target_logprobs[row, :length].detach()
                    for row, length in enumerate(batch.lengths)
                )

    return {
        "model_output": {"log_probs": per_sample_logprobs},
        "metrics": merge_fsdp_metrics(metric_list, micro_batch_weights),
    }
