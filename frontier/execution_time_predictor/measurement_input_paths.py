"""Canonical profiling input-path resolution for predictor families."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping

import pandas as pd

from frontier.profiling.cpu_overhead.schema import (
    CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS,
    CPU_OVERHEAD_PIPELINE_STAGE_COLUMN,
)
from frontier.types import MeasurementType

logger = logging.getLogger(__name__)
DEFAULT_CPU_OVERHEAD_INPUT_FILE = (
    "./data/profiling/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads.csv"
)
DEFAULT_CPU_OVERHEAD_KERNEL_ONLY_INPUT_FILE = (
    "./data/profiling/cpu_overhead/{NETWORK_DEVICE}/{MODEL}/cpu_overheads_kernel_only.csv"
)


@dataclass(frozen=True)
class MeasurementInputPaths:
    """Resolved paths shared by model-manager and predictor entry points."""

    compute: str
    attention: str
    all_reduce: str
    send_recv: str
    cpu_overhead: str
    moe: str


def _derive_device_event_path(config: Any, field_name: str, fallback: str) -> str:
    configured = getattr(config, f"{field_name}_device_event_input_file", None)
    if configured is not None:
        return str(configured)
    if not fallback:
        return ""
    root, extension = os.path.splitext(str(fallback))
    return f"{root}_device_event{extension}"


def substitute_input_path(
    path: str, *, device: str, model: str, network_device: str | None = None,
) -> str:
    """Bind compute placeholders and, when supplied, the network placeholder."""
    if not path:
        return ""
    resolved = str(path).replace("{DEVICE}", str(device)).replace("{MODEL}", str(model))
    if network_device is not None:
        resolved = resolved.replace("{NETWORK_DEVICE}", str(network_device))
    return resolved


def _auto_cpu_overhead_lacks_stages(
    cpu_overhead_file: str,
    config: Any,
    replica_config: Any | None,
    *,
    default_template: str,
    configured_field: str,
    explicit: bool,
    sys_arch: str | None,
) -> bool:
    """Whether the default CPU table cannot cover this replica's pipeline."""
    if (
        replica_config is None
        or explicit
        or sys_arch == "pd-af-disaggregation"
        or getattr(config, "enable_dummy_mode", False)
        or getattr(config, "skip_cpu_overhead_modeling", False)
    ):
        return False
    if getattr(config, configured_field, None) != default_template:
        return False
    expected_default = substitute_input_path(
        default_template,
        device=getattr(replica_config, "device", ""),
        model=replica_config.model_config.get_name(),
        network_device=getattr(replica_config, "network_device", None),
    )
    if os.path.normpath(cpu_overhead_file) != os.path.normpath(expected_default):
        return False
    num_pipeline_stages = int(getattr(replica_config, "num_pipeline_stages", 1) or 1)
    if num_pipeline_stages <= 1 or not os.path.exists(cpu_overhead_file):
        return False
    stages = _cpu_stage_coverage(cpu_overhead_file, replica_config)
    if stages is None:
        stages = set()
    if stages == set(range(num_pipeline_stages)):
        return False
    logger.warning(
        "%s has pipeline stages %s for the auto-discovered CPU-overhead path, "
        "but num_pipeline_stages=%s; disabling CPU-overhead modeling for this "
        "replica. Provide a complete-stage table to enable it.",
        cpu_overhead_file,
        sorted(stages),
        num_pipeline_stages,
    )
    return True


def _cpu_stage_coverage(
    cpu_overhead_file: str,
    replica_config: Any,
) -> set[int] | None:
    """Return the table's stages for this replica, or None if unreadable."""
    if not os.path.exists(cpu_overhead_file):
        return None
    try:
        columns = pd.read_csv(cpu_overhead_file, nrows=0).columns
        if CPU_OVERHEAD_PIPELINE_STAGE_COLUMN not in columns:
            return None
        rows = pd.read_csv(
            cpu_overhead_file,
            usecols=[
                "model_name",
                "tensor_parallel_degree",
                CPU_OVERHEAD_PIPELINE_STAGE_COLUMN,
            ],
        )
        rows = rows[
            (rows["model_name"] == replica_config.model_config.get_name())
            & (
                rows["tensor_parallel_degree"]
                == replica_config.attn_tensor_parallel_size
            )
        ]
        return set(rows[CPU_OVERHEAD_PIPELINE_STAGE_COLUMN])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def resolve_measurement_input_paths(
    config: Any,
    measurement_type: MeasurementType,
    *,
    device: str,
    model: str,
    network_device: str,
    overrides: Mapping[str, str] | None = None,
    replica_config: Any | None = None,
    sys_arch: str | None = None,
) -> MeasurementInputPaths:
    """Resolve one canonical set of profiling paths.

    Empty configured/fallback paths remain empty so required-input validation
    can report the missing artifact.  DEVICE_EVENT paths derive from the
    corresponding CUDA-family path only when that path is present.
    """

    linear_file = getattr(config, "linear_op_input_file", "") or getattr(
        config, "mlp_input_file", ""
    )
    attention_file = getattr(config, "atten_input_file", "")
    moe_file = getattr(config, "moe_input_file", "")
    cpu_overhead_file = getattr(config, "cpu_overhead_input_file", "")

    if measurement_type == MeasurementType.CUDA_EVENT:
        compute = linear_file
        attention = attention_file
        moe = moe_file
    elif measurement_type == MeasurementType.DEVICE_EVENT:
        compute = _derive_device_event_path(config, "linear_op", linear_file)
        attention = _derive_device_event_path(config, "atten", attention_file)
        moe = _derive_device_event_path(config, "moe", moe_file)
    elif measurement_type == MeasurementType.KERNEL_ONLY:
        compute = getattr(config, "linear_op_kernel_only_input_file", "")
        attention = getattr(config, "atten_kernel_only_input_file", "")
        moe = getattr(config, "moe_kernel_only_input_file", "")
        kernel_cpu = getattr(config, "cpu_overhead_kernel_only_input_file", None)
        if kernel_cpu is not None:
            cpu_overhead_file = kernel_cpu
    else:
        raise ValueError(f"Unsupported measurement_type={measurement_type!r}")

    suffix = {
        MeasurementType.CUDA_EVENT: "",
        MeasurementType.DEVICE_EVENT: "_device_event",
        MeasurementType.KERNEL_ONLY: "_kernel_only",
    }[measurement_type]
    explicit = overrides if overrides is not None else {}

    def selected(name: str, configured: str) -> str:
        key = f"{name}{suffix}_input_file"
        alias = f"{name}_input_file{suffix}"
        if name == "cpu_overhead" and measurement_type == MeasurementType.DEVICE_EVENT and "cpu_overhead_input_file" in explicit:
            configured = explicit["cpu_overhead_input_file"]
        elif key in explicit:
            configured = explicit[key]
        elif alias in explicit:
            configured = explicit[alias]
        return substitute_input_path(
            configured, device=device, model=model, network_device=network_device,
        )

    def common(name: str) -> str:
        key = f"{name}_input_file"
        return substitute_input_path(
            explicit.get(key, getattr(config, key, "")),
            device=device, model=model, network_device=network_device,
        )

    cpu_overhead_path = selected("cpu_overhead", cpu_overhead_file)
    if measurement_type in (
        MeasurementType.CUDA_EVENT,
        MeasurementType.DEVICE_EVENT,
    ):
        default_cpu_template = DEFAULT_CPU_OVERHEAD_INPUT_FILE
        cpu_field = "cpu_overhead_input_file"
    else:
        default_cpu_template = DEFAULT_CPU_OVERHEAD_KERNEL_ONLY_INPUT_FILE
        cpu_field = "cpu_overhead_kernel_only_input_file"
    explicit_cpu_keys = [
        f"cpu_overhead{suffix}_input_file",
        f"cpu_overhead_input_file{suffix}",
    ]
    if measurement_type != MeasurementType.KERNEL_ONLY:
        explicit_cpu_keys.append("cpu_overhead_input_file")
    explicit_cpu = any(key in explicit for key in explicit_cpu_keys)
    if _auto_cpu_overhead_lacks_stages(
        cpu_overhead_path,
        config,
        replica_config,
        default_template=default_cpu_template,
        configured_field=cpu_field,
        explicit=explicit_cpu,
        sys_arch=sys_arch,
    ):
        cpu_overhead_path = ""
    elif explicit_cpu and cpu_overhead_path and replica_config is not None:
        num_pipeline_stages = int(
            getattr(replica_config, "num_pipeline_stages", 1) or 1
        )
        if num_pipeline_stages > 1:
            stages = _cpu_stage_coverage(cpu_overhead_path, replica_config)
            required = set(range(num_pipeline_stages))
            if stages != required:
                raise ValueError(
                    f"{cpu_overhead_path} has pipeline stages {sorted(stages or ())} "
                    f"for model_name={replica_config.model_config.get_name()!r}, "
                    f"tensor_parallel_degree={replica_config.attn_tensor_parallel_size} "
                    f"but num_pipeline_stages={num_pipeline_stages} needs "
                    f"stages 0..{num_pipeline_stages - 1}."
                )

    return MeasurementInputPaths(
        compute=selected("compute", compute),
        attention=selected("attention", attention),
        moe=selected("moe", moe),
        all_reduce=common("all_reduce"),
        send_recv=common("send_recv"),
        cpu_overhead=cpu_overhead_path,
    )


def resolve_training_file_paths(
    config: Any, *, device: str, model: str, network_device: str,
    overrides: Mapping[str, str] | None = None,
    replica_config: Any | None = None,
    sys_arch: str | None = None,
) -> dict[str, str]:
    """Project canonical family paths into the established public dictionary."""
    resolved = {}
    for measurement_type, suffix in (
        (MeasurementType.CUDA_EVENT, ""),
        (MeasurementType.DEVICE_EVENT, "_device_event"),
        (MeasurementType.KERNEL_ONLY, "_kernel_only"),
    ):
        paths = resolve_measurement_input_paths(
            config, measurement_type, device=device, model=model,
            network_device=network_device, overrides=overrides,
            replica_config=replica_config, sys_arch=sys_arch,
        )
        for name in ("compute", "attention", "moe"):
            resolved[f"{name}{suffix}_input_file"] = getattr(paths, name)
        if measurement_type == MeasurementType.CUDA_EVENT:
            resolved.update(all_reduce_input_file=paths.all_reduce,
                            send_recv_input_file=paths.send_recv,
                            cpu_overhead_input_file=paths.cpu_overhead)
        elif measurement_type == MeasurementType.KERNEL_ONLY:
            resolved["cpu_overhead_kernel_only_input_file"] = paths.cpu_overhead
    for name in ("pp_stage_boundary", "pp_receiver_head", "pp_producer_send_path", "pp_prefill_consumer_active",
                 "kernel_gap"):
        key = f"{name}_input_file"
        value = (overrides or {}).get(key, getattr(config, key, ""))
        resolved[key] = substitute_input_path(value, device=device, model=model, network_device=network_device)
    return resolved


def uses_two_stream_eager_pricing(
    config: Any, cpu_overhead_input_file: str, *, sys_arch: str, replica_config: Any,
) -> bool:
    """Whether eager forward steps are priced as the slower of two streams.

    An eager step's host launches the forward's kernels while the device runs
    them. When the eager CPU-overhead table carries forward_launch, the device
    stream is priced from kernel-only operator tables, the host stream from
    forward_launch, and the step pays the launch time the device cannot hide.
    Each pipeline stage launches its own forward, so the replica's model and
    attention TP degree need rows keyed by pipeline_stage_id for every stage of
    the replica, stage 0 alone for a single-stage replica.
    """
    if config.enable_dummy_mode or config.skip_cpu_overhead_modeling:
        return False
    if not os.path.exists(cpu_overhead_input_file):
        return False
    columns = pd.read_csv(cpu_overhead_input_file, nrows=0).columns
    if not any(column in columns for column in CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS):
        return False
    if sys_arch == "pd-af-disaggregation":
        raise ValueError(
            f"{cpu_overhead_input_file} carries forward_launch, but PD-AF does not "
            "price eager steps in two streams; use a CPU-overhead table without it."
        )
    if CPU_OVERHEAD_PIPELINE_STAGE_COLUMN not in columns:
        raise ValueError(
            f"{cpu_overhead_input_file} carries forward_launch without {CPU_OVERHEAD_PIPELINE_STAGE_COLUMN}; "
            "republish it from the CPU-probe logs with frontier.profiling.cpu_overhead.vllm_cpu_probe."
        )
    model_name = replica_config.model_config.get_name()
    tensor_parallel_degree = replica_config.attn_tensor_parallel_size
    num_pipeline_stages = replica_config.num_pipeline_stages
    rows = pd.read_csv(
        cpu_overhead_input_file,
        usecols=["model_name", "tensor_parallel_degree", CPU_OVERHEAD_PIPELINE_STAGE_COLUMN],
    )
    rows = rows[(rows["model_name"] == model_name) & (rows["tensor_parallel_degree"] == tensor_parallel_degree)]
    stages = set(rows[CPU_OVERHEAD_PIPELINE_STAGE_COLUMN])
    if stages != set(range(num_pipeline_stages)):
        configured_cpu_file = getattr(config, "cpu_overhead_input_file", None)
        expected_default = substitute_input_path(
            DEFAULT_CPU_OVERHEAD_INPUT_FILE,
            device=getattr(replica_config, "device", ""),
            model=model_name,
            network_device=getattr(replica_config, "network_device", None),
        )
        auto_discovered = (
            configured_cpu_file == DEFAULT_CPU_OVERHEAD_INPUT_FILE
            and os.path.normpath(cpu_overhead_input_file)
            == os.path.normpath(expected_default)
        )
        if num_pipeline_stages > 1 and auto_discovered:
            logger.warning(
                "%s has pipeline stages %s for model=%r, TP=%s, but "
                "num_pipeline_stages=%s; skipping two-stream eager pricing "
                "for the auto-discovered table. Provide a complete-stage table "
                "or disable CPU-overhead modeling.",
                cpu_overhead_input_file,
                sorted(stages),
                model_name,
                tensor_parallel_degree,
                num_pipeline_stages,
            )
            return False
        raise ValueError(
            f"{cpu_overhead_input_file} has rows for model_name={model_name!r}, "
            f"tensor_parallel_degree={tensor_parallel_degree} at pipeline stages {sorted(stages)}; "
            f"num_pipeline_stages={num_pipeline_stages} needs stages 0..{num_pipeline_stages - 1}."
        )
    return True


def resolve_event_measurement_type(replica_config: Any) -> MeasurementType:
    """Resolve a supplied device; malformed metadata never selects a fallback."""
    from frontier.config.device_sku_config import BaseDeviceSKUConfig

    device_config = getattr(replica_config, "device_config", None)
    if device_config is None:
        device_config = BaseDeviceSKUConfig.create_from_type_string(replica_config.device)
    platform = device_config.gpu_platform
    families = {"cuda": MeasurementType.CUDA_EVENT, "rocm": MeasurementType.DEVICE_EVENT}
    if platform not in families:
        raise ValueError(f"Unsupported configured GPU platform: {platform!r}")
    return families[platform]
