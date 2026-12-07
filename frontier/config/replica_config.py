"""Per-replica hardware, parallelism and model configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

from frontier.config.device_sku_config import (
    BINARY_MIB_BYTES,
    BaseDeviceSKUConfig,
    validate_memory_mb_value,
)
from frontier.config.model_config import BaseModelConfig
from frontier.config.node_sku_config import BaseNodeSKUConfig
from frontier.config.speculative_decoding_config import (
    SpeculativeDecodingConfig,
)


@dataclass
class ReplicaConfig:
    memory_margin_fraction: float = field(
        default=0.1,
        metadata={"help": "Memory margin fraction."},
    )
    num_pipeline_stages: int = field(
        default=1,
        metadata={"help": "Number of pipeline stages (pp size)."},
    )
    attn_tensor_parallel_size: int = field(
        default=1,
        metadata={"help": "Attention tensor parallel size (attn_tp size)."},
    )
    attn_dp: int = field(
        default=1,
        metadata={
            "help": "Attention data-parallel lanes owned by one Replica.",
        },
    )
    moe_tensor_parallel_size: int = field(
        default=1,
        metadata={"help": "MoE tensor parallel size (moe_tp size)."},
    )
    moe_expert_parallel_size: int = field(
        default=1,
        metadata={"help": "MoE expert parallel size (moe_ep size)."},
    )
    total_expert_num: int = field(
        default=1,
        metadata={"help": "Total expert number."},
    )
    router_load_balancing_type: str = field(
        default="None",
        metadata={"help": "MOE router load balancing type."},
    )
    router_topk: int = field(
        default=0,
        metadata={"help": "Router topk. Set to 0 to inherit from model config."},
    )
    moe_routing_seed: int = field(
        default=42,
        metadata={
            "help": "Random seed for deterministic MoE routing distribution generation. "
            "Must be a non-negative integer."
        },
    )
    moe_routing_trace_path: str = field(
        default="",
        metadata={
            "help": "Deferred StepFun merged trace JSONL for unsupported trace replay. "
            "A non-empty path fails fast at the architecture boundary."
        },
    )
    decode_attn_initial_lane_trace_path: str = field(
        default="",
        metadata={
            "help": "Optional StepFun attention trace JSONL for trace-driven "
            "decode-attn initial lane occupancy and warmup replay."
        },
    )
    decode_attn_steady_state_snapshot_path: str = field(
        default="",
        metadata={
            "help": "Optional StepFun attention trace JSONL for explicit "
            "decode-attn steady-state snapshot hydration."
        },
    )
    decode_attn_steady_state_measurement_report_path: str = field(
        default="",
        metadata={
            "help": "Optional StepFun measurement JSON for post-boundary "
            "decode-attn request arrival replay."
        },
    )
    moe_routing_distribution_type: str = field(
        default="balanced",
        metadata={
            "help": "MoE expert-load distribution for disaggregated routing simulation. "
            "Valid values: 'balanced', 'random', 'skewed', or 'zipf'. This controls "
            "token-to-expert load skew without changing router_topk/model semantics."
        },
    )
    device: str = field(
        default="a100",
        metadata={"help": "Device."},
    )
    network_device: str = field(
        default="a100_pairwise_nvlink",
        metadata={"help": "Network device."},
    )
    speculative_decoding_config: SpeculativeDecodingConfig = field(
        default_factory=SpeculativeDecodingConfig,
        metadata={"help": "Speculative decoding simulation configuration."},
    )

    # configs should be set by the user
    cluster_prefix: str = None
    local_expert_num: int = None
    model_name: str = "meta-llama/Llama-2-7b-hf"
    streamed_ffn_layers: int = field(
        default=0,
        metadata={"help": "Dense decode-FFN layers streamed through one temporary layer buffer."},
    )
    usable_memory_mb: Optional[float] = field(
        default=None,
        metadata={"help": "Optional usable per-device memory budget in binary MiB (1024^2 bytes)."},
    )
    planning_overhead_mb: Optional[float] = field(
        default=None,
        metadata={"help": "Optional fixed per-device planning overhead in binary MiB (1024^2 bytes)."},
    )
    ffn_activation_bytes_per_token: Optional[int] = field(
        default=None,
        metadata={"help": "Optional measured peak FFN activation bytes/token per device."},
    )
    ffn_workspace_bytes: Optional[int] = field(
        default=None,
        metadata={"help": "Optional measured fixed FFN scratch workspace bytes per device."},
    )
    weight_stream_bandwidth_mode: str = field(
        default="per_rank",
        metadata={"help": "Weight-stream bandwidth mode ('per_rank' or 'aggregate_limited')."},
    )
    weight_stream_overlap_mode: str = field(
        default="none",
        metadata={"help": "Weight-stream DMA overlap mode ('none', 'prefetch', or 'double_buffer')."},
    )
    weight_stream_aggregate_bandwidth_gbps: Optional[float] = field(
        default=None,
        metadata={"help": "Optional host DDR / PCIe RC aggregate weight-stream bandwidth cap (Gbps)."},
    )
    weight_stream_per_card_bandwidth_gbps: Optional[float] = field(
        default=None,
        metadata={"help": "Optional per-card PCIe weight-stream bandwidth cap (Gbps)."},
    )

    def __post_init__(self):
        if type(self.attn_dp) is not int or self.attn_dp <= 0:
            raise ValueError(
                "attn_dp must be a positive integer, "
                f"got {self.attn_dp!r}"
            )
        if self.cluster_prefix == "decode_attn" and self.attn_dp != 1:
            raise ValueError(
                "DECODE_ATTN requires attn_dp=1 because it is the PD-AF attention role"
            )
        # Load model and device configs first (needed for validation)
        self.model_config: BaseModelConfig = BaseModelConfig.create_from_name(
            self.model_name
        )
        self.device_config: BaseDeviceSKUConfig = (
            BaseDeviceSKUConfig.create_from_type_string(self.device)
        )
        self.node_config: BaseNodeSKUConfig = BaseNodeSKUConfig.create_from_type_string(
            self.network_device
        )

        if (
            isinstance(self.memory_margin_fraction, bool)
            or not math.isfinite(float(self.memory_margin_fraction))
            or not (0.0 <= float(self.memory_margin_fraction) < 1.0)
        ):
            raise ValueError(
                "memory_margin_fraction must be a finite value in [0, 1), "
                f"got {self.memory_margin_fraction!r}"
            )
        self.memory_margin_fraction = float(self.memory_margin_fraction)

        if self.usable_memory_mb is not None:
            self.usable_memory_mb = validate_memory_mb_value(
                self.usable_memory_mb, "usable_memory_mb", allow_zero=False
            )
            if self.get_usable_memory_bytes() > self.get_nominal_memory_bytes():
                raise ValueError("usable_memory_mb cannot exceed nominal device memory")
        if self.planning_overhead_mb is not None:
            self.planning_overhead_mb = validate_memory_mb_value(
                self.planning_overhead_mb, "planning_overhead_mb", allow_zero=True
            )
        if self.get_planning_overhead_bytes() >= self.get_usable_memory_bytes():
            raise ValueError("planning_overhead_mb must be strictly smaller than usable memory")

        if type(self.streamed_ffn_layers) is not int or not (
            0 <= self.streamed_ffn_layers <= self.model_config.num_layers
        ):
            raise ValueError("streamed_ffn_layers must be an integer between zero and the model layer count")
        if self.streamed_ffn_layers and (
            self.cluster_prefix != "decode_ffn"
            or self.model_config.is_moe
            or self.num_pipeline_stages != 1
        ):
            raise ValueError("streamed_ffn_layers requires a dense decode_ffn role with one pipeline stage")

        from frontier.scheduler.utils.sram_budget import validate_ffn_budget_bytes_override
        from frontier.scheduler.utils.weight_stream_model import validate_weight_stream_config

        if self.ffn_activation_bytes_per_token is not None:
            self.ffn_activation_bytes_per_token = validate_ffn_budget_bytes_override(
                self.ffn_activation_bytes_per_token, "ffn_activation_bytes_per_token", allow_zero=False
            )
        if self.ffn_workspace_bytes is not None:
            self.ffn_workspace_bytes = validate_ffn_budget_bytes_override(
                self.ffn_workspace_bytes, "ffn_workspace_bytes", allow_zero=True
            )
        validate_weight_stream_config(self)

        # Auto-set total_expert_num from model config if not explicitly set and model is MoE
        if (
            self.total_expert_num == 1
            and self.model_config.is_moe
            and self.model_config.num_experts > 0
        ):
            self.total_expert_num = self.model_config.num_experts

        # Align router_topk with model config when not explicitly set.
        if self.model_config.is_moe:
            if self.router_topk is None or int(self.router_topk) <= 0:
                if self.model_config.num_experts_per_tok > 0:
                    self.router_topk = int(self.model_config.num_experts_per_tok)
                else:
                    raise ValueError(
                        "router_topk is not set and model_config.num_experts_per_tok is missing"
                    )
        else:
            if self.router_topk is None or int(self.router_topk) <= 0:
                self.router_topk = 1

        valid_moe_routing_distribution_types = {
            "balanced",
            "random",
            "skewed",
            "zipf",
        }
        self.moe_routing_distribution_type = str(
            self.moe_routing_distribution_type
        ).strip().lower()
        if self.moe_routing_distribution_type not in valid_moe_routing_distribution_types:
            raise ValueError(
                "moe_routing_distribution_type must be one of "
                f"{sorted(valid_moe_routing_distribution_types)}, "
                f"got {self.moe_routing_distribution_type!r}"
            )

        # Validate pipeline parallelism configuration early
        if self.model_config.num_layers % self.num_pipeline_stages != 0:
            raise ValueError(
                f"Pipeline parallelism configuration error: "
                f"num_layers ({self.model_config.num_layers}) must be evenly divisible by "
                f"num_pipeline_stages ({self.num_pipeline_stages}). "
                f"Current configuration would result in uneven layer distribution across pipeline stages. "
                f"Please adjust num_pipeline_stages to be a divisor of {self.model_config.num_layers}."
            )

        # Note: this world_size only limits in replica dimension.
        if self.cluster_prefix == "prefill":
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )
        elif self.cluster_prefix == "decode_attn":
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )
        elif self.cluster_prefix == "decode_ffn":
            self.world_size = (
                self.num_pipeline_stages
                * self.moe_tensor_parallel_size
                * self.moe_expert_parallel_size
            )
        elif self.cluster_prefix == "decode":
            # Unified decode cluster (PD-disaggregation): similar to prefill, includes both Attention and FFN
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )
        else:  # Monolithic
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )

        # Validate expert parallelism configuration for MoE models
        # Use model_config.is_moe for MoE detection - NOT total_expert_num
        if self.cluster_prefix != "decode_attn" and self.model_config.is_moe:
            if self.total_expert_num > 1:
                assert (
                    self.total_expert_num % self.moe_expert_parallel_size == 0
                ), "total_expert_num must be divisible by moe_expert_parallel_size"
                self.local_expert_num = (
                    self.total_expert_num // self.moe_expert_parallel_size
                )

        if (
            self.speculative_decoding_config.enabled
            and self.cluster_prefix in {"decode_attn", "decode_ffn"}
        ):
            raise ValueError(
                "Speculative decoding Phase 1 supports only co-location and "
                "pd-disaggregation decode path. decode_attn/decode_ffn are not "
                f"supported, cluster_prefix={self.cluster_prefix!r}."
            )

        from frontier.attention.gdn.guards import validate_gdn_runtime_support

        validate_gdn_runtime_support(
            self.model_config,
            speculative_enabled=bool(self.speculative_decoding_config.enabled),
            num_pipeline_stages=self.num_pipeline_stages,
            moe_expert_parallel_size=self.moe_expert_parallel_size,
            attn_dp=self.attn_dp,
            cross_node=(
                int(self.world_size) > int(self.node_config.num_devices_per_node)
            ),
        )

    def get_nominal_memory_bytes(self) -> int:
        """Return physical device memory in exact bytes from binary GiB."""
        return self.device_config.get_nominal_memory_bytes()

    def get_usable_memory_bytes(self) -> int:
        """Return effective usable per-device memory in exact bytes (binary MiB)."""
        if self.usable_memory_mb is not None:
            return int(round(float(self.usable_memory_mb) * BINARY_MIB_BYTES))
        return self.device_config.get_usable_memory_bytes()

    def get_planning_overhead_bytes(self) -> int:
        """Return effective per-device planning overhead in exact bytes (binary MiB)."""
        if self.planning_overhead_mb is not None:
            return int(round(float(self.planning_overhead_mb) * BINARY_MIB_BYTES))
        return self.device_config.get_planning_overhead_bytes()

    def has_relaxed_memory_budget_override(self) -> bool:
        """Return whether explicit config overrides relax the device SKU net SRAM budget."""
        effective_net = (
            self.get_usable_memory_bytes() - self.get_planning_overhead_bytes()
        )
        default_net = (
            self.device_config.get_usable_memory_bytes()
            - self.device_config.get_planning_overhead_bytes()
        )
        return effective_net > default_net
