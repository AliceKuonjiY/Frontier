import math
from typing import Optional

from frontier.attention.memory import get_attention_runtime_kv_layout
from frontier.config import ReplicaConfig
from frontier.config.device_sku_config import BINARY_GIB_BYTES, BINARY_MIB_BYTES
from frontier.errors import FrontierMemoryOOMError
from frontier.entities.replica import Replica
from frontier.logger import init_logger
from frontier.scheduler.utils.sram_budget import (
    DeviceMemoryBudget,
    FFNActivationBudget,
    SRAMProfileContract,
    estimate_ffn_activation_budget,
)
from frontier.spec_decode import method_uses_lookahead_slots
from frontier.types import ClusterType
from frontier.utils.param_counter import ParamCounter

logger = init_logger(__name__)


class MemoryPlanner:
    def __init__(
        self,
        replica_config: ReplicaConfig,
        replica: Replica,
        cluster_type: ClusterType = None,
        max_num_seqs: int | None = None,
        sram_profile_contract: Optional[SRAMProfileContract] = None,
    ) -> None:
        self._replica_config = replica_config
        self._replica = replica
        self._cluster_type = cluster_type
        if max_num_seqs is not None and int(max_num_seqs) <= 0:
            raise ValueError(f"max_num_seqs must be positive, got={max_num_seqs!r}")
        self._max_num_seqs = None if max_num_seqs is None else int(max_num_seqs)
        self._sram_profile_contract = sram_profile_contract
        self._diagnostic_override_warned = False

        self._param_counter = ParamCounter(
            replica_config=replica_config,
            cluster_type=self._cluster_type,
        )

    def _get_effective_gpu_memory_utilization(
        self, gpu_memory_utilization: Optional[float]
    ) -> float:
        if gpu_memory_utilization is not None:
            if (
                isinstance(gpu_memory_utilization, bool)
                or not math.isfinite(float(gpu_memory_utilization))
                or float(gpu_memory_utilization) <= 0
                or float(gpu_memory_utilization) > 1.0
            ):
                raise ValueError(
                    "gpu_memory_utilization must be in (0, 1], "
                    f"got={gpu_memory_utilization!r}"
                )
            return float(gpu_memory_utilization)

        if self._replica is not None:
            raw_margin = self._replica.memory_margin_fraction
        else:
            raw_margin = getattr(self._replica_config, "memory_margin_fraction", 0.0)
        if isinstance(raw_margin, bool) or not math.isfinite(float(raw_margin)):
            raise ValueError(
                "memory_margin_fraction must be a finite value in [0, 1), "
                f"got={raw_margin!r}"
            )
        margin = float(raw_margin)
        if margin < 0.0 or margin >= 1.0:
            raise ValueError(
                "memory_margin_fraction must be a finite value in [0, 1), "
                f"got={raw_margin!r}"
            )
        return 1.0 - margin

    def get_nominal_memory_bytes(self) -> int:
        if self._replica is not None and getattr(self._replica, "total_memory_gb", None) is not None:
            return int(round(float(self._replica.total_memory_gb) * BINARY_GIB_BYTES))
        if hasattr(self._replica_config, "get_nominal_memory_bytes"):
            return int(self._replica_config.get_nominal_memory_bytes())
        return int(round(float(self._replica_config.device_config.total_memory_gb) * BINARY_GIB_BYTES))

    def get_usable_memory_bytes(self) -> int:
        if getattr(self._replica_config, "usable_memory_mb", None) is not None:
            return int(round(float(self._replica_config.usable_memory_mb) * BINARY_MIB_BYTES))
        dev = getattr(self._replica_config, "device_config", None)
        if dev is not None and getattr(dev, "usable_memory_mb", None) is not None:
            return int(round(float(dev.usable_memory_mb) * BINARY_MIB_BYTES))
        return self.get_nominal_memory_bytes()

    def get_planning_overhead_bytes(self) -> int:
        if getattr(self._replica_config, "planning_overhead_mb", None) is not None:
            return int(round(float(self._replica_config.planning_overhead_mb) * BINARY_MIB_BYTES))
        dev = getattr(self._replica_config, "device_config", None)
        if dev is not None and getattr(dev, "planning_overhead_mb", None) is not None:
            return int(round(float(dev.planning_overhead_mb) * BINARY_MIB_BYTES))
        return 0

    def _get_requested_memory_bytes(
        self, gpu_memory_utilization: Optional[float]
    ) -> int:
        utilization = self._get_effective_gpu_memory_utilization(
            gpu_memory_utilization
        )
        return int(self.get_usable_memory_bytes() * utilization)

    def get_memory_budget(
        self,
        *,
        gpu_memory_utilization: Optional[float] = None,
        non_kv_cache_overhead_bytes: int = 0,
    ) -> DeviceMemoryBudget:
        utilization = self._get_effective_gpu_memory_utilization(gpu_memory_utilization)
        usable_bytes = self.get_usable_memory_bytes()
        staging_buffer_bytes = int(
            self._param_counter.get_ffn_streaming_buffer_bytes_per_device()
        )
        staging_buffer_count = int(
            self._param_counter.get_ffn_streaming_buffer_count()
        )
        parameter_memory_per_device = int(self._get_parameter_memory_per_device())
        if parameter_memory_per_device < staging_buffer_bytes:
            staging_buffer_bytes = 0
            staging_buffer_count = 0
        return DeviceMemoryBudget(
            nominal_memory_bytes=self.get_nominal_memory_bytes(),
            usable_memory_bytes=usable_bytes,
            effective_utilization=utilization,
            requested_memory_bytes=int(usable_bytes * utilization),
            resident_weight_bytes=parameter_memory_per_device - staging_buffer_bytes,
            staging_buffer_bytes=staging_buffer_bytes,
            planning_overhead_bytes=self.get_planning_overhead_bytes(),
            non_kv_cache_overhead_bytes=self._validate_non_kv_cache_overhead_bytes(
                non_kv_cache_overhead_bytes
            ),
            streamed_ffn_layers=int(
                getattr(self._replica_config, "streamed_ffn_layers", 0) or 0
            ),
            staging_buffer_count=staging_buffer_count,
        )

    @staticmethod
    def _validate_non_kv_cache_overhead_bytes(
        non_kv_cache_overhead_bytes: int,
    ) -> int:
        if non_kv_cache_overhead_bytes < 0:
            raise ValueError(
                "non_kv_cache_overhead_bytes must be >= 0, "
                f"got={non_kv_cache_overhead_bytes!r}"
            )
        return int(non_kv_cache_overhead_bytes)

    def _raise_memory_oom(
        self,
        *,
        reason: str,
        message: str,
        details: dict[str, object],
    ) -> None:
        cluster_name = (
            self._cluster_type.name if self._cluster_type is not None else "MONOLITHIC"
        )
        error_details = {
            "cluster_type": cluster_name,
            "model_name": self._replica_config.model_config.get_name(),
            **details,
        }
        raise FrontierMemoryOOMError(
            message,
            reason=reason,
            details=error_details,
        )

    def _get_kv_cache_memory_per_layer_per_request(self) -> int:
        # DECODE_FFN does not allocate KV cache blocks.
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        return (
            2  # 2 bytes per fp16/bf16 element
            * self._get_kv_cache_elements_per_token_per_worker()
            * self._replica.max_request_tokens
        )

    def _get_kv_cache_elements_per_token_per_worker(self) -> int:
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        layout = get_attention_runtime_kv_layout(
            self._replica_config.model_config.get_attention_family(),
            runtime_num_kv_heads_per_worker=(
                self._replica.kv_heads_per_tensor_parallel_worker
            ),
            runtime_head_size=self._replica.attention_head_dim,
        )
        return layout.elements_per_token_per_worker

    def _get_kv_cache_memory_per_layer_per_block(self, block_size: int) -> int:
        # DECODE_FFN does not allocate KV cache blocks.
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        return (
            2  # 2 bytes per fp16/bf16 element
            * block_size
            * self._get_kv_cache_elements_per_token_per_worker()
        )

    def _get_parameter_memory_per_device(self) -> int:
        return (
            self._param_counter.get_parameter_memory_per_device_bytes()
            + self._param_counter.get_ffn_streaming_buffer_bytes_per_device()
        )

    def get_parameter_memory_per_device_bytes(self) -> int:
        """Return capacity reserved for resident weights and their streaming buffer."""
        return self._get_parameter_memory_per_device()

    def _get_kv_cache_memory_per_device_per_request(self) -> int:
        # DECODE_FFN does not allocate KV cache blocks.
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        full_attention_layers = self._get_num_full_attention_layers_per_device()
        dense_kv_bytes = (
            self._get_kv_cache_memory_per_layer_per_request()
            * full_attention_layers
        )
        return dense_kv_bytes + self._get_gdn_state_memory_per_device_per_request()

    def _get_stage_attention_counts(self) -> tuple[tuple[int, int], ...]:
        return self._param_counter.get_attention_stage_layer_counts()

    def _get_resident_attention_stage_id(self) -> int:
        return self._param_counter.get_resident_attention_stage_id()

    def _get_num_full_attention_layers_per_device(self) -> int:
        _, full_count = self._get_stage_attention_counts()[
            self._get_resident_attention_stage_id()
        ]
        return int(full_count)

    def _get_num_gdn_layers_per_device(self) -> int:
        gdn_count, _ = self._get_stage_attention_counts()[
            self._get_resident_attention_stage_id()
        ]
        return int(gdn_count)

    def _get_gdn_state_memory_per_device_per_request(self) -> int:
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0
        gdn_config = self._replica_config.model_config.get_gdn_config()
        if gdn_config is None:
            return 0
        state_layout = gdn_config.get_state_layout(
            tensor_parallel_size=self._replica_config.attn_tensor_parallel_size,
        )
        return int(state_layout.total_bytes) * self._get_num_gdn_layers_per_device()

    def get_gdn_state_memory_per_device_per_request_bytes(self) -> int:
        return self._get_gdn_state_memory_per_device_per_request()

    def _get_gdn_state_reservation_bytes(self) -> int:
        state_per_request = self._get_gdn_state_memory_per_device_per_request()
        if state_per_request == 0:
            return 0
        if self._max_num_seqs is None:
            raise ValueError(
                "MemoryPlanner requires max_num_seqs to reserve fixed GDN state"
            )
        return state_per_request * self._max_num_seqs

    def get_num_blocks(
        self,
        *,
        block_size: int,
        gpu_memory_utilization: Optional[float] = None,
        non_kv_cache_overhead_bytes: int = 0,
    ) -> int:
        """Estimate vLLM-style KV cache block count for one device.

        vLLM computes:
          requested_memory = total_memory * gpu_memory_utilization
          available_kv_cache_memory = requested_memory - non_kv_cache_memory
          num_blocks = floor(available_kv_cache_memory / page_size / num_layers)

        Frontier approximates non_kv_cache_memory with parameter memory
        plus an optional calibrated overhead term.
        """
        page_size = self._get_kv_cache_memory_per_layer_per_block(block_size)
        num_full_attention_layers = self._get_num_full_attention_layers_per_device()
        gdn_state_reservation_bytes = self._get_gdn_state_reservation_bytes()
        if page_size == 0 and gdn_state_reservation_bytes == 0:
            return 0

        budget = self.get_memory_budget(
            gpu_memory_utilization=gpu_memory_utilization,
            non_kv_cache_overhead_bytes=non_kv_cache_overhead_bytes,
        )
        requested_memory = budget.requested_memory_bytes
        parameter_memory_per_device = budget.resident_plus_buffer_bytes
        overhead_bytes = budget.total_overhead_bytes

        if parameter_memory_per_device >= requested_memory:
            self._raise_memory_oom(
                reason="parameter_memory_exceeds_requested_budget",
                message=(
                    "Model parameter shard does not fit inside the requested GPU "
                    "memory budget."
                ),
                details={
                    "nominal_memory_bytes": budget.nominal_memory_bytes,
                    "usable_memory_bytes": budget.usable_memory_bytes,
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "planning_overhead_bytes": budget.planning_overhead_bytes,
                    "non_kv_cache_overhead_bytes": budget.non_kv_cache_overhead_bytes,
                    "block_size": int(block_size),
                },
            )

        available_kv_cache_memory = (
            requested_memory
            - parameter_memory_per_device
            - overhead_bytes
            - gdn_state_reservation_bytes
        )
        if available_kv_cache_memory <= 0:
            self._raise_memory_oom(
                reason="insufficient_kv_cache_budget",
                message="No KV cache budget remains after subtracting weights and non-KV overhead.",
                details={
                    "nominal_memory_bytes": budget.nominal_memory_bytes,
                    "usable_memory_bytes": budget.usable_memory_bytes,
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "planning_overhead_bytes": budget.planning_overhead_bytes,
                    "non_kv_cache_overhead_bytes": budget.non_kv_cache_overhead_bytes,
                    "gdn_state_reservation_bytes": gdn_state_reservation_bytes,
                    "available_kv_cache_memory_bytes": available_kv_cache_memory,
                    "block_size": int(block_size),
                    "page_size_bytes": int(page_size),
                    "num_layers": int(self._replica.num_layers),
                },
            )

        if page_size == 0 or num_full_attention_layers == 0:
            return 0

        num_blocks = int(
            available_kv_cache_memory // page_size // num_full_attention_layers
        )
        num_blocks = max(num_blocks, 0)

        if num_blocks <= 0:
            self._raise_memory_oom(
                reason="insufficient_kv_cache_budget",
                message="Not enough KV cache budget to allocate even one block.",
                details={
                    "nominal_memory_bytes": budget.nominal_memory_bytes,
                    "usable_memory_bytes": budget.usable_memory_bytes,
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "planning_overhead_bytes": budget.planning_overhead_bytes,
                    "non_kv_cache_overhead_bytes": budget.non_kv_cache_overhead_bytes,
                    "available_kv_cache_memory_bytes": available_kv_cache_memory,
                    "page_size_bytes": int(page_size),
                    "num_full_attention_layers": num_full_attention_layers,
                    "num_gdn_layers": self._get_num_gdn_layers_per_device(),
                    "gdn_state_reservation_bytes": gdn_state_reservation_bytes,
                },
            )

        return num_blocks

    @staticmethod
    def _sram_oom_details(budget: DeviceMemoryBudget, **extra: object) -> dict[str, object]:
        return {
            "nominal_memory_bytes": budget.nominal_memory_bytes,
            "usable_memory_bytes": budget.usable_memory_bytes,
            "requested_memory_bytes": budget.requested_memory_bytes,
            "parameter_memory_per_device_bytes": budget.resident_plus_buffer_bytes,
            "planning_overhead_bytes": budget.planning_overhead_bytes,
            "non_kv_cache_overhead_bytes": budget.non_kv_cache_overhead_bytes,
            "available_activation_bytes": budget.available_memory_bytes,
            "streamed_ffn_layers": budget.streamed_ffn_layers,
            "staging_buffer_count": budget.staging_buffer_count,
            **extra,
        }

    def validate_decode_ffn_sram_budget(self, budget: DeviceMemoryBudget) -> None:
        contract = self._sram_profile_contract
        has_relaxed_override = bool(
            hasattr(self._replica_config, "has_relaxed_memory_budget_override")
            and self._replica_config.has_relaxed_memory_budget_override()
        )
        details = self._sram_oom_details(budget)
        if budget.available_memory_bytes <= 0:
            self._raise_memory_oom(
                reason="insufficient_activation_budget",
                message=(
                    "No memory remains for decode-FFN activations after reserving weights, "
                    "staging buffer, and planning overhead: "
                    f"{budget.resident_plus_buffer_bytes / BINARY_MIB_BYTES:.2f} MiB + "
                    f"{budget.total_overhead_bytes / BINARY_MIB_BYTES:.2f} MiB = "
                    f"{budget.reserved_with_overhead_bytes / BINARY_MIB_BYTES:.2f} MiB > "
                    f"requested {budget.requested_memory_bytes / BINARY_MIB_BYTES:.2f} MiB "
                    f"(usable {budget.usable_memory_bytes / BINARY_MIB_BYTES:.2f} MiB, "
                    f"nominal {budget.nominal_memory_bytes / BINARY_MIB_BYTES:.2f} MiB, "
                    f"streamed_ffn_layers={budget.streamed_ffn_layers}, "
                    f"staging_buffers={budget.staging_buffer_count})."
                ),
                details=details,
            )

        is_all_resident_footprint = (
            budget.streamed_ffn_layers == 0
            or (
                budget.staging_buffer_count > 0
                and budget.streamed_ffn_layers <= budget.staging_buffer_count
            )
        )
        csv_blocks_all_resident = (
            is_all_resident_footprint
            and contract is not None
            and contract.rejects_all_resident_for_weight_bytes(
                self._param_counter.get_mlp_parameter_bytes_per_element()
            )
        )
        if csv_blocks_all_resident and not has_relaxed_override:
            self._raise_memory_oom(
                reason="profiling_sram_budget_exceeded",
                message=(
                    "Profiling CSV rejects all-resident decode-FFN "
                    f"(sram_fit_with_10mb_overhead={contract.sram_fit_with_10mb_overhead}, "
                    f"weight_streaming_required={contract.weight_streaming_required})."
                ),
                details=details,
            )

        if has_relaxed_override and not self._diagnostic_override_warned:
            dev = self._replica_config.device_config
            default_avail = (
                int(dev.get_usable_memory_bytes() * budget.effective_utilization)
                - budget.resident_plus_buffer_bytes
                - dev.get_planning_overhead_bytes()
                - budget.non_kv_cache_overhead_bytes
            )
            if csv_blocks_all_resident or default_avail <= 0:
                self._diagnostic_override_warned = True
                logger.warning(
                    "[SRAM_BUDGET_DIAGNOSTIC_OVERRIDE] decode-FFN streamed_ffn_layers=%d "
                    "runs only via relaxed override (usable=%.2f MiB, overhead=%.2f MiB vs "
                    "default %.2f / %.2f MiB; csv sram_fit_with_10mb_overhead=%s, "
                    "weight_streaming_required=%s). Diagnostic-only.",
                    budget.streamed_ffn_layers,
                    budget.usable_memory_bytes / BINARY_MIB_BYTES,
                    budget.planning_overhead_bytes / BINARY_MIB_BYTES,
                    dev.get_usable_memory_bytes() / BINARY_MIB_BYTES,
                    dev.get_planning_overhead_bytes() / BINARY_MIB_BYTES,
                    contract.sram_fit_with_10mb_overhead if contract else None,
                    contract.weight_streaming_required if contract else None,
                )

    def get_decode_ffn_activation_budget(
        self, budget: DeviceMemoryBudget
    ) -> FFNActivationBudget:
        """Compute physical FFN activation and workspace capacity from SRAM headroom."""
        return estimate_ffn_activation_budget(
            self._replica_config,
            budget.available_memory_bytes,
        )

    def validate_decode_ffn_activation_budget(
        self, budget: DeviceMemoryBudget
    ) -> FFNActivationBudget:
        """Validate decode-FFN SRAM budget, workspace, and >= 1-token activation capacity."""
        self.validate_decode_ffn_sram_budget(budget)
        act = self.get_decode_ffn_activation_budget(budget)
        if not act.fits_workspace or act.max_batch_tokens_from_sram < 1:
            if not act.fits_workspace:
                msg = (
                    "Decode-FFN fixed scratch workspace exceeds available SRAM headroom: "
                    f"workspace={act.workspace_bytes / BINARY_MIB_BYTES:.2f} MiB >= "
                    f"available={budget.available_memory_bytes / BINARY_MIB_BYTES:.2f} MiB."
                )
            else:
                msg = (
                    "Remaining decode-FFN SRAM headroom cannot fit even 1 token of activations: "
                    f"remaining={act.remaining_for_tokens_bytes} B < "
                    f"activation_bytes_per_token={act.activation_bytes_per_token} B "
                    f"(workspace={act.workspace_bytes} B, source={act.source})."
                )
            self._raise_memory_oom(
                reason="insufficient_activation_budget",
                message=msg,
                details=self._sram_oom_details(
                    budget,
                    workspace_bytes=act.workspace_bytes,
                    remaining_for_tokens_bytes=act.remaining_for_tokens_bytes,
                    activation_bytes_per_token=act.activation_bytes_per_token,
                    activation_source=act.source,
                ),
            )
        return act

    def get_max_batch_size(
        self,
        gpu_memory_utilization: Optional[float] = None,
        non_kv_cache_overhead_bytes: int = 0,
    ) -> int:
        """Return a legacy worst-case request-count estimate.

        Warning:
            This uses `replica.max_request_tokens` as a static per-request KV
            footprint proxy, so it is intentionally conservative and should not
            be used as the runtime admission bound for `vllm_v1` or `sglang`
            schedulers. Those schedulers admit work using token budget and
            block-level checks at runtime.
        """
        budget = self.get_memory_budget(
            gpu_memory_utilization=gpu_memory_utilization,
            non_kv_cache_overhead_bytes=non_kv_cache_overhead_bytes,
        )
        requested_memory = budget.requested_memory_bytes
        parameter_memory_per_device = budget.resident_plus_buffer_bytes
        overhead_bytes = budget.total_overhead_bytes
        kv_cache_memory_per_device_per_request = (
            self._get_kv_cache_memory_per_device_per_request()
        )

        memory_for_kv_cache = budget.available_memory_bytes

        # For clusters that do not use KV cache (e.g., DECODE_FFN),
        # bound the batch token capacity using physical FFN activation + workspace memory.
        if kv_cache_memory_per_device_per_request == 0:
            if self._cluster_type == ClusterType.DECODE_FFN:
                number_of_requests = self.validate_decode_ffn_activation_budget(
                    budget
                ).max_batch_tokens_from_sram
            else:
                raise NotImplementedError(
                    f"Unsupported cluster_type: {self._cluster_type}"
                )
        else:
            number_of_requests = (
                memory_for_kv_cache // kv_cache_memory_per_device_per_request
            )

        if number_of_requests <= 0:
            self._raise_memory_oom(
                reason="insufficient_request_budget",
                message="Not enough memory to store even a single worst-case request.",
                details={
                    "nominal_memory_bytes": budget.nominal_memory_bytes,
                    "usable_memory_bytes": budget.usable_memory_bytes,
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "memory_for_kv_cache_bytes": memory_for_kv_cache,
                    "kv_cache_per_request_bytes": kv_cache_memory_per_device_per_request,
                    "planning_overhead_bytes": budget.planning_overhead_bytes,
                    "non_kv_cache_overhead_bytes": budget.non_kv_cache_overhead_bytes,
                },
            )

        return number_of_requests

    def get_max_request_slots(
        self,
        gpu_memory_utilization: Optional[float] = None,
        non_kv_cache_overhead_bytes: int = 0,
    ) -> int:
        return (
            self.get_max_batch_size(
                gpu_memory_utilization,
                non_kv_cache_overhead_bytes,
            )
            * self._replica.num_pipeline_stages
        )

    @staticmethod
    def estimate_speculative_lookahead_tokens(
        method: str, planned_draft_tokens: int
    ) -> int:
        planned = int(planned_draft_tokens)
        if planned < 0:
            raise ValueError(
                f"planned_draft_tokens must be >= 0, got={planned_draft_tokens}"
            )
        if not method_uses_lookahead_slots(method):
            return 0
        return planned
