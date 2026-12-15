"""Unit tests for VidurCCBackend full-range LUT/extrapolation and decode batching default."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.cc_backend.backends.vidur_cc_backend import VidurCCBackend
from frontier.cc_backend.cc_backend_config import VidurCCBackendConfig
from frontier.config import ClusterConfig, ReplicaConfig
from frontier.config.execution_time_predictor_config import (
    RandomForrestExecutionTimePredictorConfig,
)
from frontier.execution_time_predictor.shared_prediction_model_manager import (
    ExecutionTimePredictionModelManager,
)
from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.types import ClusterType


def _write_sample_all_reduce_csv(path: Path) -> Path:
    rows = [
        # TP2 curve spanning 5 KB to 80 MB (well past the legacy 200 KB / 100k-element cliff)
        {"num_workers": 2, "devices_per_node": 2, "collective": "all_reduce", "size": 5120, "time_stats.all_reduce.median": 0.005459},
        {"num_workers": 2, "devices_per_node": 2, "collective": "all_reduce", "size": 163840, "time_stats.all_reduce.median": 0.005814},
        {"num_workers": 2, "devices_per_node": 2, "collective": "all_reduce", "size": 327680, "time_stats.all_reduce.median": 0.006989},
        {"num_workers": 2, "devices_per_node": 2, "collective": "all_reduce", "size": 10485760, "time_stats.all_reduce.median": 0.053122},
        {"num_workers": 2, "devices_per_node": 2, "collective": "all_reduce", "size": 20971520, "time_stats.all_reduce.median": 0.090301},
        {"num_workers": 2, "devices_per_node": 2, "collective": "all_reduce", "size": 41943040, "time_stats.all_reduce.median": 0.161442},
        {"num_workers": 2, "devices_per_node": 2, "collective": "all_reduce", "size": 83886080, "time_stats.all_reduce.median": 0.301362},
        # TP4 curve for worker-count selection test
        {"num_workers": 4, "devices_per_node": 4, "collective": "all_reduce", "size": 5120, "time_stats.all_reduce.median": 0.005549},
        {"num_workers": 4, "devices_per_node": 4, "collective": "all_reduce", "size": 20971520, "time_stats.all_reduce.median": 0.112693},
        {"num_workers": 4, "devices_per_node": 4, "collective": "all_reduce", "size": 41943040, "time_stats.all_reduce.median": 0.209640},
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_vidur_cc_backend_covers_full_profiled_range_past_200kb_cliff(tmp_path: Path) -> None:
    ar_csv = _write_sample_all_reduce_csv(tmp_path / "all_reduce.csv")
    cfg = VidurCCBackendConfig(
        all_reduce_input_file=str(ar_csv),
        send_recv_input_file=str(tmp_path / "missing_send_recv.csv"),
        cache_dir=str(tmp_path / "cache"),
        intra_node_bandwidth_gbps=600.0,
    )
    backend = VidurCCBackend(cfg, ClusterType.MONOLITHIC, "h200", "h200_dgx", num_devices=2)

    # Exact hit below legacy cliff (1 token = 5120 B)
    assert backend.predict_allreduce(5120, num_devices=2) == pytest.approx(0.005459, rel=1e-9)

    # Exact hit well past legacy 200 KB cliff (4096 tokens = 20,971,520 B)
    # Previously fell back to 600 Gbps and returned ~0.2806 ms (+211% error).
    assert backend.predict_allreduce(20971520, num_devices=2) == pytest.approx(0.090301, rel=1e-9)

    # Piecewise-linear interpolation at exact midpoint between 10 MB and 20 MB (3072 tokens)
    midpoint_bytes = (10485760 + 20971520) // 2
    expected_mid = 0.5 * (0.053122 + 0.090301)
    assert backend.predict_allreduce(midpoint_bytes, num_devices=2) == pytest.approx(expected_mid, rel=1e-9)

    # Multi-worker lookup selects the matching TP=4 curve
    assert backend.predict_allreduce(20971520, num_devices=4) == pytest.approx(0.112693, rel=1e-9)


def test_vidur_cc_backend_extrapolates_continuously_above_max_profiled_size(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ar_csv = _write_sample_all_reduce_csv(tmp_path / "all_reduce.csv")
    cfg = VidurCCBackendConfig(
        all_reduce_input_file=str(ar_csv),
        send_recv_input_file=str(tmp_path / "missing_send_recv.csv"),
        cache_dir=str(tmp_path / "cache"),
    )
    backend = VidurCCBackend(cfg, ClusterType.MONOLITHIC, "h200", "h200_dgx", num_devices=2)

    # Query 2x max profiled size (160 MB)
    query_bytes = 83886080 * 2
    tail_slope = (0.301362 - 0.161442) / (83886080 - 41943040)
    expected = 0.301362 + tail_slope * (query_bytes - 83886080)

    with caplog.at_level(logging.WARNING):
        pred = backend.predict_allreduce(query_bytes, num_devices=2)

    assert pred == pytest.approx(expected, rel=1e-9)
    assert any("exceeds profiled max" in rec.message for rec in caplog.records)


def test_vidur_cc_backend_config_propagates_fallback_bandwidth_across_roles() -> None:
    base = VidurCCBackendConfig(
        all_reduce_input_file="/tmp/custom_ar.csv",
        intra_node_bandwidth_gbps=2984.0,
        network_bandwidth_gbps=400.0,
        network_latency_us=5.5,
    )
    cluster_cfg = object.__new__(ClusterConfig)
    cluster_cfg.cc_backend_config = base
    cluster_cfg.prefill_cc_backend_config_intra_node_bandwidth_gbps = 2400.0
    prefill_cfg = cluster_cfg._create_vidur_cc_backend_config("prefill")
    decode_cfg = cluster_cfg._create_vidur_cc_backend_config("decode")

    assert prefill_cfg.all_reduce_input_file == "/tmp/custom_ar.csv"
    assert prefill_cfg.intra_node_bandwidth_gbps == pytest.approx(2400.0)
    assert prefill_cfg.network_bandwidth_gbps == pytest.approx(400.0)
    assert prefill_cfg.network_latency_us == pytest.approx(5.5)

    assert decode_cfg.intra_node_bandwidth_gbps == pytest.approx(2984.0)
    assert decode_cfg.network_bandwidth_gbps == pytest.approx(400.0)
    assert decode_cfg.network_latency_us == pytest.approx(5.5)


def test_shared_manager_skips_redundant_comm_training_when_vidur_cc_backend_configured() -> None:
    manager = object.__new__(ExecutionTimePredictionModelManager)
    vidur_cluster = ClusterConfig(
        num_replicas=1,
        replica_config=ReplicaConfig(model_name="Qwen3-4B"),
        cc_backend_config=VidurCCBackendConfig(),
    )
    assert manager._should_train_communication_models(vidur_cluster) is False

    no_cc_cluster = SimpleNamespace(cc_backend_config=None)
    assert manager._should_train_communication_models(no_cc_cluster) is True


def test_attention_decode_batching_overhead_defaults_to_zero_and_respects_override() -> None:
    default_cfg = RandomForrestExecutionTimePredictorConfig()
    assert default_cfg.attention_decode_batching_overhead_fraction == pytest.approx(0.0)

    class _DummyPredictorImpl(SklearnExecutionTimePredictor):
        def _get_grid_search_params(self):
            return {}

        def _get_estimator(self):
            raise RuntimeError("Not used")

    predictor = _DummyPredictorImpl.__new__(_DummyPredictorImpl)
    predictor._cluster_type = ClusterType.DECODE
    predictor._predictions = {"attn_decode": {(8, 512): 0.250}}
    predictor._supports_operation = lambda _op: True  # type: ignore[attr-defined]
    predictor._get_batch_decode_attention_params = lambda _batch: (8, 512)  # type: ignore[attr-defined]
    predictor._get_late_decode_only_calibration_scale = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    predictor._get_calibration_scale = lambda *_a, **_kw: 1.0  # type: ignore[attr-defined]
    batch = SimpleNamespace(id=1, num_prefill_tokens=0, num_decode_tokens=8)

    # Default 0.0 -> no double-counting penalty on batched decode tables
    predictor._attention_decode_batching_overhead_fraction = (
        default_cfg.attention_decode_batching_overhead_fraction
    )
    assert predictor._get_attention_decode_execution_time(batch) == pytest.approx(0.250)

    # Explicit 0.1 override remains supported for legacy single-sequence tables
    predictor._attention_decode_batching_overhead_fraction = 0.1
    assert predictor._get_attention_decode_execution_time(batch) == pytest.approx(0.275)


def test_canonical_qwen3_4b_h200_attention_tables_cover_short_kv_decode() -> None:
    """Guard against stale kv_cache_size>=1024 attention tables inflating kv=512 decode."""
    repo_root = Path(__file__).resolve().parents[2]
    profile_dir = repo_root / "data" / "profiling" / "compute" / "h200" / "Qwen3-4B"
    for filename, expected_mtype in (
        ("attention_kernel_only.csv", "KERNEL_ONLY"),
        ("attention.csv", "CUDA_EVENT"),
    ):
        df = pd.read_csv(profile_dir / filename)
        assert set(df["measurement_type"].unique()) == {expected_mtype}
        decode_df = df[df["is_prefill"] == False]  # noqa: E712
        assert not decode_df.empty
        assert decode_df["kv_cache_size"].min() <= 512
        for tp in (1, 2, 4, 8):
            row_512 = decode_df[
                (decode_df["num_tensor_parallel_workers"] == tp)
                & (decode_df["kv_cache_size"] == 512)
                & (decode_df["batch_size"] == 32)
            ]
            assert len(row_512) == 1, f"Missing TP={tp}, kv=512, b=32 decode row in {filename}"
        # Sanity bound on TP=2, kv=512, b=32 kernel-only decode attention (< 1.5 ms across 36 layers;
        # stale kv>=1024 table inflated this to 2.617 ms before batching overhead).
        if filename == "attention_kernel_only.csv":
            tp2_b32 = decode_df[
                (decode_df["num_tensor_parallel_workers"] == 2)
                & (decode_df["kv_cache_size"] == 512)
                & (decode_df["batch_size"] == 32)
            ]
            assert float(tp2_b32["time_stats.attn_decode.median"].iloc[0]) * 36.0 < 1.5

