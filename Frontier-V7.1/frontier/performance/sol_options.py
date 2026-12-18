"""Command-line and result conventions for the Trace HPP2 model."""
from dataclasses import asdict

from .hpp2_sol import DEFAULT_SOL, PEAK_TFLOPS, SRAM_TBPS, RING_GBPS, SOLConfig


def add_sol_options(parser):
    group = parser.add_argument_group("HPP2 SOL assumptions (fractions, default 1)")
    group.add_argument("--compute-efficiency", type=float, default=DEFAULT_SOL.compute_efficiency,
                       help="Fraction of HPP2 peak compute throughput, (0, 1]")
    group.add_argument("--memory-efficiency", type=float, default=DEFAULT_SOL.memory_efficiency,
                       help="Fraction of on-chip SRAM bandwidth, (0, 1]. Does not scale M2N or the ring.")
    group.add_argument("--overlap", type=float, default=DEFAULT_SOL.overlap,
                       help="Fraction of GEMM compute and SRAM access that overlaps, [0, 1]")


def parse_sol(parser, args):
    try:
        return SOLConfig(compute_efficiency=args.compute_efficiency,
                         memory_efficiency=args.memory_efficiency, overlap=args.overlap)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))


def sol_metadata(sol):
    return dict(model_revision="V7.1", hpp2_timing="analytic_sol", sol=asdict(sol),
                peak_tflops_per_die=PEAK_TFLOPS, sram_TBps_per_die=SRAM_TBPS,
                ring_GBps=RING_GBPS, measured_hpp2=False)


def sol_caption(meta):
    """Label each scenario without suggesting that the assumptions were measured."""
    if "sol" not in meta:
        return ""
    s = SOLConfig(**meta["sol"])
    return (f"算力 {s.compute_efficiency * 100:.5g}%，SRAM 带宽 {s.memory_efficiency * 100:.5g}%，"
            f"重叠率 {s.overlap * 100:.5g}%")
