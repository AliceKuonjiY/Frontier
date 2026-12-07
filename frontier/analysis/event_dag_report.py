"""Sweep result tables and Pareto HTML for event-DAG replay."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

def summarize_sweep_results(
    results: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Flatten sweep results into a stable CSV-friendly table."""

    rows = []
    for case in results:
        if case.get("status") != "ok":
            rows.append(
                {
                    "name": case.get("name"),
                    "status": case.get("status", "error"),
                    "simulation_end_time": None,
                    "mean_request_e2e": None,
                    "max_request_e2e": None,
                    "order_changed": None,
                    "resource_order_conflict": None,
                    "truncation_invalid": None,
                    "truncation_reason": None,
                    "unmatched_overrides": None,
                    "error": case.get("error"),
                }
            )
            continue
        e2e_values = [
            float(value)
            for value in (case.get("request_e2e") or {}).values()
            if value is not None
        ]
        rows.append(
            {
                "name": case["name"],
                "status": "ok",
                "simulation_end_time": float(case["simulation_end_time"]),
                "mean_request_e2e": (
                    statistics.fmean(e2e_values) if e2e_values else None
                ),
                "max_request_e2e": max(e2e_values) if e2e_values else None,
                "order_changed": bool(case.get("order_changed", False)),
                "resource_order_conflict": bool(
                    case.get("resource_order_conflict", False)
                ),
                "truncation_invalid": bool(
                    case.get("truncation_invalid", False)
                ),
                "truncation_reason": case.get("truncation_reason"),
                "unmatched_overrides": (
                    ";".join(case.get("unmatched_overrides") or [])
                    or None
                ),
                "error": None,
            }
        )
    return rows


def write_sweep_csv(results: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    rows = summarize_sweep_results(results)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "status",
        "simulation_end_time",
        "mean_request_e2e",
        "max_request_e2e",
        "order_changed",
        "resource_order_conflict",
        "truncation_invalid",
        "truncation_reason",
        "unmatched_overrides",
        "error",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pareto_frontier(
    points: Sequence[Tuple[str, float, float]],
    *,
    minimize_x: bool = True,
    minimize_y: bool = True,
) -> List[Tuple[str, float, float]]:
    """Return non-dominated points for two lower-is-better metrics."""

    if not minimize_x or not minimize_y:
        raise ValueError("pareto_frontier currently supports lower-is-better metrics")
    frontier = []
    for point in points:
        name, x_value, y_value = point
        dominated = False
        for other_name, other_x, other_y in points:
            if other_name == name:
                continue
            if (
                other_x <= x_value
                and other_y <= y_value
                and (other_x < x_value or other_y < y_value)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda item: (item[1], item[2], item[0]))


def pareto_eligible_rows(
    rows: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    """Return rows that may participate in the Pareto frontier."""

    return [
        row
        for row in rows
        if not row.get("order_changed")
        and not row.get("resource_order_conflict")
        and not row.get("truncation_invalid")
        and not row.get("unmatched_overrides")
    ]


def write_sweep_pareto_html(
    results: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Pareto HTML requires plotly") from exc

    rows = [
        row
        for row in summarize_sweep_results(results)
        if row["status"] == "ok"
        and row["simulation_end_time"] is not None
        and row["mean_request_e2e"] is not None
    ]
    if not rows:
        raise ValueError("no successful sweep cases to plot")
    eligible = pareto_eligible_rows(rows)
    eligible_row_ids = {id(row) for row in eligible}
    valid_points = [
        (
            str(row["name"]),
            float(row["simulation_end_time"]),
            float(row["mean_request_e2e"]),
        )
        for row in eligible
    ]
    invalid_points = [
        (
            str(row["name"]),
            float(row["simulation_end_time"]),
            float(row["mean_request_e2e"]),
        )
        for row in rows
        if id(row) not in eligible_row_ids
    ]
    frontier = pareto_frontier(valid_points)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[point[1] for point in valid_points],
            y=[point[2] for point in valid_points],
            mode="markers+text",
            text=[point[0] for point in valid_points],
            textposition="top center",
            name="sweep cases",
        )
    )
    if invalid_points:
        fig.add_trace(
            go.Scatter(
                x=[point[1] for point in invalid_points],
                y=[point[2] for point in invalid_points],
                mode="markers+text",
                text=[point[0] for point in invalid_points],
                textposition="top center",
                marker={"symbol": "x-open", "size": 10},
                name="needs full simulation (order/truncation)",
            )
        )
    if frontier:
        fig.add_trace(
            go.Scatter(
                x=[point[1] for point in frontier],
                y=[point[2] for point in frontier],
                mode="lines+markers",
                text=[point[0] for point in frontier],
                name="Pareto frontier",
            )
        )
    fig.update_layout(
        title="Event-DAG duration sweep",
        xaxis_title="simulation end time (s, lower is better)",
        yaxis_title="mean request E2E (s, lower is better)",
    )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")


