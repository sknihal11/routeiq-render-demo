"""Downloadable executive PDF optimization report builder using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.models import OptimizationResult, RoutingInstance
from app.services.metrics_service import format_source_label

NAVY = colors.HexColor("#0F1B33")
TEAL = colors.HexColor("#0F766E")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
MUTED = colors.HexColor("#475569")

DEFAULT_EMISSION_FACTOR_KG_PER_L = 2.68  # Illustrative diesel factor (editable)


def build_pdf_report(
    *,
    instance: RoutingInstance,
    result: OptimizationResult,
    fuel_efficiency_km_per_l: float | None = 4.5,
    fuel_price_inr_per_l: float | None = 95.0,
    emission_factor_kg_per_l: float | None = DEFAULT_EMISSION_FACTOR_KG_PER_L,
    emission_factor_source: str | None = None,
    fleet_summary: dict[str, Any] | None = None,
) -> bytes:
    """Render a multi-section PDF report without modifying or recomputing optimization results."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"RouteIQ Report - {instance.name}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RouteIQTitle",
        parent=styles["Title"],
        textColor=NAVY,
        fontSize=18,
        spaceAfter=4,
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "RouteIQSubtitle",
        parent=styles["Normal"],
        textColor=MUTED,
        fontSize=9.5,
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "RouteIQH2",
        parent=styles["Heading2"],
        textColor=TEAL,
        fontSize=12,
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "RouteIQBody",
        parent=styles["Normal"],
        textColor=colors.HexColor("#1E293B"),
        fontSize=9,
        leading=12,
    )

    story: list[Any] = []
    unit = result.distance_unit
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    story.append(Paragraph("RouteIQ 2.0 — Optimization & Sustainability Report", title_style))
    story.append(
        Paragraph(
            f"Dataset: <b>{escape(instance.name)}</b> &nbsp;|&nbsp; Mode: <b>{escape(result.distance_mode)}</b> "
            f"&nbsp;|&nbsp; Unit: <b>{escape(unit)}</b> &nbsp;|&nbsp; Generated: {escape(generated_at)}",
            subtitle_style,
        )
    )

    # 1. Dataset Summary & Constraints
    story.append(Paragraph("1. Dataset Summary & Constraints", h2_style))
    total_demand = sum(c.demand for c in instance.customers)
    source_label = result.source_label or format_source_label(
        result.distance_mode, result.routing_source, result.routing_fallback_used
    )
    matrix_id = result.matrix_id or result.optimized.matrix_id or "N/A"
    summary_data = [
        ["Parameter", "Value", "Parameter", "Value"],
        ["Depots", str(len(instance.depots)), "Customers", str(len(instance.customers))],
        ["Total demand", str(total_demand), "Vehicle capacity", str(instance.vehicle_capacity)],
        ["Distance mode", result.distance_mode, "Cost source", source_label],
        ["Matrix ID", matrix_id, "Routing key", result.routing_source or "exact matrix"],
        ["Selected algorithm", result.selected_algorithm, "Solver status", result.solver_status],
        *(
            [["Plan coverage", "PARTIAL PLAN", "Unmet demand", f"{result.partial_plan_summary.unmet_demand} units"]]
            if result.is_partial_plan and result.partial_plan_summary
            else []
        ),
    ]
    t = Table(summary_data, colWidths=[38 * mm, 48 * mm, 38 * mm, 52 * mm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            (
                "PARTIAL PLAN: Coverage is incomplete because available managed fleet capacity or constraints "
                "could not serve all optional orders. Mandatory orders remain hard constraints, penalty units are "
                "kept separate from physical distance, and distance savings vs full demand are suppressed. "
                "The time-limited solver does not prove maximum possible coverage."
                if result.is_partial_plan
                else "Constraints enforced: every customer visited exactly once, non-split demand, "
                "capacity limits respected per vehicle, mandatory return to assigned home depot, "
                "and independent constraint verification. Results are best-found feasible solutions "
                "within the search budget (not claimed globally optimal)."
            ),
            body_style,
        )
    )

    if result.is_partial_plan and result.partial_plan_summary and result.partial_plan_summary.unassigned_orders:
        ps = result.partial_plan_summary
        story.append(Paragraph("Unassigned Orders (Partial Dispatch)", h2_style))
        un_rows = [["Order ID", "Priority", "Demand", "Reason"]]
        for o in ps.unassigned_orders:
            un_rows.append([escape(o.id), escape(o.priority), str(o.demand), escape(o.reason)])
        ut = Table(un_rows, colWidths=[28 * mm, 24 * mm, 20 * mm, 104 * mm])
        ut.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#B45309")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ut)
        story.append(
            Paragraph(
                f"Served: {ps.served_customer_count}/{ps.total_customer_count} orders | "
                f"High: {ps.high_served}/{ps.high_total} | Standard: {ps.standard_served}/{ps.standard_total} | "
                f"Internal solver penalty: {ps.solver_penalty_cost if ps.solver_penalty_cost is not None else 'N/A'} "
                "(separate from physical distance).",
                body_style,
            )
        )

    # 2. Baseline vs Optimized
    story.append(Paragraph("2. Baseline vs. Optimized Results", h2_style))
    b = result.baseline
    o = result.optimized
    cmp_data = [
        ["Metric", "Baseline", "Optimized", "Change"],
        [
            "Total distance",
            f"{b.total_distance:.3f} {unit}",
            f"{o.total_distance:.3f} {unit}",
            f"-{result.metrics.distance_saved:.3f} {unit} ({result.metrics.percentage_distance_improvement:.1f}%)",
        ],
        [
            "Active trucks",
            str(b.total_trucks),
            str(o.total_trucks),
            f"{o.total_trucks - b.total_trucks:+d}",
        ],
        [
            "Fleet utilization",
            f"{b.fleet_utilization_percentage:.1f}%",
            f"{o.fleet_utilization_percentage:.1f}%",
            f"{o.fleet_utilization_percentage - b.fleet_utilization_percentage:+.1f} pp",
        ],
        [
            "Total execution time",
            "—",
            f"{result.execution_time_ms:.1f} ms",
            "Hybrid pipeline",
        ],
    ]
    ct = Table(cmp_data, colWidths=[46 * mm, 40 * mm, 40 * mm, 50 * mm])
    ct.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ct)

    # 3. Algorithm Comparison
    if result.candidate_summaries:
        story.append(Paragraph("3. Sequential Algorithm Comparison", h2_style))
        alg_rows = [["Stage / Algorithm", "Warm Start", "Distance", "Trucks", "Util.", "Time (ms)", "Selected"]]
        for cs in result.candidate_summaries:
            dist_val = cs.get("total_distance")
            util_val = cs.get("fleet_utilization_percentage")
            time_val = cs.get("execution_time_ms")
            alg_rows.append(
                [
                    str(cs.get("display_name") or cs.get("algorithm") or "—")[:34],
                    str(cs.get("warm_started_from") or "—"),
                    f"{dist_val:.2f} {unit}" if isinstance(dist_val, (int, float)) else "N/A",
                    str(cs.get("total_trucks") if cs.get("total_trucks") is not None else "N/A"),
                    f"{util_val:.1f}%" if isinstance(util_val, (int, float)) else "N/A",
                    f"{time_val:.1f}" if isinstance(time_val, (int, float)) else "N/A",
                    "YES" if cs.get("is_selected") else "No",
                ]
            )
        at = Table(alg_rows, colWidths=[56 * mm, 22 * mm, 28 * mm, 16 * mm, 16 * mm, 20 * mm, 18 * mm])
        at.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(at)

    # 4. Vehicle Assignments & Route Details
    story.append(Paragraph("4. Vehicle Assignments & Route Details", h2_style))
    rt_rows = [["Vehicle", "Depot", "Load / Cap", "Util.", "Distance", "Ordered Stops"]]
    for r in o.routes:
        cap = r.capacity or instance.vehicle_capacity
        stops_str = " → ".join(r.ordered_stops)
        veh_label = (
            f"{r.vehicle_id} [EV, ret {r.projected_return_range_km:.2f} km]"
            if r.powertrain == "ev" and r.projected_return_range_km is not None
            else r.vehicle_id
        )
        rt_rows.append(
            [
                veh_label,
                r.depot_id,
                f"{r.total_load} / {cap}",
                f"{r.utilization_percentage:.1f}%",
                f"{r.total_distance:.2f} {unit}",
                Paragraph(escape(stops_str), ParagraphStyle("Stops", fontSize=7, leading=8.5)),
            ]
        )
    rt = Table(rt_rows, colWidths=[26 * mm, 16 * mm, 20 * mm, 14 * mm, 24 * mm, 76 * mm])
    rt.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(rt)

    # 5. Validation Status
    story.append(Paragraph("5. Independent Validation Status", h2_style))
    v = result.validation
    story.append(
        Paragraph(
            f"Status: <b>{'VERIFIED VALID' if v.is_valid else 'INVALID'}</b> &nbsp;|&nbsp; "
            f"Violations: <b>{v.violation_count}</b> &nbsp;|&nbsp; "
            f"Demand served: <b>{v.actual_total_demand} / {v.expected_total_demand}</b>",
            body_style,
        )
    )
    if v.errors:
        story.append(Paragraph("Errors: " + escape("; ".join(v.errors[:6])), body_style))

    # 6. Fuel, Cost & Carbon Emission Assumptions
    story.append(Paragraph("6. Fuel, Cost & Carbon Emission Estimates", h2_style))
    if result.distance_mode == "benchmark":
        story.append(
            Paragraph(
                "Fuel consumption, transportation cost, and CO2 emission estimates are strictly "
                "disabled for abstract benchmark_units datasets because grid units cannot be "
                "converted to kilometres, litres, currency, or emissions.",
                body_style,
            )
        )
    else:
        eff = fuel_efficiency_km_per_l if (fuel_efficiency_km_per_l and fuel_efficiency_km_per_l > 0) else 4.5
        price = fuel_price_inr_per_l if (fuel_price_inr_per_l and fuel_price_inr_per_l > 0) else 95.0
        ef = (
            emission_factor_kg_per_l
            if (emission_factor_kg_per_l is not None and emission_factor_kg_per_l >= 0)
            else DEFAULT_EMISSION_FACTOR_KG_PER_L
        )
        b_dist_fuel = b.total_distance
        o_dist_fuel = sum(r.total_distance for r in o.routes if r.powertrain != "ev")
        ev_routes_count = sum(1 for r in o.routes if r.powertrain == "ev")
        if ev_routes_count > 0:
            b_dist_fuel = o_dist_fuel  # Never apply diesel fuel math to EV distance.
            story.append(
                Paragraph(
                    f"Note: {ev_routes_count} EV route(s) use a distance-budget range model only "
                    "(not battery physics, charging optimization, or measured emissions). "
                    "Diesel fuel, cost, and CO2 figures below exclude EV route distance.",
                    body_style,
                )
            )
        b_fuel = b_dist_fuel / eff
        o_fuel = o_dist_fuel / eff
        saved_fuel = b_fuel - o_fuel
        b_cost = b_fuel * price
        o_cost = o_fuel * price
        saved_cost = b_cost - o_cost
        b_co2 = b_fuel * ef
        o_co2 = o_fuel * ef
        avoided_co2 = b_co2 - o_co2

        ef_note = escape(
            emission_factor_source
            or "Illustrative editable assumption (approximate diesel factor 2.68 kg CO2/L; verify locally before formal reporting)."
        )
        managed_note = ""
        if fleet_summary and isinstance(fleet_summary.get("estimated_total_fuel_liters"), (int, float)):
            managed_note = (
                f" Managed fleet per-vehicle estimate in snapshot: "
                f"{float(fleet_summary['estimated_total_fuel_liters']):.2f} L"
            )
            if isinstance(fleet_summary.get("estimated_total_cost_inr"), (int, float)):
                managed_note += f", INR {float(fleet_summary['estimated_total_cost_inr']):,.2f}."
            else:
                managed_note += "."
        sust_rows = [
            ["Estimate", "Baseline", "Optimized", "Delta / Saved"],
            ["Fuel consumption", f"{b_fuel:.2f} L", f"{o_fuel:.2f} L", f"{saved_fuel:.2f} L saved"],
            ["Fuel cost (INR)", f"{b_cost:,.2f}", f"{o_cost:,.2f}", f"{saved_cost:,.2f} saved"],
            ["CO2 emissions (kg)", f"{b_co2:.2f} kg", f"{o_co2:.2f} kg", f"{avoided_co2:.2f} kg avoided"],
        ]
        st = Table(sust_rows, colWidths=[46 * mm, 40 * mm, 40 * mm, 50 * mm])
        st.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(st)
        story.append(Spacer(1, 4))
        story.append(
            Paragraph(
                f"Assumptions: fuel efficiency = {eff:.2f} km/L, fuel price = INR {price:.2f}/L, "
                f"emission factor = {ef:.3f} kg CO2/L. {ef_note}{managed_note} "
                "All values are modeled estimates excluding live traffic, idling, and tolls.",
                ParagraphStyle("Note", parent=body_style, textColor=MUTED, fontSize=8),
            )
        )

    if result.warnings:
        story.append(Paragraph("Notes & Warnings", h2_style))
        for w in result.warnings[:8]:
            story.append(Paragraph(f"• {escape(w)}", body_style))

    doc.build(story)
    return buf.getvalue()
