"""Unit and UI integration tests for Phase 14: Resizable & Reorderable Dashboard Canvas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from core.canvas_layout import (
    cycle_chart_height,
    move_chart_in_list,
    next_height_preset,
    pack_dashboard_rows,
    toggle_chart_width,
)
from core.contracts import ChartSpec, ReportConfig
from core.data_manager import detect_column_types, load_dataset
from core.html_exporter import build_interactive_html_report
from core.persistence import deserialize_report_config, serialize_report_config


def _make_chart(chart_id: str, col_span: int = 1, height: int = 360) -> ChartSpec:
    """Create a minimal valid ChartSpec for layout testing."""
    return ChartSpec(
        chart_id=chart_id,
        title=f"Chart {chart_id}",
        chart_type="bar",
        x_col="region",
        y_col="total_revenue",
        aggregation="sum",
        col_span=col_span,  # type: ignore[arg-type]
        height=height,
    )


class TestCanvasLayoutHelpers:
    """Verify deterministic grid packing, immutable reordering, and resize helpers."""

    def test_pack_dashboard_rows_sequences(self) -> None:
        # [1, 1, 2, 1] -> [[1, 1], [2], [1]]
        seq_a = [_make_chart("a", 1), _make_chart("b", 1), _make_chart("c", 2), _make_chart("d", 1)]
        rows_a = pack_dashboard_rows(seq_a)
        assert [[spec.col_span for _, spec in row] for row in rows_a] == [[1, 1], [2], [1]]
        assert [[idx for idx, _ in row] for row in rows_a] == [[0, 1], [2], [3]]

        # [1, 2, 1, 1] -> [[1], [2], [1, 1]]
        seq_b = [_make_chart("a", 1), _make_chart("b", 2), _make_chart("c", 1), _make_chart("d", 1)]
        rows_b = pack_dashboard_rows(seq_b)
        assert [[spec.col_span for _, spec in row] for row in rows_b] == [[1], [2], [1, 1]]
        assert [[idx for idx, _ in row] for row in rows_b] == [[0], [1], [2, 3]]

        # Empty & all full-width
        assert pack_dashboard_rows([]) == []
        rows_full = pack_dashboard_rows([_make_chart("x", 2), _make_chart("y", 2)])
        assert [[spec.chart_id for _, spec in row] for row in rows_full] == [["x"], ["y"]]

    def test_move_chart_in_list_immutability_and_boundary_guards(self) -> None:
        original = [_make_chart("c0"), _make_chart("c1"), _make_chart("c2")]
        orig_ids = [c.chart_id for c in original]

        moved_earlier = move_chart_in_list(original, 1, -1)
        assert [c.chart_id for c in moved_earlier] == ["c1", "c0", "c2"]
        assert [c.chart_id for c in original] == orig_ids  # Never mutated

        moved_later = move_chart_in_list(original, 1, 1)
        assert [c.chart_id for c in moved_later] == ["c0", "c2", "c1"]

        # Boundary guards
        assert [c.chart_id for c in move_chart_in_list(original, 0, -1)] == orig_ids
        assert [c.chart_id for c in move_chart_in_list(original, 2, 1)] == orig_ids
        assert [c.chart_id for c in move_chart_in_list(original, 99, 1)] == orig_ids

        with pytest.raises(ValueError):
            move_chart_in_list(original, 0, 2)  # type: ignore[arg-type]

    def test_width_toggle_and_height_cycling_non_destructive(self) -> None:
        original = [_make_chart("c0", col_span=1, height=360)]

        widened = toggle_chart_width(original, 0)
        assert original[0].col_span == 1
        assert widened[0].col_span == 2
        assert toggle_chart_width(widened, 0)[0].col_span == 1

        # 360 -> 480 -> 300 -> 360
        step1 = cycle_chart_height(original, 0)
        assert original[0].height == 360
        assert step1[0].height == 480
        step2 = cycle_chart_height(step1, 0)
        assert step2[0].height == 300
        step3 = cycle_chart_height(step2, 0)
        assert step3[0].height == 360
        assert next_height_preset(340) == 360


class TestPortableLayoutPersistenceAndHTMLExport:
    """Verify backward-compatible JSON loading, round-trip persistence, and HTML sync."""

    def test_backward_compatible_json_without_layout_fields(self) -> None:
        legacy_payload = {
            "version": "1.0",
            "report_name": "Legacy Report",
            "charts": [
                {
                    "chart_id": "legacy01",
                    "title": "Legacy Bar Chart",
                    "chart_type": "bar",
                    "x_col": "region",
                    "y_col": "total_revenue",
                    "aggregation": "sum",
                }
            ],
        }
        restored = deserialize_report_config(json.dumps(legacy_payload))
        assert len(restored.charts) == 1
        assert restored.charts[0].col_span == 1
        assert restored.charts[0].height == 360

    def test_roundtrip_persistence_preserves_custom_layout_and_validates_bounds(self) -> None:
        report = ReportConfig(
            report_name="Custom Canvas Layout",
            charts=[
                _make_chart("hero", col_span=2, height=480),
                _make_chart("compact", col_span=1, height=300),
            ],
        )
        raw_json = serialize_report_config(report)
        restored = deserialize_report_config(raw_json)
        assert restored.charts[0].col_span == 2
        assert restored.charts[0].height == 480
        assert restored.charts[1].col_span == 1
        assert restored.charts[1].height == 300

        with pytest.raises(ValidationError):
            _make_chart("bad_span", col_span=3)
        with pytest.raises(ValidationError):
            _make_chart("bad_height", height=120)

    def test_html_export_reflects_col_span_full_and_custom_height(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        col_types = detect_column_types(df)

        charts = [
            _make_chart("hero", col_span=2, height=480),
            _make_chart("side", col_span=1, height=300),
        ]
        html_bytes = build_interactive_html_report(
            report_title="Layout Sync Brief",
            author_notes="Testing 1-to-1 layout export",
            dataset_name="retail_sales.csv",
            filtered_df=df,
            column_types=col_types,
            kpis=[],
            charts=charts,
            narrative=["Custom canvas layout exported."],
        )
        html_text = html_bytes.decode("utf-8")
        assert ".chart-card-full" in html_text
        assert 'class="card chart-card chart-card-full" data-col-span="2" data-height="480"' in html_text
        assert 'class="card chart-card" data-col-span="1" data-height="300"' in html_text
        assert '"height":480' in html_text or '"height": 480' in html_text
        assert '"height":300' in html_text or '"height": 300' in html_text


class TestCanvasLayoutUIWiring:
    """Verify card layout toolbar actions inside 2. Visual Canvas via AppTest."""

    def test_visual_canvas_reorder_width_toggle_and_height_cycle(
        self, project_root: Path
    ) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        at.run()
        assert not at.exception

        at.button(key="load_sample_retail_sales.csv").click().run()
        assert not at.exception

        at.segmented_control(key="active_workspace").set_value("2. Visual Canvas").run()
        assert not at.exception

        # Populate pinned dashboard charts in one click
        at.button(key="auto_generate_dashboard_btn").click().run()
        assert not at.exception
        charts = at.session_state["charts"]
        assert len(charts) >= 2
        first_id = charts[0].chart_id
        second_id = charts[1].chart_id

        # Toggle width on chart 0: 1 -> 2
        at.button(key=f"toggle_width_{first_id}").click().run()
        assert not at.exception
        assert at.session_state["charts"][0].col_span == 2

        # Cycle height on chart 0: 360 -> 480
        at.button(key=f"cycle_height_{first_id}").click().run()
        assert not at.exception
        assert at.session_state["charts"][0].height == 480

        # Move chart 0 later -> swaps with chart 1
        at.button(key=f"move_next_{first_id}").click().run()
        assert not at.exception
        assert at.session_state["charts"][0].chart_id == second_id
        assert at.session_state["charts"][1].chart_id == first_id

        # Move it back earlier -> returns to index 0
        at.button(key=f"move_prev_{first_id}").click().run()
        assert not at.exception
        assert at.session_state["charts"][0].chart_id == first_id
