from datetime import UTC, date, datetime, timedelta, timezone

import pytest

pytest.importorskip("psycopg")  # the `store` dependency group, which the script imports

from scripts.render_benchmark_dashboard import (  # noqa: E402
    DocumentRow,
    WeekScore,
    _rates,
    render_table,
    scores_by_model,
)

_GEMINI = "google/gemini-3.8-flash"


def _f1(tp: int, fp: int, fn: int) -> float:
    return _rates(tp, fp, fn)[2]


def _last_row_cells(table: str) -> list[str]:
    return [cell.strip() for cell in table.splitlines()[-1].strip("|").split("|")]


def _row(run_id: str, created_at: datetime, tp: int, fp: int, fn: int) -> DocumentRow:
    return (run_id, _GEMINI, created_at, tp, fp, fn)


class TestScoresByModel:
    def test_two_runs_on_the_same_day_are_scored_separately(self) -> None:
        # The 2026-09-30 failed-then-redispatched workflow, with its real counts at IoU 0.5.
        first = _row("first", datetime(2026, 9, 30, 11, 5, tzinfo=UTC), 162, 33, 53)
        rerun = _row("rerun", datetime(2026, 9, 30, 11, 33, tzinfo=UTC), 176, 33, 39)

        scores = scores_by_model([first, rerun])

        assert scores == {
            _GEMINI: [
                WeekScore(date(2026, 9, 30), _f1(176, 33, 39)),
                WeekScore(date(2026, 9, 30), _f1(162, 33, 53)),
            ]
        }

    def test_the_documents_of_one_run_are_pooled(self) -> None:
        created_at = datetime(2026, 11, 30, 6, 10, tzinfo=UTC)
        rows = [_row("run", created_at, 10, 2, 3), _row("run", created_at, 5, 1, 0)]

        assert scores_by_model(rows) == {_GEMINI: [WeekScore(date(2026, 11, 30), _f1(15, 3, 3))]}

    def test_runs_are_newest_first_whatever_order_the_rows_arrive_in(self) -> None:
        week = timedelta(days=7)
        start = datetime(2026, 11, 16, 6, 10, tzinfo=UTC)
        rows = [
            _row("middle", start + week, 2, 0, 0),
            _row("oldest", start, 1, 0, 0),
            _row("newest", start + 2 * week, 3, 0, 0),
        ]

        dates = [score.run_date for score in scores_by_model(rows)[_GEMINI]]

        assert dates == [date(2026, 11, 30), date(2026, 11, 23), date(2026, 11, 16)]

    def test_the_run_date_is_the_utc_date(self) -> None:
        kyiv = timezone(timedelta(hours=2))
        rows = [_row("run", datetime(2026, 12, 1, 1, 30, tzinfo=kyiv), 1, 0, 0)]

        assert scores_by_model(rows)[_GEMINI][0].run_date == date(2026, 11, 30)


class TestRenderTable:
    def test_the_delta_is_against_the_previous_run_on_the_same_day(self) -> None:
        first = _row("first", datetime(2026, 9, 30, 11, 5, tzinfo=UTC), 162, 33, 53)
        rerun = _row("rerun", datetime(2026, 9, 30, 11, 33, tzinfo=UTC), 176, 33, 39)

        table = render_table([_GEMINI], scores_by_model([first, rerun]))

        assert _last_row_cells(table) == [f"`{_GEMINI}`", "0.830", "▲ +0.040", "2026-09-30"]

    def test_a_model_without_runs_is_listed_as_such(self) -> None:
        table = render_table([_GEMINI], scores_by_model([]))

        assert _last_row_cells(table) == [f"`{_GEMINI}`", "—", "—", "no runs yet"]
