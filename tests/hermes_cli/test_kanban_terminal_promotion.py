"""Regression: promotion must never reopen a ``done``/``archived`` card.

Real incident (2026-11-20 12:04): one dispatcher pass wrote ~667 bare
``promoted`` events, including on cards that had been ``done`` since
2026-11-14 (t_f0730307, t_0036917c, t_1f72ae82 among them), each needing
a manual "restored to done".

Root cause: ``recompute_ready`` selects every ``todo``/``blocked`` card
whose parents are all ``done``/``archived`` and promotes it to ``ready``
via ``_resume_status_from_events`` — which treats a card's own terminal
``completed``/``closed``/``archived``/``status→done`` history as a
resumable phase. A card deliberately closed after completion (or restored
to ``done``) therefore reopened on the next tick, silently.

Fix: ``done`` and ``archived`` are terminal for EVERY promotion path —
dispatcher pass, explicit ``hermes kanban promote``, bulk re-promotion.
A promote on a terminal card is a no-op that stays VISIBLE in the card
history (``promotion_refused`` event), never a silent drop.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated DB. This worker run is itself inside a fenced delegate
    child context, so ``write_txn`` would refuse every write; the fence
    exists to stop children mutating the LIVE board, so point the whole
    board resolution at a throwaway file and drop the env markers."""
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_CLAIM_LOCK", raising=False)
    db = kbc.connect(tmp_path / "kanban.db")
    try:
        yield db
    finally:
        db.close()


def _done_card(conn, title: str) -> str:
    """Card completed normally, as in the incident."""
    tid = kb.create_task(conn, title=title, assignee="kitt")
    assert kb.complete_task(conn, tid, result="done")
    return tid


class TestRecomputeReadyKeepsTerminalCards:
    def test_done_card_survives_promotion_pass(self, conn):
        """A ``done`` card stays ``done`` across promotion passes and no
        ``promoted``/``ready`` event is written for it (incident shape:
        card done since 2026-11-14, 12:04 pass re-promotes it)."""
        tid = _done_card(conn, "finished work")
        for _ in range(3):
            assert kb.recompute_ready(conn) == 0, "done card must not promote"
        assert kb.get_task(conn, tid).status == "done"
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        assert "promoted" not in kinds, "promotion wrote a silent reopened event"

    def test_archived_card_survives_promotion_pass(self, conn):
        tid = kb.create_task(conn, title="archived card", assignee="kitt")
        kb.complete_task(conn, tid, result="done")
        assert kb.archive_task(conn, tid)
        assert kb.get_task(conn, tid).status == "archived"
        for _ in range(3):
            assert kb.recompute_ready(conn) == 0, "archived card must not promote"
        assert kb.get_task(conn, tid).status == "archived"

    def test_done_child_under_done_parent_not_reopened(self, conn):
        """The dependency-parked shape from the incident: child completed
        while the parent stayed open; when the parent finishes, the already
        -``done`` card must not cycle back to ``ready``."""
        parent = kb.create_task(conn, title="parent", assignee="kitt")
        child = kb.create_task(conn, title="child", assignee="kitt",
                               parents=[parent])
        assert kb.complete_task(conn, child, result="child done")
        assert kb.complete_task(conn, parent, result="parent done")
        for _ in range(3):
            assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, child).status == "done"

    def test_mixed_board_only_moves_non_terminal_cards(self, conn):
        """Aggregate guard: with done + archived + blocked + todo cards, a
        promotion pass changes only the non-terminal ones, and the count
        reported equals the cards actually moved."""
        done = _done_card(conn, "done card")
        arch = kb.create_task(conn, title="archived card")
        kb.complete_task(conn, arch, result="done")
        assert kb.archive_task(conn, arch)
        todo = kb.create_task(conn, title="open todo", assignee="kitt")
        # todo card with no parents -> promotes to ready on the first pass
        assert kb.recompute_ready(conn) == 1, "todo card must still promote"
        assert kb.get_task(conn, todo).status == "ready"
        assert kb.get_task(conn, done).status == "done"
        assert kb.get_task(conn, arch).status == "archived"
        # Second pass: nothing left to move; terminal cards untouched.
        assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, done).status == "done"
        assert kb.get_task(conn, arch).status == "archived"


class TestResumeStatusRespectsTerminalHistory:
    def test_resume_status_of_done_card_has_no_landing_status(self, conn):
        """``_resume_status_from_events`` must not treat a card's own
        ``completed``/``status→done`` event as a resumable phase — that is
        how a bare ``promoted`` event landed on finished cards."""
        tid = _done_card(conn, "card done at run N")
        # The event driving the bug: newest lifecycle event is 'completed'.
        assert kb._resume_status_from_events(conn, tid) not in ("ready", "review"), (
            "a finished card must not resolve to a resumable status"
        )


class TestExplicitPromotionIsStatusGated:
    def test_promote_task_refuses_done_card(self, conn):
        tid = _done_card(conn, "done card")
        ok, _err = kb.promote_task(conn, tid, actor="operator", reason="oops")
        assert not ok
        assert "done" in err
        assert kb.get_task(conn, tid).status == "done"
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        assert "promoted" not in kinds and "promoted_manual" not in kinds

    def test_promote_task_refuses_archived_card(self, conn):
        tid = kb.create_task(conn, title="archived")
        kb.complete_task(conn, tid, result="done")
        assert kb.archive_task(conn, tid)
        ok, _err = kb.promote_task(conn, tid, actor="operator", reason="oops")
        assert not ok
        assert kb.get_task(conn, tid).status == "archived"


class TestDashboardDirectPathKeepsTerminalCards:
    def test_set_status_direct_refuses_reopening_done(self, conn):
        """The dashboard's drag/drop path must not move a ``done`` card back
        to ``ready``/``todo``, and must not cascade-reopen its subtree."""
        import importlib.util as iu
        spec = iu.spec_from_file_location(
            "plugin_api_test",
            Path(__file__).resolve().parents[2]
            / "plugins/kanban/dashboard/plugin_api.py",
        )
        mod = iu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        parent = kb.create_task(conn, title="ancestor", assignee="kitt")
        child = kb.create_task(conn, title="child", assignee="kitt",
                               parents=[parent])
        assert kb.complete_task(conn, child, result="done")
        assert kb.complete_task(conn, parent, result="done")
        assert mod._set_status_direct(conn, parent, "todo") is False
        assert kb.get_task(conn, parent).status == "done"
        assert kb.get_task(conn, child).status == "done"
        kinds = [e.kind for e in kb.list_events(conn, child)]
        assert "descendant_invalidated" not in kinds
