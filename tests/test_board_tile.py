"""The due board tile: the declaration passes the SDK's check, tile_data lists today's
uncovered doses for the viewer, and Given runs the existing mark path and refreshes tiles."""

from datetime import datetime
from unittest.mock import MagicMock

import pytest
import jarvis_command_sdk as jcs

if "buttons" not in getattr(getattr(jcs, "TileRow", None), "__dataclass_fields__", {}):
    pytest.skip("SDK before 0.27.0 has no row buttons", allow_module_level=True)

from jarvis_command_sdk import RequestInformation  # noqa: E402
from jarvis_command_sdk.board_tiles import tile_data_to_dict  # noqa: E402

from commands.medication.command import MedicationCommand  # noqa: E402
from medication_shared.med_store import MedicationStore  # noqa: E402

ALICE, BOB = 42, 99
# A fixed local Wednesday morning, so slot windows don't depend on the wall clock.
NOW = datetime(2026, 7, 15, 9, 0).astimezone()


@pytest.fixture
def store(backend):
    return MedicationStore()


@pytest.fixture
def cmd():
    return MedicationCommand()


def _req(user_id=ALICE):
    return RequestInformation(voice_command="", conversation_id="c1", user_id=user_id)


def _rows(cmd, data):
    tile = cmd.get_board_tiles()["due"]
    return tile_data_to_dict(tile, data, cmd.command_name, set(cmd.get_callbacks()))["rows"]


def test_the_declaration_passes_the_sdk_check(cmd):
    tiles = cmd.get_board_tiles()
    assert list(tiles) == ["due"]
    t = tiles["due"]
    assert (t.shape, t.scope, t.refresh_seconds) == ("list", "personal", 600)
    preview = cmd.get_tile_preview(t)
    assert preview["rows"][0]["title"] == "Lisinopril"
    assert preview["rows"][0]["subtitle"] == "10 mg · 8:00 AM"
    assert preview["rows"][0]["buttons"][0]["callback"] == "mark_administered"
    assert "buttons" not in preview["rows"][3]


def test_due_lists_the_viewers_and_household_doses_earliest_first(store, cmd):
    store.add_medication(name="Vitamin D", dose="1 pill", dose_times=["12:30"], scope="personal", owner_user_id=ALICE)
    store.add_medication(name="Bob's pill", dose="5 mg", dose_times=["08:00"], scope="personal", owner_user_id=BOB)
    dog = store.add_medication(name="Rimadyl", dose="75mg", dose_times=["19:00", "7:00"], scope="household")
    rows = _rows(cmd, cmd._due_tile(store, ALICE, NOW))
    assert [(r["title"], r["subtitle"]) for r in rows] == [
        ("Rimadyl", "75mg · 7:00 AM"), ("Vitamin D", "1 pill · 12:30 PM"), ("Rimadyl", "75mg · 7:00 PM")]
    # Given only where the dose's window has opened.
    assert rows[0]["buttons"][0]["data"] == {"med_id": dog["id"], "dose_time": "07:00", "date": "2026-07-15"}
    assert "buttons" not in rows[1] and "buttons" not in rows[2]


def test_a_given_dose_leaves_the_list(store, cmd):
    med = store.add_medication(name="Rimadyl", dose="75mg", dose_times=["07:00", "19:00"], scope="household")
    store.log_dose(med, administered_by=ALICE, now=NOW, dose_time="07:00")
    rows = _rows(cmd, cmd._due_tile(store, ALICE, NOW))
    assert [r["subtitle"] for r in rows] == ["75mg · 7:00 PM"]


def test_no_meds_is_empty(store, cmd):
    data = cmd._due_tile(store, ALICE, NOW)
    assert data.rows == [] and data.empty == "No doses left today"


def test_tile_data_uses_the_viewer(store, cmd):
    store.add_medication(name="Bob's pill", dose="5 mg", dose_times=["08:00"], scope="personal", owner_user_id=BOB)
    assert cmd.tile_data("due", {}, _req(ALICE)).rows == []
    assert [r.title for r in cmd.tile_data("due", {}, _req(BOB)).rows] == ["Bob's pill"]


def test_given_marks_the_dose_and_refreshes_tiles(store, cmd, inbox):
    med = store.add_medication(name="Rimadyl", dose="75mg", dose_times=["07:00", "19:00"], scope="household")
    cmd.tiles_changed = MagicMock()
    btn = cmd._due_tile(store, ALICE, NOW).rows[0].buttons[0]
    assert btn.callback in cmd.get_callbacks()
    resp = cmd._mark_via_button(dict(btn.data), _req(ALICE), NOW)
    assert resp.context_data["recorded"] is True
    assert [r["dose_time"] for r in store.doses_on(med["id"], NOW.date())] == ["07:00"]
    cmd.tiles_changed.assert_called_once_with()
    assert len(inbox.posts) == 1  # the household broadcast, as for a push tap


def test_a_duplicate_given_does_not_refresh_tiles(store, cmd, inbox):
    med = store.add_medication(name="Rimadyl", dose="75mg", dose_times=["07:00"], scope="household")
    store.log_dose(med, administered_by=ALICE, now=NOW, dose_time="07:00")
    cmd.tiles_changed = MagicMock()
    cmd._mark_via_button({"med_id": med["id"], "dose_time": "07:00", "date": "2026-07-15"}, _req(ALICE), NOW)
    cmd.tiles_changed.assert_not_called()
