# SPDX-License-Identifier: Apache-2.0
"""Tests of turning a model's reading of a prompt into an input data request."""

import datetime as dt

import pytest

from chiltepin.agents.data import _answer as A

UTC = dt.timezone.utc
# A Wednesday afternoon
NOW = dt.datetime(2024, 6, 5, 15, 30, tzinfo=UTC)
TODAY = NOW.date()


def at(*parts):
    return dt.datetime(*parts, tzinfo=UTC)


@pytest.mark.parametrize("name", [None, "UTC", " z ", "GMT", "Zulu"])
def test_utc_is_the_zone_unless_another_is_named(name):
    assert A.zone(name) is UTC


def test_a_zone_is_named_as_iana_names_it():
    assert str(A.zone("America/Denver")) == "America/Denver"
    with pytest.raises(ValueError, match="'Mountain' is not a time zone"):
        A.zone("Mountain")
    with pytest.raises(ValueError, match="not a time zone"):
        A.zone("../etc/passwd")


@pytest.mark.parametrize(
    ("phrase", "day"),
    [
        ("2024-06-01", dt.date(2024, 6, 1)),
        ("today", TODAY),
        ("Yesterday", dt.date(2024, 6, 4)),
        ("tomorrow", dt.date(2024, 6, 6)),
        ("the day before yesterday", dt.date(2024, 6, 3)),
        ("2 days ago", dt.date(2024, 6, 3)),
        ("two days ago", dt.date(2024, 6, 3)),
        ("1 day ago", dt.date(2024, 6, 4)),
        ("ten days ago", dt.date(2024, 5, 26)),
        ("in 3 days", dt.date(2024, 6, 8)),
        ("in one day", dt.date(2024, 6, 6)),
        # Today is a Wednesday
        ("last tuesday", dt.date(2024, 6, 4)),
        ("last Wednesday", dt.date(2024, 5, 29)),
        ("friday", dt.date(2024, 5, 31)),
        ("this monday", dt.date(2024, 6, 3)),
        ("this sunday", dt.date(2024, 6, 9)),
        ("next thursday", dt.date(2024, 6, 6)),
        ("next wednesday", dt.date(2024, 6, 12)),
    ],
)
def test_the_day_is_worked_out_from_today(phrase, day):
    assert A.day_of(phrase, TODAY) == day


def test_days_cross_months_and_years():
    assert A.day_of("yesterday", dt.date(2024, 1, 1)) == dt.date(2023, 12, 31)
    assert A.day_of("yesterday", dt.date(2024, 3, 1)) == dt.date(2024, 2, 29)


@pytest.mark.parametrize(
    ("phrase", "message"),
    [
        ("June 1", "'June 1' is not a day. A day is 'today', 'yesterday'"),
        ("2024-02-30", "is not a day"),
        ("soon", "is not a day"),
        ("many days ago", "'many' is not a number of days"),
        ("last monday morning", "is not a day"),
        ("previous friday", "is not a day"),
        ("99999999 days ago", "99999999 days is more than the 36500 a day may be"),
        ("in 36501 days", "36501 days is more than the 36500"),
    ],
)
def test_a_day_that_is_not_one_is_refused(phrase, message):
    with pytest.raises(ValueError, match=message):
        A.day_of(phrase, TODAY)


def test_a_moment_is_a_utc_hour():
    assert A.moment("yesterday", 12, None, NOW) == (at(2024, 6, 4, 12), None)
    # An hour in a zone the prompt names: 6 am in Denver in June is 12 UTC
    assert A.moment("2024-06-01", 6, "America/Denver", NOW) == (
        at(2024, 6, 1, 12),
        None,
    )
    # And in January, without daylight saving time, 13 UTC
    assert A.moment("2024-01-15", 6, "America/Denver", NOW) == (
        at(2024, 1, 15, 13),
        None,
    )


def test_today_is_today_in_the_moment_s_zone():
    # 03:00 UTC on June 5 is still June 4 in Denver
    early = at(2024, 6, 5, 3)
    assert A.moment("today", 18, "America/Denver", early) == (at(2024, 6, 5, 0), None)
    assert A.moment("today", 0, None, early) == (at(2024, 6, 5, 0), None)


def test_an_hour_the_clocks_skip_or_repeat_is_reported():
    # Clocks in Denver went from 02:00 to 03:00 on 2024-03-10
    assert A.moment("2024-03-10", 2, "America/Denver", NOW) == (
        at(2024, 3, 10, 9),
        "03:00 MDT, since 02:00 does not happen on 2024-03-10 in America/Denver, "
        "when daylight saving time starts",
    )
    # And from 02:00 back to 01:00 on 2024-11-03, so 01:00 is the first
    assert A.moment("2024-11-03", 1, "America/Denver", NOW) == (
        at(2024, 11, 3, 7),
        "01:00 MDT, the first of the two 01:00s on 2024-11-03 in America/Denver, "
        "when daylight saving time ends",
    )
    assert A.moment("2024-11-03", 3, "America/Denver", NOW)[1] is None
    # Havana's clocks skip midnight, so a day without an hour is reported both ways
    assert A.moment("2024-03-10", None, "America/Havana", NOW)[1] == (
        "00, since the prompt does not say the hour, and then 01:00 CDT, since "
        "00:00 does not happen on 2024-03-10 in America/Havana, when daylight "
        "saving time starts"
    )


def test_a_range_s_first_and_last_hours_are_reported_apart():
    answer = {
        "ics_or_lbcs": "ics",
        "start_day": "2024-03-09",
        "last_day": "2024-03-10",
        "last_hour": 2,
        "timezone": "America/Denver",
        "cycle_frequency_hours": 24,
    }
    _, defaults = A.request_of(answer, {}, NOW)
    assert defaults["hour"] == "00, since the prompt does not say the hour"
    assert defaults["last_hour"].startswith("03:00 MDT, since 02:00 does not happen")


def test_a_number_of_days_in_other_digits_is_not_one():
    with pytest.raises(ValueError, match="is not a number of days"):
        A.day_of("² days ago", TODAY)
    with pytest.raises(ValueError, match=r"^123456789012\.\.\. days is more than"):
        A.day_of("1234567890123456789 days ago", TODAY)


def test_a_moment_without_an_hour_is_at_00():
    assert A.moment("last tuesday", None, None, NOW) == (
        at(2024, 6, 4, 0),
        "00, since the prompt does not say the hour",
    )


def test_a_moment_off_the_utc_hour_is_refused():
    with pytest.raises(ValueError, match=r"is 06:30 UTC, which no cycle is at"):
        A.moment("2024-06-01", 12, "Asia/Kolkata", NOW)


def answer_of(**fields):
    return {"start_day": "yesterday", "start_hour": 12, **fields}


def test_a_request_from_an_answer():
    answer = answer_of(
        source="HRRR",
        grid=None,
        ics_or_lbcs="both",
        forecast_length=18,
        lbc_interval_hours=3,
        start_hour=13,
    )
    request, defaults = A.request_of(answer, {"output_path": "/stage"}, NOW)
    assert request == {
        "source": "HRRR",
        "ics_or_lbcs": "both",
        "forecast_length": 18,
        "lbc_interval_hours": 3,
        "yyyymmddhh": "2024060413",
        "output_path": "/stage",
    }
    assert defaults == {}


def test_the_caller_s_keys_replace_the_answer_s():
    answer = answer_of(source="RAP", ics_or_lbcs="ics")
    given = {"source": "GFS", "ics_or_lbcs": "both", "lbc_interval_hours": 12}
    request, defaults = A.request_of(answer, given, NOW)
    assert request["source"] == "GFS" and request["ics_or_lbcs"] == "both"
    assert request["lbc_interval_hours"] == 12 and defaults == {}
    # A time the caller gives is used, and the answer's is not read
    request, _ = A.request_of({"start_day": "soon"}, {"yyyymmddhh": "2024060100"}, NOW)
    assert request == {
        "yyyymmddhh": "2024060100",
        "ics_or_lbcs": "both",
        "lbc_interval_hours": 6,
    }
    request, _ = A.request_of({"start_day": "soon"}, {"first_cycle": "2024060100"}, NOW)
    assert "yyyymmddhh" not in request
    # Any of the caller's times, so the model's cannot conflict with them
    for key in ("last_cycle", "cycle_frequency_hours"):
        request, _ = A.request_of({"start_day": "soon"}, {key: 1}, NOW)
        assert "yyyymmddhh" not in request and "first_cycle" not in request


def test_what_a_prompt_leaves_out_has_defaults_that_are_reported():
    answer = {"start_day": "2024-06-01", "forecast_length": 48}
    request, defaults = A.request_of(answer, {}, NOW)
    assert request == {
        "forecast_length": 48,
        "yyyymmddhh": "2024060100",
        "ics_or_lbcs": "both",
        "lbc_interval_hours": 6,
    }
    assert defaults == {
        "hour": "00, since the prompt does not say the hour",
        "ics_or_lbcs": "both, since the prompt does not say whether the run is "
        "global or limited-area",
        "lbc_interval_hours": "6, since the prompt does not say how often the "
        "boundary conditions are",
    }
    # Initial conditions alone need no interval
    answer = {"start_day": "2024-06-01", "start_hour": 0, "ics_or_lbcs": "ics"}
    assert A.request_of(answer, {}, NOW) == (
        {"ics_or_lbcs": "ics", "yyyymmddhh": "2024060100"},
        {},
    )


def test_several_runs_from_an_answer():
    answer = {
        "ics_or_lbcs": "ics",
        "start_day": "2024-06-01",
        "start_hour": 0,
        "last_day": "2024-06-03",
        "last_hour": 12,
        "cycle_frequency_hours": 12,
    }
    request, defaults = A.request_of(answer, {}, NOW)
    assert request == {
        "ics_or_lbcs": "ics",
        "first_cycle": "2024060100",
        "last_cycle": "2024060312",
        "cycle_frequency_hours": 12,
    }
    assert defaults == {}
    # Daily, if the prompt does not say how often, and at 00 without an hour
    answer.update(cycle_frequency_hours=None, last_hour=None)
    request, defaults = A.request_of(answer, {}, NOW)
    assert request["cycle_frequency_hours"] == 24
    assert set(defaults) == {"last_hour", "cycle_frequency_hours"}
    # Both in the time zone the prompt names
    answer.update(timezone="America/Denver", start_hour=18, last_hour=18)
    request, _ = A.request_of(answer, {}, NOW)
    assert (request["first_cycle"], request["last_cycle"]) == (
        "2024060200",
        "2024060400",
    )
