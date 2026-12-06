# SPDX-License-Identifier: Apache-2.0
"""Turning a model's reading of a prompt into an input data request.

The model says what the prompt asks for, and when, in words it can get right:
the day as a short phrase of a few forms, such as "yesterday", "2 days ago",
"2024-06-01" or "last tuesday", and an hour, in a time zone the prompt names or
UTC. The code works out the times from the agent's
current time, so a model never computes a date. What the prompt leaves out is
given a default, which the result reports. It imports only the standard
library and chiltepin's own modules, so the agent process can run it.
"""

import datetime as dt
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from chiltepin.agents.data._catalog import format_cycle

WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
# The hours between boundary conditions a prompt that does not say gets
DEFAULT_LBC_INTERVAL = 6
# The keys of a request that say when its runs are
TIME_KEYS = ("yyyymmddhh", "first_cycle", "last_cycle", "cycle_frequency_hours")
# The keys of the request the model's answer gives, as the request names them
ANSWER_KEYS = (
    "source",
    "grid",
    "ics_or_lbcs",
    "forecast_length",
    "lbc_interval_hours",
    "time_offset_hours",
)


def zone(name: Optional[str]) -> dt.tzinfo:
    """Return the time zone a prompt names, by its IANA name, or UTC.

    Raises
    ------
    ValueError
        If no time zone has the name.
    """
    if name is None or name.strip().upper() in ("UTC", "Z", "GMT", "ZULU"):
        return dt.timezone.utc
    try:
        return ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(
            f"{name!r} is not a time zone. Give the IANA name of one, such as "
            "America/Denver"
        ) from None


# Numbers a prompt may write as words, for "two days ago"
NUMBERS = {
    word: number
    for number, word in enumerate(
        "zero one two three four five six seven eight nine ten".split()
    )
}
# The most days from today a prompt may count, a century
MAX_DAYS = 36500
# The forms of a day, as the model and its errors name them
DAY_FORMS = (
    "'today', 'yesterday', 'tomorrow', 'N days ago', 'in N days', a date as "
    "YYYY-MM-DD, or 'last', 'this' or 'next' and a weekday, such as 'last tuesday'"
)


def day_of(text: Any, today: dt.date) -> dt.date:
    """Return the day a phrase of the model's names, from ``today`` in its zone.

    The phrase is one of ``DAY_FORMS``: a weekday is ``last``, the latest
    before today, ``next``, the first after today, or ``this``, the one in
    today's week, which starts on Monday. A weekday alone is the last.

    Raises
    ------
    ValueError
        If the phrase is not one of the forms.
    """
    words = str(text).strip().lower().replace(",", " ").split()
    phrase = " ".join(words)
    relative = {"today": 0, "yesterday": -1, "tomorrow": 1}
    if phrase in relative:
        return today + dt.timedelta(days=relative[phrase])
    if phrase == "the day before yesterday":
        return today - dt.timedelta(days=2)
    count = None
    if len(words) == 3 and words[1:] in (["days", "ago"], ["day", "ago"]):
        count = -_count(words[0])
    elif len(words) == 3 and words[0] == "in" and words[2] in ("days", "day"):
        count = _count(words[1])
    if count is not None:
        return today + dt.timedelta(days=count)
    if len(words) == 1:
        try:
            return dt.date.fromisoformat(phrase)
        except ValueError:
            pass
    which, weekday = "", ""
    if len(words) == 2:
        which, weekday = words
    elif len(words) == 1:
        which, weekday = "last", words[0]
    if which in ("last", "this", "next") and weekday in WEEKDAYS:
        number = WEEKDAYS.index(weekday)
        if which == "this":
            return today + dt.timedelta(days=number - today.weekday())
        if which == "next":
            return today + dt.timedelta(days=(number - today.weekday()) % 7 or 7)
        return today - dt.timedelta(days=(today.weekday() - number) % 7 or 7)
    raise ValueError(f"{text!r} is not a day. A day is {DAY_FORMS}")


def _count(word: str) -> int:
    """Return a number of days, written in digits or as a word up to ten."""
    if word in NUMBERS:
        return NUMBERS[word]
    if not (word.isascii() and word.isdigit()):
        raise ValueError(f"{word[:20]!r} is not a number of days")
    if len(word) > len(str(MAX_DAYS)) or int(word) > MAX_DAYS:
        shown = word if len(word) <= 12 else f"{word[:12]}..."
        raise ValueError(
            f"{shown} days is more than the {MAX_DAYS} a day may be from today"
        )
    return int(word)


def moment(
    day: Any, hour: Optional[int], timezone: Optional[str], now: dt.datetime
) -> Tuple[dt.datetime, Optional[str]]:
    """Return the UTC hour of a day and hour the model read, and its default, if any.

    The day is worked out in the time zone, so "yesterday at noon Mountain
    time" is yesterday in Denver. Without an hour it is at 00, in its zone,
    which is reported. An hour the clocks skip, when daylight saving time
    starts, is the hour after it, and one that happens twice, when it ends, is
    the first, both of which are reported. Minutes past the hour, in a zone a
    half hour from UTC, are refused, since a cycle is on the hour.

    Raises
    ------
    ValueError
        If the day is not one, as ``day_of()`` raises, or the time zone is
        not one, or the hour is not on a UTC hour.
    """
    tz = zone(timezone)
    date = day_of(day, now.astimezone(tz).date())
    taken = None
    if hour is None:
        hour, taken = 0, "00, since the prompt does not say the hour"
    local = dt.datetime(date.year, date.month, date.day, int(hour), tzinfo=tz)
    utc = local.astimezone(dt.timezone.utc)
    back = utc.astimezone(tz)
    shift = None
    if (back.date(), back.hour) != (date, int(hour)):
        shift = (
            f"{back.strftime('%H:%M %Z')}, since {int(hour):02d}:00 does not "
            f"happen on {date} in {tz}, when daylight saving time starts"
        )
    elif local.replace(fold=1).utcoffset() != local.utcoffset():
        shift = (
            f"{local.strftime('%H:%M %Z')}, the first of the two {int(hour):02d}:00s "
            f"on {date} in {tz}, when daylight saving time ends"
        )
    if shift is not None:
        taken = shift if taken is None else f"{taken}, and then {shift}"
    if utc.minute or utc.second:
        raise ValueError(
            f"{local.isoformat()} is {utc.strftime('%H:%M')} UTC, which no cycle is at"
        )
    return utc, taken


def request_of(
    answer: Dict[str, Any], given: Dict[str, Any], now: dt.datetime
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Return the request a model's answer makes, with the caller's keys, and its defaults.

    ``answer`` is the model's answer, as ``_prompt.InputDataAnswer`` has it.
    ``given`` holds the keys the caller gave with the prompt, such as
    ``output_path``, which replace the answer's. A request for both initial
    and boundary conditions is made when neither says which, and boundaries
    every ``DEFAULT_LBC_INTERVAL`` hours when neither says how often. Each
    default is reported, by the key it is for, with why.

    Raises
    ------
    ValueError
        If the answer's times are not ones, as ``moment()`` raises.
    """
    request: Dict[str, Any] = {
        key: answer[key] for key in ANSWER_KEYS if answer.get(key) is not None
    }
    defaults: Dict[str, str] = {}
    # The caller's times are used, if it gives any, so the model's cannot
    # conflict with them
    timed = not any(key in given for key in TIME_KEYS)
    if timed:
        timezone = answer.get("timezone")
        first, taken = moment(
            answer["start_day"], answer.get("start_hour"), timezone, now
        )
        if taken is not None:
            defaults["hour"] = taken
        if answer.get("last_day") is None:
            request["yyyymmddhh"] = format_cycle(first)
        else:
            last, taken = moment(
                answer["last_day"], answer.get("last_hour"), timezone, now
            )
            if taken is not None:
                defaults["last_hour"] = taken
            request.update(
                first_cycle=format_cycle(first),
                last_cycle=format_cycle(last),
                cycle_frequency_hours=answer.get("cycle_frequency_hours") or 24,
            )
            if answer.get("cycle_frequency_hours") is None:
                defaults["cycle_frequency_hours"] = (
                    "24, since the prompt does not say how often the runs are"
                )
    request.update(given)
    if "ics_or_lbcs" not in request:
        request["ics_or_lbcs"] = "both"
        defaults["ics_or_lbcs"] = (
            "both, since the prompt does not say whether the run is global or "
            "limited-area"
        )
    lbcs = str(request["ics_or_lbcs"]).strip().lower() in ("both", "lbcs")
    if lbcs and "lbc_interval_hours" not in request:
        request["lbc_interval_hours"] = DEFAULT_LBC_INTERVAL
        defaults["lbc_interval_hours"] = (
            f"{DEFAULT_LBC_INTERVAL}, since the prompt does not say how often "
            "the boundary conditions are"
        )
    return request, defaults
