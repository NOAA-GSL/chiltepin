# SPDX-License-Identifier: Apache-2.0
"""Ask an LLM what mesh a prompt describes.

The model answers in the fields of ``MeshPromptResponse``: a resolution, a
name, the places the mesh covers, and optionally a shape, a method, and the
latitudes of a channel. instructor makes it answer with a tool call, and its
validators normalize what a model writes in different ways, such as "15 km" or
"limited area". A value they cannot normalize is sent back to the model with
the reason, for it to try again.

The model never writes a mesh request. The agent builds one from these fields,
so a model's answer can only name places and choices, which are checked.

Credentials come from the environment of the process that calls the model, as
litellm reads them, for example ``AWS_BEARER_TOKEN_BEDROCK`` for Bedrock. They
are never arguments, and are removed from error messages.

This module needs the ``chiltepin[llm]`` extra.
"""

import ast
import math
import os
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

METHODS = {
    "project_hexes": (
        "project_hexes",
        "project hexes",
        "hex_projection",
        "hex projection",
        "hexagonal projection",
        "hexagon projection",
    ),
    "create_region": (
        "create_region",
        "create region",
        "limited_area",
        "limited area",
        "mpas_limited_area",
        "mpas limited area",
        "mpas-limited-area",
        "lam",
        "limited area model",
        "regional extraction",
        "cutout",
        "cut out",
    ),
}

SHAPES = {
    "rectangle": ("rectangle", "rectangular", "square", "box", "bounding box", "rect"),
    "circle": ("circle", "circular", "round", "disk", "disc"),
    "ellipse": ("ellipse", "elliptical", "elliptic", "oval"),
    "polygon": ("polygon", "polygonal", "convex hull", "hull", "outline"),
    "channel": ("channel", "band", "latitude band", "zonal band", "belt", "strip"),
}

# Longest mesh name the agent accepts, in bytes
MAX_NAME_BYTES = 200

# Most places one prompt can name
MAX_NAMES = 300

# Times a request is tried again when the provider's content filter wrongly
# refuses it, which Bedrock sometimes does
FILTER_ATTEMPTS = 4

# Times instructor sends an invalid answer back to the model
VALIDATION_RETRIES = 3

_RESOLUTION_RE = re.compile(
    r"\s*([0-9]+(?:\.[0-9]+)?)\s*(?:km|kms|kilometers?|kilometres?)?\s*",
    re.IGNORECASE,
)


def _lookup(value: str, table, what: str) -> str:
    key = " ".join(value.casefold().replace("_", " ").replace("-", " ").split())
    for canonical, names in table.items():
        if key in {
            " ".join(n.replace("_", " ").replace("-", " ").split()) for n in names
        }:
            return canonical
    raise ValueError(
        f"Unknown {what} {value!r}. Use one of: {', '.join(table)}, or null"
    )


def normalize_method(value: Optional[str]) -> Optional[str]:
    """Return the method a name stands for, such as "limited area"."""
    if value is None or not str(value).strip():
        return None
    return _lookup(str(value), METHODS, "method")


def normalize_shape(value: Optional[str]) -> Optional[str]:
    """Return the shape a name stands for, such as "oval"."""
    if value is None or not str(value).strip():
        return None
    return _lookup(str(value), SHAPES, "shape")


def normalize_resolution(value: Any) -> str:
    """Return a resolution as the agent writes it, such as "15km" for "15 km"."""
    if isinstance(value, bool):
        raise ValueError(f"Resolution must be a number of km, got {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        match = _RESOLUTION_RE.fullmatch(str(value))
        if not match:
            raise ValueError(
                f"Resolution must be a number of km, such as '15km', got {value!r}"
            )
        number = float(match.group(1))
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"Resolution must be greater than 0 km, got {value!r}")
    # Digits and a point, as the agent reads them, without an exponent
    digits = f"{number:.6f}".rstrip("0").rstrip(".")
    if digits == "0":
        raise ValueError(f"Resolution must be at least 0.000001 km, got {value!r}")
    return f"{digits}km"


def normalize_name(value: Any) -> str:
    """Return a mesh name made safe for a file name, such as "japan_15km".

    Letters, digits, ".", "_" and "-" are kept, accents are dropped, and other
    characters become "_".
    """
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    if not text:
        raise ValueError(f"Name {value!r} has no letters or digits")
    if len(text.encode()) > MAX_NAME_BYTES:
        raise ValueError(f"Name must be at most {MAX_NAME_BYTES} characters")
    return text


def _listed(value: Any) -> List[Any]:
    """Return the names in a value, as a list.

    Small models sometimes write a list as a string, such as
    "['Texas', 'Oklahoma']", which is read as the list it holds.
    """
    text = value.strip() if isinstance(value, str) else ""
    if text.startswith("[") and text.endswith("]"):
        try:
            # Text in brackets is a list, or not a literal at all
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            pass
    return [value]


def _names(values: Any) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    flat = [name for value in values for name in _listed(value)]
    seen, names = set(), []
    for value in flat:
        name = " ".join(str(value).split())
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            names.append(name)
    if len(names) > MAX_NAMES:
        raise ValueError(f"At most {MAX_NAMES} places can be named")
    return names


class MeshPromptResponse(BaseModel):
    """The mesh a prompt describes."""

    resolution: str = Field(description="Mesh resolution in km, such as '15km'")
    name: str = Field(description="Short mesh name, such as 'japan_15km'")
    method: Optional[str] = Field(
        default=None,
        description=(
            "'project_hexes' or 'create_region' if the user names a method, or null"
        ),
    )
    shape: Optional[str] = Field(
        default=None,
        description=(
            "'rectangle', 'circle', 'ellipse', 'polygon' or 'channel' if the user "
            "names a shape, or null"
        ),
    )
    region_names: List[str] = Field(
        default_factory=list,
        description="Names of the places the mesh covers. Empty for a global mesh.",
    )
    exclude_names: List[str] = Field(
        default_factory=list, description="Names of places to leave out"
    )
    upper_lat: Optional[float] = Field(
        default=None, description="Northern latitude of a channel, in degrees"
    )
    lower_lat: Optional[float] = Field(
        default=None, description="Southern latitude of a channel, in degrees"
    )

    @field_validator("resolution", mode="before")
    @classmethod
    def check_resolution(cls, value: Any) -> str:
        return normalize_resolution(value)

    @field_validator("name", mode="before")
    @classmethod
    def check_name(cls, value: Any) -> str:
        return normalize_name(value)

    @field_validator("method", mode="before")
    @classmethod
    def check_method(cls, value: Any) -> Optional[str]:
        return normalize_method(value)

    @field_validator("shape", mode="before")
    @classmethod
    def check_shape(cls, value: Any) -> Optional[str]:
        return normalize_shape(value)

    @field_validator("region_names", "exclude_names", mode="before")
    @classmethod
    def check_names(cls, value: Any) -> List[str]:
        return _names(value)

    @field_validator("upper_lat", "lower_lat")
    @classmethod
    def check_latitude(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not -90 <= value <= 90:
            raise ValueError(f"A latitude must be from -90 to 90, got {value}")
        return value

    @model_validator(mode="after")
    def check_channel(self) -> "MeshPromptResponse":
        if self.shape != "channel":
            # Latitudes only describe a channel
            self.upper_lat = self.lower_lat = None
            return self
        if self.upper_lat is None or self.lower_lat is None:
            raise ValueError("A channel needs both upper_lat and lower_lat")
        if self.upper_lat == self.lower_lat:
            raise ValueError("A channel's upper_lat and lower_lat must differ")
        if self.upper_lat < self.lower_lat:
            self.upper_lat, self.lower_lat = self.lower_lat, self.upper_lat
        # A channel goes around the globe, so it covers no named places.
        # Places it leaves out stay, as that cannot be made.
        self.region_names = []
        return self

    @property
    def is_global(self) -> bool:
        """Whether the prompt asks for a global mesh."""
        return not self.region_names and self.shape != "channel"


def system_prompt() -> str:
    """Return the instructions the model gets."""
    return (
        "You turn a request for an MPAS weather model mesh into the fields of the "
        "MeshPromptResponse tool. Answer only by calling that tool.\n"
        "A global or regional mesh of any shape can have any resolution the user "
        "asks for.\n"
        "- resolution: the resolution the user asks for, such as '15km'. If they "
        "give none, use '60km'.\n"
        "- name: a short name for the mesh, made of letters, digits and "
        "underscores, such as 'japan_15km'. Use the name the user gives, if any.\n"
        "- region_names: the places the mesh covers, as English names of "
        "continents, countries, or states and provinces, as Natural Earth names "
        "them, such as 'Europe', 'Japan', 'United States of America', 'Texas' or "
        "'Quebec'. 'Europe' does not include Russia, so name Russia too if the "
        "user includes it. A US state's name alone, such as 'Georgia' or "
        "'Florida', means the US state, so write it alone unless the user means "
        "something else: write 'Georgia (country)' for the country, and a state "
        "or province of another country with its country after a comma, such as "
        "'Florida, Uruguay' or 'Punjab, India'. For a region "
        "known by another name, such as 'Tornado Alley' or 'the Rockies', "
        "list the countries or states it covers. For the contiguous United "
        "States, also called CONUS or the lower 48, name just 'Contiguous United "
        "States'. Name a city or county "
        "only if the user asks for one. For a global mesh, leave it empty.\n"
        "- exclude_names: places to leave out of a larger region, such as Spain "
        "for 'Europe without Spain'. Leave out only what the user leaves out, "
        "and only continents, countries, states and provinces. Otherwise "
        "empty.\n"
        "- shape: 'rectangle', 'circle', 'ellipse', 'polygon' or 'channel', only "
        "if the user names a shape. Otherwise null. A channel is a band of "
        "latitude around the whole globe, such as the tropics.\n"
        "- method: only if the user names how to make the mesh, otherwise null. "
        "'project_hexes' (also called hex projection) makes a new rectangular "
        "mesh. 'create_region' (also called limited area, MPAS limited area, LAM, "
        "or a cutout) cuts a region from a global mesh. These words name methods, "
        "not places.\n"
        "- upper_lat and lower_lat: for a channel only, its northern and "
        "southern latitudes in degrees. The tropics are 23.43676 to -23.43676.\n"
    )


def _secrets() -> List[str]:
    """Return the values of environment variables that look like credentials."""
    pattern = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
    return [
        value
        for name, value in os.environ.items()
        if pattern.search(name) and len(value) >= 8
    ]


def redact(text: str) -> str:
    """Return text with the values of credential variables replaced."""
    for secret in sorted(_secrets(), key=len, reverse=True):
        text = text.replace(secret, "<redacted>")
    return text


def ask(
    prompt: str,
    model: str,
    timeout: float = 120,
    reasoning_effort: Optional[str] = None,
    correction: Optional[Tuple[MeshPromptResponse, str]] = None,
) -> MeshPromptResponse:
    """Return the mesh the model reads in a prompt.

    ``model`` is a litellm model string, such as
    ``bedrock/us.anthropic.claude-sonnet-5-5`` or ``ollama_chat/qwen3:8b``.
    Models that cannot be made to call a tool, as some Bedrock models cannot,
    are asked to, which ``drop_params`` lets litellm do.

    ``reasoning_effort``, if given, is passed to litellm, which sets how much
    a model reasons before answering. ``"none"`` turns reasoning off for
    Ollama's Qwen and Gemma models, and ``"low"`` keeps it short for GPT-OSS,
    which cannot turn it off. Reasoning is slow without a GPU. Providers that
    do not take it drop it.

    ``correction`` is an earlier answer and why it could not be used, such as
    a place that was not found, which the model is told so it can answer
    again.

    Raises
    ------
    RuntimeError
        If the model cannot be reached or gives no valid answer. The message
        holds no credentials.
    """
    import instructor
    import litellm

    # litellm otherwise prints help to standard output with each error
    litellm.suppress_debug_info = True

    options = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}

    def completion(**kwargs):
        return litellm.completion(drop_params=True, **options, **kwargs)

    client = instructor.from_litellm(completion)
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": prompt},
    ]
    if correction is not None:
        earlier, reason = correction
        messages += [
            {"role": "assistant", "content": earlier.model_dump_json()},
            {
                "role": "user",
                "content": f"That answer could not be used: {reason}. Answer again "
                "with place names that fix this.",
            },
        ]
    attempt = 0
    while True:
        attempt += 1
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                response_model=MeshPromptResponse,
                max_retries=VALIDATION_RETRIES,
                timeout=timeout,
            )
        except Exception as e:
            message = redact(str(e))
            if "content filtering policy" in message.lower() and (
                attempt < FILTER_ATTEMPTS
            ):
                time.sleep(2**attempt)
                continue
            # The original error can hold the request, so it is not chained
            raise RuntimeError(
                f"The LLM request failed: {type(e).__name__}: {message}"
            ) from None


# Shapes create_region cuts, which project_hexes cannot make
CUT_SHAPES = ("circle", "ellipse", "polygon", "channel")

# What a regional mesh is made as when what the prompt asks for cannot be made,
# in order: a project_hexes rectangle, then create_region shapes, the last a
# rectangle, for one asked for that project_hexes cannot draw
FALLBACKS = (
    ("project_hexes", "rectangle"),
    ("create_region", "polygon"),
    ("create_region", "circle"),
    ("create_region", "ellipse"),
    ("create_region", "rectangle"),
)


# The shapes that make a shape the prompt names. A rectangle is a polygon.
MADE_AS = {"polygon": ("polygon", "rectangle")}


# Letters with no decomposition into a plain letter and an accent
_PLAIN_LETTERS = str.maketrans(
    {"đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "ı": "i"}
)


def _plain(text: str) -> str:
    """Return text without accents, "_" and "-" as spaces, in its own case."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_PLAIN_LETTERS))
    text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(text.replace("_", " ").replace("-", " ").split())


def _words(text: str) -> str:
    """Return text as names are compared: plain and lower case."""
    return _plain(text).casefold()


def _without_places(text: str, places: Sequence[str]) -> str:
    """Return plain text without the names of places, or of their parts.

    A place's parts are what its commas separate, so "Round Rock, TX" takes
    "Round Rock" out of the text too. A name is taken out where the text has
    it in the same case, if the prompt has it so anywhere, so "Hull" leaves
    "convex hull".
    """
    text = original = _plain(text)
    names = set()
    for place in places:
        place = _plain(place)
        names.add(place.strip(" .,;:"))
        names.update(part.strip(" .,;:") for part in place.split(","))
    for name in sorted(filter(None, names), key=len, reverse=True):
        pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
        if not re.search(pattern, original):
            pattern = rf"(?i){pattern}"
        text = re.sub(pattern, " ", text)
    return text


def _named(prompt: str, table, places: Sequence[str] = ()) -> set:
    """Return the keys of ``table`` the prompt names by any of their names.

    A name counts as whole words, alone or plural, so "lam" counts in "a LAM
    mesh" and "circles" in "two circles", but not "lam" in "Alabama". Names
    of ``places`` do not count, so "Round Rock" names no circle.
    """
    text = _words(_without_places(prompt, places))
    return {
        key
        for key, names in table.items()
        if any(
            re.search(rf"\b{re.escape(_words(name))}(?:s|es)?\b", text)
            for name in names
        )
    }


def methods_named(prompt: str, places: Sequence[str] = ()) -> set:
    """Return the methods a prompt names, such as "limited area".

    Words of ``places`` do not count.
    """
    return _named(prompt, METHODS, places)


def shapes_named(prompt: str, places: Sequence[str] = ()) -> set:
    """Return the shapes a prompt names, such as "oval".

    Words of ``places`` do not count.
    """
    return _named(prompt, SHAPES, places)


def method_choices(
    answer: MeshPromptResponse, prompt: Optional[str] = None
) -> List[Tuple[Optional[str], Optional[str]]]:
    """Return the methods and shapes to try to make a mesh with, in order.

    A global mesh is made as ``(None, None)``. A regional mesh is made as the
    prompt asks: with the method it names, as the shape it names, or a shape
    ``MADE_AS`` makes it as. A circle, an ellipse, a polygon and a channel are
    cut with ``create_region``. A region of no method or shape is a
    ``project_hexes`` rectangle. ``FALLBACKS`` come after, for a region the
    first cannot be made as, so a region ``project_hexes`` cannot make is cut
    with ``create_region``, unless the prompt asks for ``project_hexes``.

    The answer's method and shape count only if the prompt names them, so the
    model's own guess never chooses one, except that a channel needs no word
    for it. Without a prompt, the answer's method and shape count as asked for.

    Raises
    ------
    ValueError
        If nothing can be made as asked for, such as a circle made with
        ``project_hexes``. The message says what to ask for instead.
    """
    if prompt is None:
        asked_method, asked_shape = answer.method, answer.shape
    else:
        places = [*answer.region_names, *answer.exclude_names]
        named_methods = methods_named(prompt, places)
        asked_method = answer.method if answer.method in named_methods else None
        asked_shape = (
            answer.shape if answer.shape in shapes_named(prompt, places) else None
        )
        # A channel is a band of latitude, which needs no word for it
        if answer.shape == "channel":
            asked_shape = "channel"
    if answer.exclude_names and (answer.is_global or answer.shape == "channel"):
        mesh = "A global mesh" if answer.is_global else "A channel"
        raise ValueError(
            f"{mesh} goes around the whole globe, so it cannot leave out "
            f"{', '.join(answer.exclude_names)}. Name the places the mesh covers "
            "instead."
        )
    if answer.is_global:
        if asked_shape or asked_method:
            raise ValueError(
                "A shape or method is for a regional mesh, so name the places it covers"
            )
        return [(None, None)]

    method = asked_method or (
        "create_region" if asked_shape in CUT_SHAPES else "project_hexes"
    )
    shape = asked_shape or ("rectangle" if method == "project_hexes" else "polygon")
    choices = []
    for candidate in [(method, shape), *FALLBACKS]:
        candidate_method, candidate_shape = candidate
        if (
            candidate in choices
            or (candidate_method == "project_hexes" and candidate_shape != "rectangle")
            or (asked_method and candidate_method != asked_method)
            or (
                asked_shape
                and candidate_shape not in MADE_AS.get(asked_shape, (asked_shape,))
            )
        ):
            continue
        choices.append(candidate)
    if not choices:
        # project_hexes, asked for, with a shape only create_region cuts
        raise ValueError(
            f"project_hexes makes only rectangles, not a {asked_shape}. Ask for a "
            "rectangle, or for create_region."
        )
    return choices


def mesh_request(
    answer: MeshPromptResponse,
    data_dir,
    buffer_km: float,
    nominatim_contact: Optional[str] = None,
    cache_dir=None,
    prompt: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, str]]]:
    """Return the mesh request an answer describes, and the fallback it took.

    The request is as ``generate_mesh`` takes it. The places are looked up in
    ``data_dir``, and Nominatim with a contact, and the region is fitted to
    the first of ``method_choices()`` for the ``prompt`` it fits, with a
    margin of ``buffer_km``.

    The fallback is None unless the region was to be a ``project_hexes``
    rectangle, which it does not fit, and is cut with ``create_region``
    instead. Then it is ``{"from": "project_hexes rectangle", "to":
    "create_region <shape>", "reason": why the rectangle does not fit}``.

    Raises
    ------
    ValueError
        If nothing can be made as the prompt asks, the places are not found,
        the region fits none of the shapes it could be made as, or it is too
        small for its cells.
    """
    from chiltepin.agents.mpas._geo_lookup import lookup_region
    from chiltepin.agents.mpas._region_shapes import (
        RegionTooLarge,
        RegionTooSmall,
        regional_config,
    )

    choices = method_choices(answer, prompt)
    config: Dict[str, Any] = {"resolution": answer.resolution, "name": answer.name}
    ((method, shape), *_) = choices
    if method is None:
        return config, None
    if shape == "channel":
        block = {"upper_lat": answer.upper_lat, "lower_lat": answer.lower_lat}
        config["regional"] = {"create_region": {"channel": block}}
        return config, None
    region = lookup_region(
        answer.region_names,
        data_dir,
        exclude_names=answer.exclude_names,
        nominatim_contact=nominatim_contact,
        cache_dir=cache_dir,
    )
    resolution_km = float(answer.resolution[:-2])
    # The first choice the region fits. A region too small for its cells as
    # one shape can be large enough as another, so every choice is tried.
    errors = []
    for method, shape in choices:
        try:
            config["regional"] = regional_config(
                region, method, shape, resolution_km, buffer_km
            )
        except (RegionTooLarge, RegionTooSmall) as e:
            errors.append(e)
            continue
        fallback = None
        if method == "create_region" and choices[0][0] == "project_hexes":
            fallback = {
                "from": " ".join(choices[0]),
                "to": f"{method} {shape}",
                "reason": getattr(errors[0], "reason", str(errors[0])),
            }
        return config, fallback
    raise _no_fit(errors, choices)


def _no_fit(errors, choices):
    """Return the error for a region that fits none of the ways it was tried.

    It gives each way's reason, the ways of one reason together, and of the
    ways the reasons suggest, those not tried, which a prompt can ask for.
    """
    from chiltepin.agents.mpas._region_shapes import ways_named

    ways: Dict[str, List[str]] = {}
    suggested: List[Tuple[str, Optional[str]]] = []
    for (method, shape), error in zip(choices, errors):
        reason = getattr(error, "reason", str(error))
        ways.setdefault(reason, []).append(f"{method} {shape}")
        for way in getattr(error, "suggest", ()):
            if way not in suggested:
                suggested.append(way)
    if len(errors) == 1:
        message = next(iter(ways))
    else:
        message = "The region fits none of the ways it could be made. " + " ".join(
            f"As a {' or '.join(names)}: {reason}" for reason, names in ways.items()
        )
    untried = [
        (method, shape)
        for method, shape in suggested
        if not any(
            method == tried and shape in (None, tried_shape)
            for tried, tried_shape in choices
        )
    ]
    if untried:
        # The prompt asks for another way
        message += f" Ask for {ways_named(untried)} instead."
    return type(errors[0])(message)
