# SPDX-License-Identifier: Apache-2.0
"""Ask an LLM what mesh a prompt describes.

The model answers in the fields of ``MeshPromptResponse``: a resolution, a
name, the places the mesh covers, and optionally a shape, a method, the
latitudes of a channel, and refinements, regions of finer cells, each with its
places and the refinement it is inside, if any. instructor makes it answer with a tool call, and its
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
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from chiltepin.agents import _llm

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
        "cut from",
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

# As the shared LLM module tries them
FILTER_ATTEMPTS = _llm.FILTER_ATTEMPTS
VALIDATION_RETRIES = _llm.VALIDATION_RETRIES
redact = _llm.redact


# A resolution a prompt leaves out is the first of these times its coarsest
# child's that its region is wide enough for, and the background's the first
# times its coarsest region's: the ratio of MPAS's own variable-resolution
# meshes, such as 60-15 km, or for a small region, 3
REFINEMENT_RATIOS = (4.0, 3.0)

# The resolution of a mesh without refinements whose prompt gives none
DEFAULT_RESOLUTION = "60km"

TRANSITION_PROFILES = {
    "linear": ("linear", "straight", "constant"),
    "smoothstep": ("smoothstep", "smooth step", "smooth", "s curve", "sigmoid"),
}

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


def normalize_method(value: str | None) -> str | None:
    """Return the method a name stands for, such as "limited area"."""
    if value is None or not str(value).strip():
        return None
    return _lookup(str(value), METHODS, "method")


def normalize_shape(value: str | None) -> str | None:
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


def normalize_optional_resolution(value: Any) -> str | None:
    """Return a resolution as ``normalize_resolution()`` does, or None for none."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, str) and value.strip().casefold() in ("null", "none"):
        return None
    return normalize_resolution(value)


def normalize_profile(value: Any) -> str | None:
    """Return the transition profile a name stands for, such as "smooth"."""
    if value is None or str(value).strip().casefold() in ("", "null", "none"):
        return None
    return _lookup(str(value), TRANSITION_PROFILES, "transition profile")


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


def _listed(value: Any) -> list[Any]:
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


def _names(values: Any) -> list[str]:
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


class RefinementAnswer(BaseModel):
    """A region of finer cells a prompt asks for."""

    resolution: str | None = Field(
        default=None, description="Its resolution in km, such as '3km', or null"
    )
    region_names: list[str] = Field(
        default_factory=list, description="Names of the places it covers"
    )
    exclude_names: list[str] = Field(
        default_factory=list, description="Names of places to leave out of it"
    )
    shape: str | None = Field(
        default=None,
        description="'circle', 'ellipse', 'polygon' or 'rectangle' if the user "
        "names a shape for it, 'channel' for a band of latitude, or null",
    )
    inside: int | None = Field(
        default=None,
        description="The number of the refinement it is inside, counting from 0 "
        "in this list, or null if it is inside no other refinement",
    )
    upper_lat: float | None = Field(
        default=None,
        description="For a channel only: its northern latitude in degrees",
    )
    lower_lat: float | None = Field(
        default=None,
        description="For a channel only: its southern latitude in degrees",
    )

    @field_validator("resolution", mode="before")
    @classmethod
    def check_resolution(cls, value: Any) -> str | None:
        return normalize_optional_resolution(value)

    @field_validator("upper_lat", "lower_lat")
    @classmethod
    def check_latitude(cls, value: float | None) -> float | None:
        if value is not None and not -90 <= value <= 90:
            raise ValueError(f"A latitude must be from -90 to 90, got {value}")
        return value

    @model_validator(mode="after")
    def check_band(self) -> "RefinementAnswer":
        if self.shape != "channel":
            # Latitudes only describe a band
            self.upper_lat = self.lower_lat = None
            return self
        # A band goes around the globe, so it covers no named places
        self.region_names, self.exclude_names = [], []
        if (self.upper_lat is None) != (self.lower_lat is None):
            raise ValueError("A channel refinement needs both upper_lat and lower_lat")
        if self.upper_lat is not None:
            if self.upper_lat == self.lower_lat:
                raise ValueError(
                    "A channel refinement's upper_lat and lower_lat must differ"
                )
            if self.upper_lat < self.lower_lat:
                self.upper_lat, self.lower_lat = self.lower_lat, self.upper_lat
        return self

    @field_validator("region_names", "exclude_names", mode="before")
    @classmethod
    def check_names(cls, value: Any) -> list[str]:
        return _names(value)

    @field_validator("shape", mode="before")
    @classmethod
    def check_shape(cls, value: Any) -> str | None:
        return normalize_shape(value)

    @field_validator("inside", mode="before")
    @classmethod
    def check_inside(cls, value: Any) -> int | None:
        # Small models write null as a word, or a number as text
        if value is None or (
            isinstance(value, str) and value.strip().casefold() in ("", "null", "none")
        ):
            return None
        if isinstance(value, bool):
            raise ValueError(f"inside must be a refinement's number, got {value!r}")
        try:
            number = int(str(value).strip())
        except ValueError:
            raise ValueError(
                f"inside must be a refinement's number, got {value!r}"
            ) from None
        if number < 0:
            raise ValueError(f"inside must be 0 or more, got {number}")
        return number


class MeshPromptResponse(BaseModel):
    """The mesh a prompt describes."""

    resolution: str | None = Field(
        default=None,
        description="Mesh resolution in km, such as '15km', or null if the user "
        "gives none",
    )
    background_resolution: str | None = Field(
        default=None,
        description="For a limited area mesh with refinements only: the "
        "resolution of the global mesh it is cut from, if the user gives one, "
        "or null",
    )
    refinements: list[RefinementAnswer] = Field(
        default_factory=list,
        description="Regions of finer cells, if the user asks for any. Otherwise "
        "empty.",
    )
    transition_profile: str | None = Field(
        default=None,
        description="'linear' or 'smoothstep' if the user names how refinements' "
        "cells change size, or null",
    )
    transition_scale: float | None = Field(
        default=None,
        description="How many times wider than usual refinements' transitions "
        "are, if the user asks, or null",
    )
    name: str = Field(description="Short mesh name, such as 'japan_15km'")
    method: str | None = Field(
        default=None,
        description=(
            "'project_hexes' or 'create_region' if the user names a method, or null"
        ),
    )
    shape: str | None = Field(
        default=None,
        description=(
            "'rectangle', 'circle', 'ellipse', 'polygon' or 'channel' if the user "
            "names a shape, or null"
        ),
    )
    region_names: list[str] = Field(
        default_factory=list,
        description="Names of the places the mesh covers. Empty for a global mesh.",
    )
    exclude_names: list[str] = Field(
        default_factory=list, description="Names of places to leave out"
    )
    upper_lat: float | None = Field(
        default=None, description="Northern latitude of a channel, in degrees"
    )
    lower_lat: float | None = Field(
        default=None, description="Southern latitude of a channel, in degrees"
    )

    @field_validator("resolution", "background_resolution", mode="before")
    @classmethod
    def check_resolution(cls, value: Any) -> str | None:
        return normalize_optional_resolution(value)

    @field_validator("transition_profile", mode="before")
    @classmethod
    def check_profile(cls, value: Any) -> str | None:
        return normalize_profile(value)

    @field_validator("transition_scale")
    @classmethod
    def check_scale(cls, value: float | None) -> float | None:
        if value is not None and not (math.isfinite(value) and value > 0):
            raise ValueError(f"transition_scale must be greater than 0, got {value}")
        return value

    @field_validator("name", mode="before")
    @classmethod
    def check_name(cls, value: Any) -> str:
        return normalize_name(value)

    @field_validator("method", mode="before")
    @classmethod
    def check_method(cls, value: Any) -> str | None:
        return normalize_method(value)

    @field_validator("shape", mode="before")
    @classmethod
    def check_shape(cls, value: Any) -> str | None:
        return normalize_shape(value)

    @field_validator("region_names", "exclude_names", mode="before")
    @classmethod
    def check_names(cls, value: Any) -> list[str]:
        return _names(value)

    @field_validator("region_names")
    @classmethod
    def check_whole_globe(cls, value: list[str]) -> list[str]:
        # Small models name the globe as a place, for a global mesh
        return [name for name in value if _words(name) not in WHOLE_GLOBE]

    @field_validator("upper_lat", "lower_lat")
    @classmethod
    def check_latitude(cls, value: float | None) -> float | None:
        if value is not None and not -90 <= value <= 90:
            raise ValueError(f"A latitude must be from -90 to 90, got {value}")
        return value

    @model_validator(mode="after")
    def check_refinements(self) -> "MeshPromptResponse":
        for number, refinement in enumerate(self.refinements):
            # A refinement inside itself, as small models write one inside the
            # mesh, is inside no other
            if refinement.inside == number:
                refinement.inside = None
            # A band covers latitudes, not places, and one without them is
            # fitted around the refinements inside it
            if refinement.shape == "channel":
                if refinement.upper_lat is None and not any(
                    other.inside == number for other in self.refinements
                ):
                    raise ValueError(
                        f"refinement {number} is a channel, which needs upper_lat "
                        "and lower_lat, or refinements inside it"
                    )
            elif not refinement.region_names:
                raise ValueError(
                    f"refinement {number} needs the names of the places it covers"
                )
            if refinement.inside is not None and refinement.inside >= number:
                raise ValueError(
                    f"refinement {number} has inside {refinement.inside}, but "
                    "inside must be the number of an earlier refinement in the "
                    "list, counting from 0, that this one is within, or null if "
                    "it is within none"
                )
        return self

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
        "asks for, and regions of finer cells, called refinements.\n"
        "- resolution: the resolution the user asks for, such as '15km', of the "
        "whole mesh, or for a mesh with refinements, of the mesh outside them: "
        "the global background, or the limited area. If they give none, null.\n"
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
        "- refinements: only if the user asks for finer cells over some places, "
        "such as '3 km over Colorado inside 15 km over the US in a 60 km "
        "globe'. Otherwise empty. One entry for each region of finer cells, in "
        "the order outer regions first, each with its resolution (null if the "
        "user gives none), its region_names (and exclude_names) as above, its "
        "shape only if the user names one, or 'channel' for a band of latitude "
        "such as the tropics, with its upper_lat and lower_lat in degrees and no "
        "region_names, and inside: the number of the refinement it is inside, "
        "counting from 0, or null. A band can hold other refinements, and can be "
        "inside only another band. For the example: "
        "[{resolution: '15km', region_names: ['Contiguous United States'], "
        "inside: null}, {resolution: '3km', region_names: ['Colorado'], inside: "
        "0}], with resolution '60km' and empty region_names, since the mesh is "
        "global. For a limited area mesh with refinements, region_names and "
        "resolution are of the limited area itself, and the refinements are "
        "inside it.\n"
        "- background_resolution: for a limited area mesh with refinements only, "
        "the resolution of the global mesh it is cut from, if the user gives "
        "one. Otherwise null.\n"
        "- transition_profile and transition_scale: only if the user says how "
        "the cells change size around refinements: 'linear' or 'smoothstep', "
        "and how many times wider than usual the change is. Otherwise null.\n"
    )


class UnfitAnswer(ValueError):
    """An answer whose refinements break the rules of nesting.

    Such as a band inside a refinement that is not a band, or refinements
    nested too deep. The model can fix these by answering otherwise, so it is
    told why and asked once more.
    """


# How the model is asked to answer again when its refinements break the rules
# of nesting
RULES_FIX = (
    "with refinements that follow that rule, and the places and resolutions "
    "the user asked for. A refinement over the whole world, or over every "
    "continent, is the global mesh itself, so leave it out, and put what it "
    "holds directly in the mesh"
)


# How the model is asked to answer again when refinements cannot be made
# together, as when a place inside another was not put inside its refinement
NESTING_FIX = (
    "with each refinement over places inside another refinement's places "
    "inside that refinement, by setting its inside to that refinement's number. "
    "Use the same place names as before. If no place is inside another, give "
    "the same answer, as the user asked for it"
)


def places_left_out(
    earlier: MeshPromptResponse, mesh_config: dict[str, Any], lookup
) -> list[str]:
    """Return the places of an earlier answer a request no longer refines.

    The places are those of the earlier answer's refinements, and of its
    limited area, looked up with ``lookup(names, exclude_names)`` as
    ``refined_request()`` does, so a place written another way is the same
    place. One is still refined if every point of its outline is in one of
    the request's refinements, at the resolution the earlier answer gave it or
    finer, if it gave one. A band's points are a grid over it, and a band
    without latitudes is held by what is inside it. Each is its names, or a
    band's latitudes, with the resolution if the answer gave it.
    """
    import numpy as np

    from chiltepin.agents.mpas import _refinement
    from chiltepin.agents.mpas._refinement import _signed_distances, snapped_km
    from chiltepin.agents.mpas._region_shapes import _points

    regions: list[tuple[str, dict[str, Any], float]] = []

    def collect(blocks) -> None:
        for block in blocks:
            ((shape, value),) = (
                (key, value)
                for key, value in block.items()
                if key not in ("resolution", "refinements")
            )
            regions.append((shape, value, snapped_km(_km(block["resolution"]))[0]))
            collect(block.get("refinements", ()))

    collect(mesh_config.get("refinements", ()))

    def band_points(lower: float, upper: float):
        """Return points over a band, half a degree apart in latitude."""
        lat = np.linspace(lower, upper, max(2, math.ceil((upper - lower) * 2) + 1))
        lon = np.arange(-180.0, 180.0, 2.0)
        lat, lon = np.radians(np.meshgrid(lat, lon, indexing="ij"))
        return np.stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)),
            axis=-1,
        ).reshape(-1, 3)

    # Each place's name, the points to check, and its resolution, if given
    places = []
    for entry in earlier.refinements:
        if entry.shape != "channel":
            outline = (entry.region_names, entry.exclude_names)
            places.append((", ".join(entry.region_names), outline, entry.resolution))
        elif entry.upper_lat is not None:
            band = (entry.lower_lat, entry.upper_lat)
            places.append((described(entry), band, entry.resolution))
    if earlier.shape == "channel":
        band = (earlier.lower_lat, earlier.upper_lat)
        name = f"the band from {_lat_text(band[0])} to {_lat_text(band[1])}"
        places.append((name, band, None))
    elif not earlier.is_global:
        outline = (earlier.region_names, earlier.exclude_names)
        places.append((", ".join(earlier.region_names), outline, None))
    left_out = []
    for place, where, resolution in places:
        finest = math.inf if resolution is None else snapped_km(_km(resolution))[0]
        fine = [(shape, value) for shape, value, km in regions if km <= finest]
        # Every point, so a part between regions, or a small island, counts
        if isinstance(where[0], list):
            points = _points(lookup(*where))
        else:
            points = band_points(*where)
        inside = np.zeros(len(points), dtype=bool)
        for shape, value in fine:
            region = {"shape": shape, "block": value}
            # Points on an edge are in, however it rounds
            distance = _signed_distances(region, points, exact=False)
            inside |= distance <= _refinement.FIT_TOLERANCE_KM
        if not inside.all():
            left_out.append(
                place if resolution is None else f"{place} at {resolution} or finer"
            )
    return left_out


def refinement_paths(answer: MeshPromptResponse) -> dict[str, int]:
    """Return the paths of an answer's refinements in its request, by number.

    A path is as checks give it, such as ``"0.1"``, in the order
    ``refined_request()`` makes them: each refinement's children in the
    answer's order, inside the limited area, ``"0"``, if the answer is one.
    """
    entries = answer.refinements
    paths: dict[str, int] = {}

    def add(prefix: str, inside: int | None) -> None:
        held = [n for n, entry in enumerate(entries) if entry.inside == inside]
        for place, number in enumerate(held):
            path = f"{prefix}{place}"
            paths[path] = number
            add(f"{path}.", number)

    add("0." if entries and not answer.is_global else "", None)
    return paths


def merge_siblings(
    answer: MeshPromptResponse,
    mesh_config: dict[str, Any],
    meeting: Sequence[dict[str, Any]],
) -> tuple[MeshPromptResponse, list[dict[str, Any]]]:
    """Return an answer with its siblings that meet, at one resolution, merged.

    ``meeting`` is the siblings whose transitions meet in the answer's
    request, ``mesh_config``, as ``_refinement.meeting_siblings()`` gives
    them. Those of one resolution, both bands or both not, become one
    refinement: its places all of theirs, or a band from the lowest of their
    latitudes to the highest, its shape theirs if they all have the same one,
    and its refinements all of theirs. Siblings one of which leaves out a
    place another covers are not merged, since the merged region would leave
    it out. Each merge is given as ``{"places", "resolution", "reason"}``, and
    none if no siblings can be merged.
    """
    from chiltepin.agents.mpas._refinement import snapped_km

    entries = list(answer.refinements)
    numbers = refinement_paths(answer)
    resolutions: dict[str, str] = {}

    def walk(blocks, prefix: str) -> None:
        for place, block in enumerate(blocks):
            resolutions[f"{prefix}{place}"] = block["resolution"]
            walk(block.get("refinements", ()), f"{prefix}{place}.")

    walk(mesh_config.get("refinements", ()), "")
    group = list(range(len(entries)))

    def root(number: int) -> int:
        while group[number] != number:
            number = group[number]
        return number

    def names_of(top: int, field: str) -> set:
        return {
            name.casefold()
            for number, entry in enumerate(entries)
            if root(number) == top
            for name in getattr(entry, field)
        }

    def excludes(one: int, other: int) -> bool:
        """Whether one group leaves out a place the other covers."""
        return bool(
            names_of(one, "exclude_names") & names_of(other, "region_names")
            or names_of(other, "exclude_names") & names_of(one, "region_names")
        )

    reasons: dict[int, list[str]] = {}
    for pair in meeting:
        first, second = pair["paths"]
        if first not in numbers or second not in numbers:
            continue
        a, b = numbers[first], numbers[second]
        same = math.isclose(
            snapped_km(_km(resolutions[first]))[0],
            snapped_km(_km(resolutions[second]))[0],
        )
        bands = (entries[a].shape == "channel") == (entries[b].shape == "channel")
        if not (same and bands):
            continue
        low, high = sorted((root(a), root(b)))
        if low != high and excludes(low, high):
            continue
        if low != high:
            group[high] = low
            reasons[low] = reasons.get(low, []) + reasons.pop(high, [])
        reasons[low].append(pair["reason"])
    members: dict[int, list[int]] = {}
    for number in range(len(entries)):
        members.setdefault(root(number), []).append(number)
    merged_groups = {key: value for key, value in members.items() if len(value) > 1}
    if not merged_groups:
        return answer, []
    labels = refinement_labels(answer)

    def named(text: str) -> str:
        for label in sorted(labels, key=len, reverse=True):
            text = text.replace(label, labels[label])
        return text[:1].upper() + text[1:]

    def places(part: RefinementAnswer) -> str:
        if part.shape == "channel":
            return described(part)
        return ", ".join(part.region_names)

    merges = []
    kept: dict[int, RefinementAnswer] = {}
    for keeper, numbers_of in merged_groups.items():
        parts = [entries[number] for number in numbers_of]
        merges.append(
            {
                "places": [places(part) for part in parts],
                "resolution": next(
                    resolutions[path]
                    for path, number in refinement_paths(answer).items()
                    if number == keeper
                ),
                "reason": ". ".join(
                    dict.fromkeys(named(reason) for reason in reasons[keeper])
                ),
            }
        )
        shapes = {part.shape for part in parts}
        fields: dict[str, Any] = {
            "resolution": next((p.resolution for p in parts if p.resolution), None),
            "inside": parts[0].inside,
            "shape": shapes.pop() if len(shapes) == 1 else None,
        }
        if parts[0].shape == "channel":
            given = [p for p in parts if p.upper_lat is not None]
            fields["shape"] = "channel"
            if given:
                fields["upper_lat"] = max(p.upper_lat for p in given)
                fields["lower_lat"] = min(p.lower_lat for p in given)
        else:
            fields["region_names"] = list(
                dict.fromkeys(n for p in parts for n in p.region_names)
            )
            fields["exclude_names"] = list(
                dict.fromkeys(n for p in parts for n in p.exclude_names)
            )
        kept[keeper] = RefinementAnswer(**fields)
    # The entries left, renumbered, each merged one where its first was
    order = [n for n in range(len(entries)) if root(n) == n]
    new_number = {n: order.index(root(n)) for n in range(len(entries))}
    refinements = []
    for number in order:
        entry = kept.get(number, entries[number])
        inside = None if entry.inside is None else new_number[entry.inside]
        refinements.append(entry.model_copy(update={"inside": inside}))
    return answer.model_copy(update={"refinements": refinements}), merges


def refinement_labels(answer: MeshPromptResponse) -> dict[str, str]:
    """Return the refinements of an answer's request, by how checks name them.

    Checks name a request's regions as ``refinements[0].refinements[1]``, and
    these say which places each covers, as ``refined_request()`` orders them.
    """
    entries = answer.refinements
    labels = {
        ".".join(f"refinements[{n}]" for n in path.split(".")): described(
            entries[number]
        )
        for path, number in refinement_paths(answer).items()
    }
    if entries and not answer.is_global:
        labels["refinements[0]"] = (
            f"the band limited area from {_lat_text(answer.lower_lat)} to "
            f"{_lat_text(answer.upper_lat)}"
            if answer.shape == "channel"
            else f"the limited area over {', '.join(answer.region_names)}"
        )
    return labels


def ask(
    prompt: str,
    model: str,
    timeout: float = 600,
    reasoning_effort: str | None = None,
    correction: tuple[MeshPromptResponse, str] | None = None,
    fix: str = "with place names that fix this",
) -> MeshPromptResponse:
    """Return the mesh the model reads in a prompt.

    As ``chiltepin.agents._llm.ask()`` asks, with the mesh's system prompt and
    answer.

    Raises
    ------
    RuntimeError
        If the model cannot be reached or gives no valid answer. The message
        holds no credentials.
    """
    return _llm.ask(
        system_prompt(),
        prompt,
        MeshPromptResponse,
        model,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
        correction=correction,
        fix=fix,
    )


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


# A limited area with refinements is a refinement too, whose core reaches this
# many of its cells past the cut, since create_region adds its boundary layers,
# 8 rows of cells, outside the cut's edge, so they have the area's resolution
CUT_BOUNDARY_ROWS = 9
# A limited area with refinements reaches at most this far from its middle
HEMISPHERE_DEGREES = 90.0
# The shapes a refinement, or a limited area holding refinements, is tried as,
# in order, when the prompt names none: the polygon wastes the least space
DEFAULT_REFINEMENT_SHAPES = ("polygon", "ellipse", "circle")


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


# Names of the whole globe, which a global mesh covers
WHOLE_GLOBE = {
    "global",
    "globe",
    "the globe",
    "world",
    "the world",
    "whole world",
    "the whole world",
    "entire world",
    "earth",
    "the earth",
    "worldwide",
}
# The continents, which a model can name for the whole globe, with Oceania's
# other name. A refinement over all of them covers every land, as a refinement
# over the world does, for a prompt that names none.
CONTINENTS = (
    ("africa",),
    ("antarctica",),
    ("asia",),
    ("europe",),
    ("north america",),
    ("south america",),
    ("oceania", "australia"),
)
# Words of a prompt that asks for the continents, or some of them
CONTINENT_WORDS = (
    "continent",
    "land",
    *(name for names in CONTINENTS for name in names),
)
# Words that ask for a global mesh
GLOBAL_WORDS = {
    "global": (
        "global",
        "globe",
        "worldwide",
        "world wide",
        "whole world",
        "entire world",
        "whole earth",
        "entire earth",
    )
}
# Words that ask for a global mesh of a band. A channel cut goes "around the
# globe", so the globe alone does not.
BAND_GLOBAL_WORDS = {
    "global": tuple(word for word in GLOBAL_WORDS["global"] if word != "globe")
    + ("whole globe", "entire globe")
}


def as_meant(answer: MeshPromptResponse, prompt: str | None) -> MeshPromptResponse:
    """Return an answer as a prompt for a global mesh means it.

    Small models answer "a global mesh with 15 km over the US and 3 km over
    Colorado" with the US as the mesh's places, which would make a limited
    area of it. When the prompt asks for a global mesh, names no method, and
    gives no global mesh to cut from, the answer's places are its outermost
    refinement instead, at its resolution and shape, holding its other
    refinements, as a limited area's places hold them. If that resolution is
    not coarser than theirs, it is theirs, as for "a global mesh with a 3 km
    circle over Colorado" answered with 3 km over the US, and the places are
    left out. A global mesh's resolution not coarser than its top-level
    refinements', as small models give one of theirs for it, is left out, so
    the background is inferred. A band the answer makes the mesh, for "a
    global 240 km mesh with 30 km over the tropics", is a band refinement of a
    global mesh, at the answer's background resolution, or the finer of the
    two if it gives them the wrong way around. A global mesh's refinement over
    only the whole globe, or every continent, for a prompt that names none, is
    the mesh itself, as ``_without_whole_globe()`` leaves it out. Other answers
    are as they are.
    """
    if prompt is not None and answer.shape == "channel":
        places = [
            name
            for e in answer.refinements
            for name in (*e.region_names, *e.exclude_names)
        ]
        if _named(prompt, BAND_GLOBAL_WORDS, places) and not methods_named(
            prompt, places
        ):
            fine, coarse = answer.resolution, answer.background_resolution
            if fine and coarse and _km(fine) > _km(coarse):
                fine, coarse = coarse, fine
            band = RefinementAnswer(
                resolution=fine,
                shape="channel",
                upper_lat=answer.upper_lat,
                lower_lat=answer.lower_lat,
            )
            held = [
                entry.model_copy(
                    update={"inside": 0 if entry.inside is None else entry.inside + 1}
                )
                for entry in answer.refinements
            ]
            return as_meant(
                answer.model_copy(
                    update={
                        "resolution": coarse,
                        "background_resolution": None,
                        "shape": None,
                        "upper_lat": None,
                        "lower_lat": None,
                        "method": None,
                        "refinements": [band, *held],
                    }
                ),
                None,
            )
    if answer.is_global:
        answer = _without_whole_globe(answer, prompt)
    if answer.is_global and answer.resolution and answer.background_resolution is None:
        tops = [
            _km(e.resolution)
            for e in answer.refinements
            if e.inside is None and e.resolution
        ]
        if tops and _km(answer.resolution) <= max(tops):
            return answer.model_copy(update={"resolution": None})
    if (
        prompt is None
        or answer.is_global
        or not answer.refinements
        or answer.background_resolution is not None
    ):
        return answer
    places = [*answer.region_names, *answer.exclude_names] + [
        name for e in answer.refinements for name in (*e.region_names, *e.exclude_names)
    ]
    if not _named(prompt, GLOBAL_WORDS, places) or methods_named(prompt, places):
        return answer
    held_km = [_km(e.resolution) for e in answer.refinements if e.resolution]
    if answer.resolution and held_km and _km(answer.resolution) <= min(held_km):
        # The mesh's places and resolution are its refinements'
        return answer.model_copy(
            update={
                "resolution": None,
                "region_names": [],
                "exclude_names": [],
                "shape": None,
                "method": None,
                "refinements": [
                    entry.model_copy(update={"shape": entry.shape or answer.shape})
                    for entry in answer.refinements
                ],
            }
        )
    outer = RefinementAnswer(
        resolution=answer.resolution,
        region_names=answer.region_names,
        exclude_names=answer.exclude_names,
        shape=answer.shape,
    )
    held = [
        entry.model_copy(
            update={"inside": 0 if entry.inside is None else entry.inside + 1}
        )
        for entry in answer.refinements
    ]
    return answer.model_copy(
        update={
            "resolution": None,
            "region_names": [],
            "exclude_names": [],
            "shape": None,
            "method": None,
            "refinements": [outer, *held],
        }
    )


def _without_whole_globe(
    answer: MeshPromptResponse, prompt: str | None = None
) -> MeshPromptResponse:
    """Return a global mesh's answer without refinements over the whole globe.

    Small models answer "a global 240 km mesh with 30 km over the tropics" with
    a refinement over the world holding the band, or over every continent. A
    refinement whose only places are the whole globe is the mesh itself, and
    so is one whose places are every continent, for a prompt that names no
    continent, or land, so they are left out, the refinements inside them are
    inside what held them, and their resolution is the mesh's, if the answer
    gives the mesh none. A prompt that asks for every continent, or land, means
    a refinement over them.

    Parameters
    ----------
    answer : MeshPromptResponse
        The answer for a global mesh
    prompt : str, optional
        The prompt, which a refinement over every continent is left out for
        only if it names no continent, or land. Without one, it is kept.

    Returns
    -------
    MeshPromptResponse
        The answer, without those refinements
    """
    entries = answer.refinements
    text = None if prompt is None else _words(prompt)
    continents_meant = text is None or any(
        re.search(rf"\b{re.escape(word)}", text) for word in CONTINENT_WORDS
    )

    def every_continent(names: Sequence[str]) -> bool:
        named = {_words(name) for name in names}
        return all(named & set(aliases) for aliases in CONTINENTS) and named <= {
            name for aliases in CONTINENTS for name in aliases
        }

    def whole_globe(entry: RefinementAnswer) -> bool:
        return (
            entry.shape != "channel"
            and bool(entry.region_names)
            and not entry.exclude_names
            and (
                all(_words(name) in WHOLE_GLOBE for name in entry.region_names)
                or (not continents_meant and every_continent(entry.region_names))
            )
        )

    dropped = [i for i, entry in enumerate(entries) if whole_globe(entry)]
    if not dropped:
        return answer

    def holder(index: int | None) -> int | None:
        # The nearest refinement holding it that is kept, as numbered once the
        # others are left out
        while index is not None and index in dropped:
            index = entries[index].inside
        return None if index is None else index - sum(i < index for i in dropped)

    resolution = answer.resolution
    if resolution is None:
        resolution = next(
            (entries[i].resolution for i in dropped if entries[i].inside is None),
            None,
        )
    kept = [
        entry.model_copy(update={"inside": holder(entry.inside)})
        for i, entry in enumerate(entries)
        if i not in dropped
    ]
    return answer.model_copy(update={"resolution": resolution, "refinements": kept})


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
    answer: MeshPromptResponse, prompt: str | None = None
) -> list[tuple[str | None, str | None]]:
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
    nominatim_contact: str | None = None,
    cache_dir=None,
    prompt: str | None = None,
) -> tuple[dict[str, Any], dict[str, str] | None]:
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

    answer = as_meant(answer, prompt)
    if answer.refinements:
        return (
            refined_request(
                answer,
                lambda names, exclude: lookup_region(
                    names,
                    data_dir,
                    exclude_names=exclude,
                    nominatim_contact=nominatim_contact,
                    cache_dir=cache_dir,
                ),
                buffer_km,
                prompt,
            ),
            None,
        )
    choices = method_choices(answer, prompt)
    resolution = answer.resolution or DEFAULT_RESOLUTION
    config: dict[str, Any] = {"resolution": resolution, "name": answer.name}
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
    resolution_km = float(resolution[:-2])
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


def _km(resolution: str) -> float:
    return float(resolution[:-2])


def refined_request(
    answer: MeshPromptResponse, lookup, buffer_km: float, prompt: str | None
) -> dict[str, Any]:
    """Return the request of a prompt with refinements.

    ``lookup(names, exclude_names)`` returns a region's outline. A refinement
    is fitted to its places and to each of its children grown by the child's
    transition, so every child, with its transition, is inside its parent's
    core. Its shape is the one the prompt names, or the first of
    ``DEFAULT_REFINEMENT_SHAPES`` it fits, and a shape on a global mesh is its
    top-level refinements'. A resolution the prompt leaves out is the first of
    ``REFINEMENT_RATIOS`` times its coarsest child's that is finer than the
    resolution it is in, if given, and that its region is
    ``_refinement.MIN_CELLS_ACROSS`` cells across at. The background's is the
    first ratio times its coarsest region's. A limited area is a refinement
    at its resolution holding the others, cut with ``create_region``, whose
    core reaches ``CUT_BOUNDARY_ROWS`` of its cells past the cut.

    Raises
    ------
    ValueError
        If the mesh cannot be made as asked: refinements with project_hexes,
        or in a latitude band, a method on a global mesh, nesting too deep, a
        refinement without a resolution that cannot be inferred, or places
        that fit no shape.
    """
    import numpy as np

    from chiltepin.agents.mpas import _global_mesh, _refinement
    from chiltepin.agents.mpas._region_shapes import (
        MARGIN_DIRECTIONS,
        RegionTooLarge,
        _points,
        _with_margin,
        margin_km,
        refinement_shape,
        regional_config,
    )

    entries = answer.refinements
    places = [*answer.region_names, *answer.exclude_names] + [
        name for e in entries for name in (*e.region_names, *e.exclude_names)
    ]
    named = None if prompt is None else shapes_named(prompt, places)
    regional = not answer.is_global
    if answer.exclude_names and answer.is_global:
        raise ValueError(
            f"A global mesh goes around the whole globe, so it cannot leave out "
            f"{', '.join(answer.exclude_names)}. Name the places a refinement "
            "covers instead."
        )
    # A band can be inside only another band, which a limited area is if it
    # is a channel
    for entry in entries:
        holder = None if entry.inside is None else entries[entry.inside]
        if entry.shape == "channel" and (
            (holder is not None and holder.shape != "channel")
            or (holder is None and regional and answer.shape != "channel")
        ):
            around = (
                described(holder)
                if holder is not None
                else f"the limited area over {', '.join(answer.region_names)}"
            )
            raise UnfitAnswer(
                f"{_first_up(described(entry))} is inside {around}, and a band can be inside "
                "only another band. Ask for a band around it too."
            )
    method = answer.method
    if prompt is not None and method not in methods_named(prompt, places):
        method = None
    if method == "project_hexes":
        raise ValueError(
            "project_hexes makes only uniform meshes, so a mesh with refinements "
            "is cut from a refined global mesh with create_region. Ask for a "
            "limited area mesh instead."
        )
    if not regional and method:
        raise ValueError(
            "A method is for a regional mesh, so name the places it covers"
        )
    profile = answer.transition_profile or "linear"
    scale = 1.0 if answer.transition_scale is None else answer.transition_scale
    children: dict[int | None, list[int]] = {None: []}
    for number, entry in enumerate(entries):
        children[number] = []
    for number, entry in enumerate(entries):
        children[entry.inside].append(number)
    asked = {number: entry.shape for number, entry in enumerate(entries)}
    if not regional and answer.shape is not None:
        # A shape on a global mesh is its refinements', as for "a global mesh
        # with a 3 km circle over Colorado", where a model can misplace it
        for number in children[None]:
            asked[number] = asked[number] or answer.shape

    # A limited area is a level of its own, around the others
    deepest = _refinement.MAX_DEPTH - (1 if regional else 0)
    for number, entry in enumerate(entries):
        depth, inside = 1, entry.inside
        while inside is not None:
            depth, inside = depth + 1, entries[inside].inside
        if depth > deepest:
            where = " in a limited area, which is a level itself" if regional else ""
            raise UnfitAnswer(
                f"Refinements can be nested at most {deepest} levels deep{where}, "
                f"and the one over {', '.join(entry.region_names)} is {depth}"
            )

    # A resolution is what it is made at, at its icosahedral division, and
    # how the request writes it: as the prompt gives it, or for one inferred,
    # to 0.01 km, which is snapped to the same division when it is made
    Resolution = tuple[float, str]
    # What a global mesh can be made at, as generate_mesh checks it. A region
    # coarser than that is coarser than its background.
    coarsest_made = _global_mesh.DIVISION_FACTOR / (_global_mesh.MIN_DIVISION - 0.5)
    finest_made = _global_mesh.DIVISION_FACTOR / (_global_mesh.MAX_DIVISION + 0.5)

    def made(text: str) -> Resolution:
        return _refinement.snapped_km(_km(text))[0], text

    def given_res(text: str, what: str) -> Resolution:
        """Return a resolution the prompt gives, if a mesh can have it."""
        if _km(text) > coarsest_made:
            raise ValueError(
                f"{what} is {text}, coarser than the {coarsest_made:.0f}km a "
                "global mesh can be made at"
            )
        return made(text)

    def inferred(km: float, finest: float = 0.0) -> Resolution | None:
        """Return the resolution inferred as ``km``, or None if it cannot be."""
        rounded = round(km, 2)
        if not (0 < rounded <= coarsest_made and rounded >= finest):
            return None
        return made(normalize_resolution(rounded))

    explicit = {
        number: given_res(
            entry.resolution, f"The refinement over {', '.join(entry.region_names)}"
        )
        for number, entry in enumerate(entries)
        if entry.resolution is not None
    }
    given_area: Resolution | None = None
    given = answer.background_resolution
    if regional and answer.resolution:
        given_area = given_res(
            answer.resolution,
            f"The limited area over {', '.join(answer.region_names)}",
        )
    elif not regional:
        # A global mesh's resolution is its background's
        given = answer.resolution or given
    given_background = given_res(given, "The background") if given else None
    # What a region at the top must be finer than, if the prompt gives it
    top_bound = given_area if regional and given_area else given_background

    def bound_of(number: int) -> Resolution | None:
        """Return the resolution a refinement's must be finer than, if given."""
        inside = entries[number].inside
        while inside is not None:
            if inside in explicit:
                return explicit[inside]
            inside = entries[inside].inside
        return top_bound

    def options(coarsest: Resolution, bound: Resolution | None) -> list[Resolution]:
        """Return the resolutions a region left without one may have."""
        found: dict[float, Resolution] = {}
        for ratio in REFINEMENT_RATIOS:
            option = inferred(ratio * coarsest[0])
            if option is not None and option[0] > coarsest[0]:
                if bound is None or option[0] < bound[0]:
                    found.setdefault(option[0], option)
        return list(found.values())

    def background_of(coarsest: Resolution) -> Resolution:
        """Return the background's resolution, if the prompt leaves it out."""
        for ratio in REFINEMENT_RATIOS:
            option = inferred(ratio * coarsest[0], finest_made)
            if option is not None:
                return option
        raise ValueError(
            f"The background needs a resolution the prompt gives: it must be "
            f"coarser than {coarsest[1]}, and from {finest_made:.2f}km to "
            f"{coarsest_made:.0f}km"
        )

    def needs(what: str, coarsest: Resolution, bound, why: str):
        """Return the error for a region whose resolution cannot be inferred."""
        within = f" and finer than {bound[1]}" if bound is not None else ""
        return ValueError(
            f"{what} needs a resolution the prompt gives: {why}. It must be "
            f"coarser than its refinements' {coarsest[1]}{within}."
        )

    def grown(shape: str, block: dict[str, Any], width: float):
        """Return points around a shape's boundary, ``width`` and more past it."""
        spacing = max(1.0, min(50.0, width / 4))
        edge = np.array(_refinement.boundary_points(shape, block, spacing))
        return _with_margin(edge, width / math.cos(math.pi / MARGIN_DIRECTIONS))

    resolution: dict[int, Resolution] = {}
    blocks: dict[int, dict[str, Any]] = {}

    def with_kids(places, kids, parent: Resolution):
        """Return a region's points, with its children grown by their transitions."""
        parts = [places]
        for child in kids:
            if resolution[child][0] >= parent[0]:
                raise ValueError(
                    f"A refinement's resolution must be finer than the one around "
                    f"it, and {described(entries[child])} is "
                    f"{resolution[child][1]}, not finer than {parent[1]}"
                )
            width = _refinement.transition_width_km(
                resolution[child][0], parent[0], scale, profile
            )
            ((shape, block),) = blocks[child].items()
            parts.append(grown(shape, block, width))
            # Its boundary leaves out a pole inside it, which a band around it
            # must reach
            parts += [
                np.array([pole])
                for pole in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0))
                if _refinement.signed_distance(shape, block, pole) <= 0
            ]
        return np.concatenate(parts)

    def shapes_of(asked: str | None) -> list[str]:
        """Return a shape the prompt names, or the shapes to try in order."""
        if asked is not None and (named is None or asked in named):
            return [asked]
        return list(DEFAULT_REFINEMENT_SHAPES)

    def band_of(lower, upper, points, margin: float) -> dict[str, Any]:
        """Return the band of the latitudes given, holding points and a margin.

        The points are those of the refinements inside it, grown by their
        transitions. An edge they move is rounded outward to hundredths of a
        degree, and one they do not is as given.
        """
        if len(points):
            lat = np.degrees(np.arcsin(np.clip(points[:, 2], -1.0, 1.0)))
            pad = math.degrees(margin / _refinement.EARTH_RADIUS_KM)
            low, high = float(lat.min()) - pad, float(lat.max()) + pad
            if lower is None or low < lower:
                lower = max(-90.0, math.floor(low * 100) / 100)
            if upper is None or high > upper:
                upper = min(90.0, math.ceil(high * 100) / 100)
        return {"channel": {"upper_lat": upper, "lower_lat": lower}}

    def fitted(points, shapes: Sequence[str], what: str, margin=None):
        """Return the first shape a region fits, or say why it fits none.

        The margin is ``margin_km()``'s, unless given.
        """
        reasons = []
        for shape in shapes:
            try:
                if margin is None:
                    margin = margin_km(points, buffer_km)
                return shape, refinement_shape(points, shape, margin)
            except RegionTooLarge as e:
                # With other shapes tried, advice to try them is left out
                reasons.append(
                    f"As {_a(shape)}: {e.reason}" if len(shapes) > 1 else str(e)
                )
        if len(shapes) == 1:
            raise ValueError(f"{what} does not fit {_a(shapes[0])}. {reasons[0]}")
        raise ValueError(f"{what} fits no shape. {' '.join(reasons)}")

    def wide_enough(block: dict[str, Any], km: float) -> bool:
        ((shape, value),) = block.items()
        return (
            _refinement.minimum_width_km(shape, value)
            >= _refinement.MIN_CELLS_ACROSS * km
        )

    # Finest first, since a region's resolution and shape follow from its
    # children's. A resolution left out is the first of its options the
    # region is wide enough for.
    for number in reversed(range(len(entries))):
        entry = entries[number]
        what = _first_up(described(entry))
        kids = children[number]
        if number in explicit:
            choices = [explicit[number]]
        elif kids:
            coarsest = max(resolution[child] for child in kids)
            bound = bound_of(number)
            choices = options(coarsest, bound)
            if not choices:
                raise needs(what, coarsest, bound, "none can be inferred")
        else:
            raise ValueError(f"{what} needs a resolution, such as '3 km over ...'")
        band = entry.shape == "channel"
        if band:
            places = np.zeros((0, 3))
        else:
            places = _points(lookup(entry.region_names, entry.exclude_names))
        for res in choices:
            points = with_kids(places, kids, res)
            if band:
                block = band_of(entry.lower_lat, entry.upper_lat, points, buffer_km)
            else:
                _, block = fitted(points, shapes_of(asked[number]), what)
            if number in explicit or wide_enough(block, res[0]):
                break
        else:
            raise needs(
                what,
                coarsest,
                bound,
                f"at {res[1]} it is under {_refinement.MIN_CELLS_ACROSS} cells across",
            )
        resolution[number], blocks[number] = res, block

    def tree(number: int) -> dict[str, Any]:
        node = {"resolution": resolution[number][1], **blocks[number]}
        if children[number]:
            node["refinements"] = [tree(child) for child in children[number]]
        return node

    tops = children[None]
    coarsest_top = max(resolution[number] for number in tops)
    refinements = [tree(number) for number in tops]
    if not regional:
        background = given_background or background_of(coarsest_top)
        config: dict[str, Any] = {"resolution": background[1], "name": answer.name}
    else:
        what = f"The limited area over {', '.join(answer.region_names)}"
        if given_area is not None:
            choices = [given_area]
        else:
            choices = options(coarsest_top, given_background)
            if not choices:
                raise needs(
                    what, coarsest_top, given_background, "none can be inferred"
                )
        band = answer.shape == "channel"
        if band:
            what = _first_up(
                f"the band limited area from {_lat_text(answer.lower_lat)} to "
                f"{_lat_text(answer.upper_lat)}"
            )
            places = np.zeros((0, 3))
            shapes = ["channel"]
        else:
            places = _points(lookup(answer.region_names, answer.exclude_names))
            shapes = shapes_of(answer.shape)

        def cut_of(points, shape: str, area: float):
            """Return the cut of a shape, and the core holding its boundary layers."""
            if shape == "channel":
                # The band, widened to hold its refinements, and its core,
                # widened by the boundary layers
                cut = band_of(answer.lower_lat, answer.upper_lat, points, buffer_km)
                rows = CUT_BOUNDARY_ROWS * area
                edges = cut["channel"]
                core = band_of(
                    edges["lower_lat"],
                    edges["upper_lat"],
                    np.array(
                        [
                            _refinement.unit(edges["upper_lat"], 0.0),
                            _refinement.unit(edges["lower_lat"], 0.0),
                        ]
                    ),
                    rows,
                )
                return {"create_region": cut}, core
            try:
                regional_block = regional_config(
                    points, "create_region", shape, area, margin_km(points, buffer_km)
                )
            except RegionTooLarge as e:
                # With other shapes tried, advice to try them is left out
                why = str(e) if len(shapes) == 1 else e.reason
                raise ValueError(f"{what} does not fit {_a(shape)}. {why}") from None
            ((cut_shape, block),) = regional_block["create_region"].items()
            # Past a hemisphere, the smallest shape around the cut's edge can
            # be the one around the far side, so the core is not fitted there
            reach = cut_reach_degrees(cut_shape, block)
            if reach > HEMISPHERE_DEGREES:
                raise PastHemisphere(
                    f"{what} does not fit {_a(shape)}: with its refinements' "
                    f"transitions, it reaches {reach:.0f} degrees from its "
                    "middle, past a hemisphere."
                )
            # The core is fitted to the cut's edge grown by the layers, and
            # the area's own points
            edge = grown(cut_shape, block, CUT_BOUNDARY_ROWS * area)
            core_points = np.concatenate((edge, points))
            return regional_block, fitted(core_points, [shape], what, 0.0)[1]

        # The first resolution and shape the area can be cut at, and why the
        # others could not be
        failures: list[tuple[Resolution, str]] = []
        far = False
        for area in choices:
            points = with_kids(places, tops, area)
            reasons = []
            for shape in shapes:
                try:
                    regional_block, core = cut_of(points, shape, area[0])
                    break
                except PastHemisphere as e:
                    far = True
                    reasons.append(str(e))
                except ValueError as e:
                    reasons.append(str(e))
            else:
                failures.append((area, " ".join(reasons)))
                continue
            if given_area is not None or wide_enough(core, area[0]):
                break
            failures.append(
                (
                    area,
                    str(
                        needs(
                            what,
                            coarsest_top,
                            given_background,
                            f"at {area[1]} it is under "
                            f"{_refinement.MIN_CELLS_ACROSS} cells across",
                        )
                    ),
                )
            )
        else:
            # Each reason once, with the resolutions it is the reason at
            at: dict[str, list[str]] = {}
            for res, why in failures:
                at.setdefault(why, []).append(res[1])
            if len(at) == 1:
                (message,) = at
            else:
                message = " ".join(
                    f"At {' and '.join(texts)}: {why}" for why, texts in at.items()
                )
            if far:
                message += (
                    " Ask for a global mesh with these refinements instead, or "
                    "for finer cells in the limited area."
                )
            raise ValueError(message)
        background = given_background or background_of(area)
        config = {
            "resolution": background[1],
            "name": answer.name,
            "regional": regional_block,
        }
        refinements = [{"resolution": area[1], **core, "refinements": refinements}]
    config["refinements"] = refinements
    if answer.transition_profile is not None:
        config["transition_profile"] = answer.transition_profile
    if answer.transition_scale is not None:
        config["transition_scale"] = answer.transition_scale
    return config


def _lat_text(lat: float) -> str:
    """Return a latitude in words, as "23.44S"."""
    return f"{abs(lat):g}{'S' if lat < 0 else 'N'}"


def described(entry: "RefinementAnswer") -> str:
    """Return how messages name a refinement of an answer."""
    if entry.shape == "channel":
        if entry.upper_lat is None:
            return "the band around its refinements"
        return (
            f"the band from {_lat_text(entry.lower_lat)} to "
            f"{_lat_text(entry.upper_lat)}"
        )
    return f"the refinement over {', '.join(entry.region_names)}"


def _first_up(text: str) -> str:
    return text[:1].upper() + text[1:]


def _a(shape: str) -> str:
    """Return a shape's name after "a" or "an", as "an ellipse"."""
    return f"an {shape}" if shape[0] in "aeiou" else f"a {shape}"


class PastHemisphere(ValueError):
    """A limited area's cut reaches past a hemisphere."""


def cut_reach_degrees(shape: str, block: dict[str, Any]) -> float:
    """Return how far a create_region cut reaches from its middle, in degrees.

    A polygon's middle is its inside point, as create_region's, a circle's or
    an ellipse's its center.
    """
    from chiltepin.agents.mpas import _refinement

    if shape == "polygon":
        middle = _refinement.unit(block["inside_lat"], block["inside_lon"])
        angle = max(
            _refinement._angle(middle, vertex)
            for vertex in _refinement._vertices(block)
        )
        return math.degrees(angle)
    reach = block["radius_km"] if shape == "circle" else block["semi_major_axis_km"]
    return math.degrees(reach / _refinement.EARTH_RADIUS_KM)


def _no_fit(errors, choices):
    """Return the error for a region that fits none of the ways it was tried.

    It gives each way's reason, the ways of one reason together, and of the
    ways the reasons suggest, those not tried, which a prompt can ask for.
    """
    from chiltepin.agents.mpas._region_shapes import ways_named

    ways: dict[str, list[str]] = {}
    suggested: list[tuple[str, str | None]] = []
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
