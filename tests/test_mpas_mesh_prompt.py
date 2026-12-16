# SPDX-License-Identifier: Apache-2.0
"""Tests of reading a mesh request from a prompt with an LLM.

litellm's completion is replaced by a fake that answers with a tool call, as a
model does, so instructor's own parsing and retries run without a model.
"""

import json
import math

import litellm
import pytest
from pydantic import ValidationError

from chiltepin.agents import _llm
from chiltepin.agents.mpas import _mesh_prompt as prompt
from chiltepin.agents.mpas._mesh_prompt import MeshPromptResponse


def response(**fields):
    """Return a valid response, with some fields changed."""
    values = {"resolution": "15km", "name": "texas", "region_names": ["Texas"]}
    return MeshPromptResponse(**{**values, **fields})


# Normalizing


@pytest.mark.parametrize(
    ("value", "method"),
    [
        ("project_hexes", "project_hexes"),
        ("Project Hexes", "project_hexes"),
        ("hex-projection", "project_hexes"),
        ("create_region", "create_region"),
        ("Limited-Area", "create_region"),
        ("MPAS limited area", "create_region"),
        ("LAM", "create_region"),
        ("cut out", "create_region"),
        (None, None),
        ("  ", None),
    ],
)
def test_normalize_method(value, method):
    assert prompt.normalize_method(value) == method


@pytest.mark.parametrize(
    ("value", "shape"),
    [
        ("Square", "rectangle"),
        ("bounding box", "rectangle"),
        ("round", "circle"),
        ("Oval", "ellipse"),
        ("convex-hull", "polygon"),
        ("latitude band", "channel"),
        (None, None),
    ],
)
def test_normalize_shape(value, shape):
    assert prompt.normalize_shape(value) == shape


@pytest.mark.parametrize("normalize", [prompt.normalize_method, prompt.normalize_shape])
def test_unknown_names_list_the_choices(normalize):
    with pytest.raises(ValueError, match="Use one of: .*, or null"):
        normalize("triangle")


@pytest.mark.parametrize(
    ("value", "resolution"),
    [
        ("15km", "15km"),
        ("15 km", "15km"),
        ("15 KM", "15km"),
        ("7.5 kilometers", "7.5km"),
        ("3 kilometre", "3km"),
        ("15", "15km"),
        (15, "15km"),
        (15.0, "15km"),
        (7.5, "7.5km"),
        ("0.25km", "0.25km"),
        (12345678, "12345678km"),
        # Written without an exponent, as the agent reads resolutions
        (1e-05, "0.00001km"),
        (2e6, "2000000km"),
        ("0.0000015 km", "0.000002km"),
    ],
)
def test_normalize_resolution(value, resolution):
    assert prompt.normalize_resolution(value) == resolution


def test_resolution_too_small_to_write():
    with pytest.raises(ValueError, match="at least 0.000001 km"):
        prompt.normalize_resolution(1e-7)


@pytest.mark.parametrize(
    "value", ["fifteen", "15 miles", "", "-5km", "0km", 0, -1, math.inf, math.nan, True]
)
def test_invalid_resolutions(value):
    with pytest.raises(ValueError, match="Resolution must be"):
        prompt.normalize_resolution(value)


@pytest.mark.parametrize(
    ("value", "name"),
    [
        ("japan_15km", "japan_15km"),
        ("Japan 15 km!", "Japan_15_km"),
        ("São Paulo", "Sao_Paulo"),
        ("../etc/passwd", "etc_passwd"),
        ("a$(touch x)b", "a_touch_x_b"),
        ("x1.2562", "x1.2562"),
    ],
)
def test_normalize_name(value, name):
    assert prompt.normalize_name(value) == name


@pytest.mark.parametrize("value", ["", "...", "!!", "中文"])
def test_name_without_letters_or_digits(value):
    with pytest.raises(ValueError, match="no letters or digits"):
        prompt.normalize_name(value)


def test_name_too_long():
    prompt.normalize_name("a" * prompt.MAX_NAME_BYTES)
    with pytest.raises(ValueError, match="at most 200"):
        prompt.normalize_name("a" * (prompt.MAX_NAME_BYTES + 1))


# The response


def test_response_normalizes_its_fields():
    answer = response(
        resolution="15 KM",
        name="Japan 15 km",
        method="Limited Area",
        shape="oval",
        region_names=["Japan", " japan ", "  South   Korea "],
        exclude_names="Russia",
    )
    assert answer.resolution == "15km"
    assert answer.name == "Japan_15_km"
    assert answer.method == "create_region"
    assert answer.shape == "ellipse"
    assert answer.region_names == ["Japan", "South Korea"]
    assert answer.exclude_names == ["Russia"]
    assert not answer.is_global


def test_global_response():
    answer = response(region_names=[], name="global")
    assert answer.is_global
    assert response(region_names=None).region_names == []


@pytest.mark.parametrize(
    ("value", "names"),
    [
        ("['Texas', 'Oklahoma']", ["Texas", "Oklahoma"]),
        ('["Texas", "Oklahoma"]', ["Texas", "Oklahoma"]),
        (["['Texas', 'Oklahoma']", "Utah"], ["Texas", "Oklahoma", "Utah"]),
        ("[Texas, Oklahoma]", ["[Texas, Oklahoma]"]),
        ("['Texas'", ["['Texas'"]),
        ("[]", []),
        ("Texas", ["Texas"]),
        ([5, "Texas"], ["5", "Texas"]),
    ],
)
def test_names_written_as_a_list_in_a_string(value, names):
    # As small models sometimes write them. Anything else stays a name.
    assert response(region_names=value).region_names == names


def test_too_many_names():
    with pytest.raises(ValidationError, match="At most 300 places"):
        response(region_names=[f"place {i}" for i in range(prompt.MAX_NAMES + 1)])


def test_channel_latitudes_are_put_in_order():
    answer = response(
        shape="channel", upper_lat=-23.4, lower_lat=23.4, exclude_names=["Africa"]
    )
    assert (answer.upper_lat, answer.lower_lat) == (23.4, -23.4)
    # A channel goes around the globe, so it covers no named places, and is
    # not a global mesh. Places it leaves out stay, to be refused.
    assert answer.region_names == []
    assert answer.exclude_names == ["Africa"]
    assert not answer.is_global


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"upper_lat": 10}, "needs both upper_lat and lower_lat"),
        ({"upper_lat": 10, "lower_lat": 10}, "must differ"),
        ({"upper_lat": 91, "lower_lat": 0}, "from -90 to 90"),
    ],
)
def test_invalid_channels(fields, message):
    with pytest.raises(ValidationError, match=message):
        response(shape="channel", **fields)


def test_latitudes_without_a_channel_are_dropped():
    answer = response(upper_lat=10, lower_lat=-10)
    assert (answer.upper_lat, answer.lower_lat) == (None, None)


def test_system_prompt_says_every_mesh_can_have_any_resolution():
    text = prompt.system_prompt()
    assert "A global or regional mesh of any shape can have any resolution" in text
    assert "only one of these resolutions" not in text
    assert "MeshPromptResponse" in text
    assert "'Europe' does not include Russia" in text
    assert "'Georgia (country)'" in text


# Credentials


def test_redact(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-api-key-123456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-abcdefgh")
    # Short values, and variables that are not credentials, stay
    monkeypatch.setenv("SOME_TOKEN", "short")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1-region")
    text = "key=bedrock-api-key-123456 openai sk-abcdefgh short us-east-1-region"
    assert prompt.redact(text) == (
        "key=<redacted> openai <redacted> short us-east-1-region"
    )


# Asking the model


def tool_call(arguments):
    """Return a litellm response calling the MeshPromptResponse tool."""
    return litellm.ModelResponse(
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "MeshPromptResponse",
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
            }
        ]
    )


@pytest.fixture
def model(monkeypatch):
    """Replace litellm's completion with a model that gives ``answers`` in turn.

    An answer is the tool call's arguments, or an exception to raise.
    """

    class Fake:
        answers = []
        calls = []
        sleeps = []

        def completion(self, **kwargs):
            self.calls.append(kwargs)
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return tool_call(answer)

    fake = Fake()
    monkeypatch.setattr(litellm, "completion", fake.completion)
    monkeypatch.setattr(_llm.time, "sleep", fake.sleeps.append)
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    return fake


def test_ask(model):
    model.answers = [
        {"resolution": "15 km", "name": "Texas", "region_names": ["Texas"]}
    ]
    answer = prompt.ask("A 15 km mesh over Texas", "bedrock/model", timeout=30)
    # instructor keeps the raw response with the answer, so compare the fields
    assert answer.model_dump() == response(name="Texas").model_dump()
    (call,) = model.calls
    assert call["model"] == "bedrock/model"
    assert call["timeout"] == 30
    # litellm turns the forced tool call into one the model chooses, for
    # models that cannot be forced
    assert call["drop_params"] is True
    assert call["tool_choice"]["function"]["name"] == "MeshPromptResponse"
    system, user = call["messages"]
    assert system == {"role": "system", "content": prompt.system_prompt()}
    assert user == {"role": "user", "content": "A 15 km mesh over Texas"}
    assert litellm.suppress_debug_info is True


def test_reasoning_effort_is_passed_only_when_given(model):
    answer = {"resolution": "15km", "name": "texas", "region_names": ["Texas"]}
    model.answers = [answer, answer]
    prompt.ask("Texas", "ollama_chat/gemma4:e4b")
    prompt.ask("Texas", "ollama_chat/gemma4:e4b", reasoning_effort="none")
    assert "reasoning_effort" not in model.calls[0]
    assert model.calls[1]["reasoning_effort"] == "none"


def test_correction_tells_the_model_why(model):
    answer = {"resolution": "15km", "name": "florida", "region_names": ["Florida"]}
    model.answers = [answer, answer]
    earlier = response(name="florida", region_names=["Florida"])
    prompt.ask("Florida", "m", correction=(earlier, "Florida is ambiguous"))
    messages = model.calls[0]["messages"]
    assert messages[2] == {"role": "assistant", "content": earlier.model_dump_json()}
    assert messages[3]["role"] == "user"
    assert messages[3]["content"] == (
        "That answer could not be used: Florida is ambiguous. Answer again with "
        "place names that fix this."
    )
    prompt.ask("Florida", "m", correction=(earlier, "It overlaps"), fix="nested")
    assert model.calls[1]["messages"][3]["content"].endswith("Answer again nested.")


def test_the_nesting_fix_keeps_an_answer_nothing_nests_in():
    fix = prompt.NESTING_FIX
    assert "setting its inside to that refinement's number" in fix
    assert "Use the same place names as before." in fix
    assert fix.endswith(
        "If no place is inside another, give the same answer, as the user asked for it"
    )


def test_invalid_answer_is_sent_back(model):
    model.answers = [
        {"resolution": "fifteen", "name": "texas", "region_names": ["Texas"]},
        {"resolution": "15km", "name": "texas", "region_names": ["Texas"]},
    ]
    answer = prompt.ask("Texas", "m")
    assert answer.model_dump() == response().model_dump()
    # The second request tells the model what was wrong
    retry = json.dumps(model.calls[1]["messages"])
    assert "Resolution must be a number of km" in retry


def test_answers_that_stay_invalid(model):
    invalid = {"resolution": "fifteen", "name": "texas"}
    model.answers = [invalid] * (prompt.VALIDATION_RETRIES + 1)
    with pytest.raises(RuntimeError, match="The LLM request failed"):
        prompt.ask("Texas", "m")


def test_content_filter_refusals_are_tried_again(model):
    refused = litellm.BadRequestError(
        "Blocked by the content filtering policy", "bedrock", "m"
    )
    model.answers = [refused, refused, {"resolution": "15km", "name": "texas"}]
    assert prompt.ask("Texas", "m").name == "texas"
    assert model.sleeps == [2, 4]


def test_content_filter_refusals_give_up(model):
    refused = litellm.BadRequestError(
        "Blocked by the content filtering policy", "bedrock", "m"
    )
    model.answers = [refused] * prompt.FILTER_ATTEMPTS
    with pytest.raises(RuntimeError, match="content filtering policy"):
        prompt.ask("Texas", "m")
    assert len(model.calls) == prompt.FILTER_ATTEMPTS


def test_errors_hold_no_credentials(model, monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-api-key-123456")
    model.answers = [
        litellm.AuthenticationError(
            "Bearer bedrock-api-key-123456 was refused", "bedrock", "m"
        )
    ]
    with pytest.raises(RuntimeError) as error:
        prompt.ask("Texas", "m")
    assert "bedrock-api-key-123456" not in str(error.value)
    assert "<redacted>" in str(error.value)
    # The original error, which can hold the request, is not kept
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


# Choosing the method


PH = ("project_hexes", "rectangle")
POLYGON = ("create_region", "polygon")
CIRCLE = ("create_region", "circle")
ELLIPSE = ("create_region", "ellipse")
CUT_RECTANGLE = ("create_region", "rectangle")
CHANNEL = ("create_region", "channel")
# A region of no method or shape: a project_hexes rectangle, then the
# create_region shapes, for a region it cannot make
DEFAULT = [PH, POLYGON, CIRCLE, ELLIPSE, CUT_RECTANGLE]


@pytest.mark.parametrize(
    ("fields", "choices"),
    [
        # A global mesh is downloaded, or made at a resolution that cannot be
        ({"region_names": []}, [(None, None)]),
        ({"region_names": [], "resolution": "7km"}, [(None, None)]),
        ({"region_names": [], "resolution": "0.5km"}, [(None, None)]),
        ({}, DEFAULT),
        # At any resolution
        ({"resolution": "7km"}, DEFAULT),
        # The model's own method and shape do not count
        ({"shape": "circle"}, DEFAULT),
        ({"method": "create_region"}, DEFAULT),
        ({"method": "create_region", "shape": "rectangle"}, DEFAULT),
        ({"method": "project_hexes", "shape": "circle"}, DEFAULT),
        # A channel needs no word for it
        ({"shape": "channel", "upper_lat": 10, "lower_lat": -10}, [CHANNEL]),
        (
            {
                "method": "project_hexes",
                "shape": "channel",
                "upper_lat": 10,
                "lower_lat": -10,
            },
            [CHANNEL],
        ),
    ],
)
def test_method_choices_of_what_the_model_chose(fields, choices):
    # The prompt names no shape or method, so the model chose them
    text = "a mesh over Texas"
    assert prompt.method_choices(response(**fields), text) == choices


@pytest.mark.parametrize(
    ("text", "fields", "choices"),
    [
        # What the prompt asks for stays, at any resolution
        (
            "a 15 km limited area mesh over Texas",
            {"method": "create_region"},
            [POLYGON, CIRCLE, ELLIPSE, CUT_RECTANGLE],
        ),
        (
            "a 7 km LAM over Texas",
            {"resolution": "7km", "method": "create_region"},
            [POLYGON, CIRCLE, ELLIPSE, CUT_RECTANGLE],
        ),
        ("a 15 km circle mesh over Texas", {"shape": "circle"}, [CIRCLE]),
        (
            "a 7 km ellipse over Texas",
            {"resolution": "7km", "shape": "ellipse"},
            [ELLIPSE],
        ),
        ("a 15 km hex projection mesh over Texas", {"method": "project_hexes"}, [PH]),
        ("a 15 km rectangle over Texas", {"shape": "rectangle"}, [PH, CUT_RECTANGLE]),
        # A polygon can be made as a rectangle, which is one
        (
            "a 15 km polygon mesh of Japan",
            {"shape": "polygon"},
            [POLYGON, PH, CUT_RECTANGLE],
        ),
        (
            "a 7 km polygonal mesh of Japan",
            {"resolution": "7km", "shape": "polygon"},
            [POLYGON, PH, CUT_RECTANGLE],
        ),
        (
            "a 7 km polygon made with project_hexes",
            {"resolution": "7km", "shape": "polygon", "method": "project_hexes"},
            [PH],
        ),
        (
            "a 15 km limited area polygon of Japan",
            {"shape": "polygon", "method": "create_region"},
            [POLYGON, CUT_RECTANGLE],
        ),
        # What the prompt names counts, and the model's other guess does not
        (
            "a 15 km circle over Texas",
            {"shape": "circle", "method": "project_hexes"},
            [CIRCLE],
        ),
        # A method or shape the model added to a global mesh is no matter
        (
            "a global 120 km mesh",
            {
                "region_names": [],
                "resolution": "120km",
                "method": "create_region",
                "shape": "circle",
            },
            [(None, None)],
        ),
        # A channel needs no word for it, as for the tropics, at any resolution
        (
            "a 30 km mesh of the tropics",
            {
                "resolution": "30km",
                "shape": "channel",
                "upper_lat": 23.4,
                "lower_lat": -23.4,
            },
            [CHANNEL],
        ),
    ],
)
def test_method_choices_keep_what_the_prompt_asks_for(text, fields, choices):
    assert prompt.method_choices(response(**fields), text) == choices


@pytest.mark.parametrize(
    ("text", "fields", "message"),
    [
        # Nothing can be made as asked for
        (
            "a global circle mesh",
            {"region_names": [], "shape": "circle"},
            "name the places it covers",
        ),
        (
            "a global hex projection mesh",
            {"region_names": [], "method": "project_hexes"},
            "name the places it covers",
        ),
        (
            "a circle made with project_hexes",
            {"shape": "circle", "method": "project_hexes"},
            "project_hexes makes only rectangles, not a circle. Ask for a "
            "rectangle, or for create_region.",
        ),
        # A mesh around the globe cannot leave places out
        (
            "a global mesh without Antarctica",
            {"region_names": [], "exclude_names": ["Antarctica"]},
            "A global mesh goes around the whole globe, so it cannot leave out "
            "Antarctica",
        ),
        (
            "a mesh of the tropics without Africa",
            {
                "shape": "channel",
                "upper_lat": 23.4,
                "lower_lat": -23.4,
                "exclude_names": ["Africa", "Asia"],
            },
            "A channel goes around the whole globe, so it cannot leave out "
            "Africa, Asia",
        ),
    ],
)
def test_method_choices_refuse_what_cannot_be_made(text, fields, message):
    with pytest.raises(ValueError, match=message):
        prompt.method_choices(response(**fields), text)


def test_method_choices_without_a_prompt_count_the_answer_as_asked():
    answer = response(resolution="7km", shape="circle")
    assert prompt.method_choices(answer) == [CIRCLE]
    answer = response(shape="circle", method="project_hexes")
    with pytest.raises(ValueError, match="project_hexes makes only rectangles"):
        prompt.method_choices(answer)


@pytest.mark.parametrize(
    ("text", "methods", "shapes"),
    [
        ("a 15 km mesh over Florida", set(), set()),
        ("a limited area mesh over Florida", {"create_region"}, set()),
        ("a Limited-Area oval", {"create_region"}, {"ellipse"}),
        ("a LAM over Texas", {"create_region"}, set()),
        ("use create_region for a square", {"create_region"}, {"rectangle"}),
        ("a hex projection circle", {"project_hexes"}, {"circle"}),
        # Names count only as whole words, alone or plural
        ("a mesh over Alabama", set(), set()),
        ("a mesh over Lamar County, or Roundup", set(), set()),
        ("two LAMs as circles", {"create_region"}, {"circle"}),
        ("a polygonal mesh of Japan", set(), {"polygon"}),
        ("rectangles and ellipses", set(), {"rectangle", "ellipse"}),
    ],
)
def test_methods_and_shapes_named(text, methods, shapes):
    assert prompt.methods_named(text) == methods
    assert prompt.shapes_named(text) == shapes


@pytest.mark.parametrize(
    ("text", "places", "shapes", "methods"),
    [
        # The model can write a place unlike the prompt does
        ("a mesh of Round Rock Texas", ["Round Rock, Texas"], set(), set()),
        ("a mesh of Round Rock", ["Round Rock, TX"], set(), set()),
        ("a mesh of Round Rock, Tex.", ["Round Rock, Tex."], set(), set()),
        ("a mesh of Lam Dong", ["Lâm Đồng"], set(), set()),
        ("a mesh of Lâm Đồng", ["Lam Dong"], set(), set()),
        # A place named as a shape is or a method is leaves the prompt's own
        # word for it
        ("a convex hull around Hull and Leeds", ["Hull", "Leeds"], {"polygon"}, set()),
        ("a circle around Circle, Alaska", ["Circle, Alaska"], {"circle"}, set()),
        ("a LAM of Lam Dong", ["Lam Dong"], set(), {"create_region"}),
    ],
)
def test_places_written_in_other_ways(text, places, shapes, methods):
    assert prompt.shapes_named(text, places) == shapes
    assert prompt.methods_named(text, places) == methods


def test_words_of_places_name_no_method_or_shape():
    text = "a circle mesh around Round Rock and Lam Dong"
    places = ["Lam Dong", "Round Rock"]
    assert prompt.shapes_named(text, places) == {"circle"}
    assert prompt.shapes_named("a mesh around Round Rock", places) == set()
    assert prompt.methods_named(text, places) == set()
    assert prompt.methods_named(text) == {"create_region"}
    # So the model's circle around Round Rock is its own guess, which does not
    # count
    answer = response(region_names=places, shape="circle")
    assert prompt.method_choices(answer, "a mesh of Round Rock") == DEFAULT


# Building the request


@pytest.fixture
def region_tools(monkeypatch):
    """Replace the lookup and the fit, recording what they are asked."""
    from chiltepin.agents.mpas import _geo_lookup, _region_shapes

    calls = {}

    def lookup(names, data_dir, exclude_names, nominatim_contact, cache_dir):
        calls["lookup"] = (names, data_dir, exclude_names, nominatim_contact, cache_dir)
        return "the region"

    def fit(region, method, shape, resolution_km, buffer_km):
        calls["fit"] = (region, method, shape, resolution_km, buffer_km)
        return {method: {"fitted": shape}}

    monkeypatch.setattr(_geo_lookup, "lookup_region", lookup)
    monkeypatch.setattr(_region_shapes, "regional_config", fit)
    return calls


def test_mesh_request_of_a_global_mesh(region_tools):
    answer = response(region_names=[], resolution="120km", name="global")
    config, fallback = prompt.mesh_request(answer, "/data", 50)
    assert config == {"resolution": "120km", "name": "global"}
    assert fallback is None and region_tools == {}


def test_mesh_request_of_a_channel(region_tools):
    answer = response(shape="channel", upper_lat=-20, lower_lat=20, name="band")
    config, fallback = prompt.mesh_request(answer, "/data", 50)
    assert config == {
        "resolution": "15km",
        "name": "band",
        "regional": {
            "create_region": {"channel": {"upper_lat": 20.0, "lower_lat": -20.0}}
        },
    }
    assert fallback is None and region_tools == {}


@pytest.mark.parametrize("resolution", ["15km", "7km"])
def test_a_region_project_hexes_cannot_make_is_cut(
    monkeypatch, region_tools, resolution
):
    from chiltepin.agents.mpas import _region_shapes

    tried = []

    def fit(region, method, shape, resolution_km, buffer_km):
        tried.append((method, shape))
        if (method, shape) == PH:
            raise _region_shapes.RegionTooLarge("It reaches the pole.")
        return {method: {"fitted": shape}}

    monkeypatch.setattr(_region_shapes, "regional_config", fit)
    answer = response(resolution=resolution)
    config, fallback = prompt.mesh_request(answer, "/data", 50, prompt="Texas")
    assert config["regional"] == {"create_region": {"fitted": "polygon"}}
    assert tried == [PH, POLYGON]
    # The result says so, and why
    assert fallback == {
        "from": "project_hexes rectangle",
        "to": "create_region polygon",
        "reason": "It reaches the pole.",
    }


def test_a_region_project_hexes_is_asked_for_and_cannot_make_is_refused(
    monkeypatch, region_tools
):
    from chiltepin.agents.mpas import _region_shapes

    def fit(region, method, shape, resolution_km, buffer_km):
        raise _region_shapes.RegionTooLarge(
            "It reaches the pole.", [("create_region", None)]
        )

    monkeypatch.setattr(_region_shapes, "regional_config", fit)
    answer = response(resolution="7km", method="project_hexes")
    with pytest.raises(_region_shapes.RegionTooLarge) as error:
        prompt.mesh_request(answer, "/data", 50, prompt="a hex projection of Texas")
    assert str(error.value) == "It reaches the pole. Ask for create_region instead."


def test_only_a_fallback_from_project_hexes_is_reported(monkeypatch, region_tools):
    from chiltepin.agents.mpas import _region_shapes

    def fit(region, method, shape, resolution_km, buffer_km):
        if shape == "polygon":
            raise _region_shapes.RegionTooLarge("No polygon.")
        return {method: {"fitted": shape}}

    monkeypatch.setattr(_region_shapes, "regional_config", fit)
    # A cut that becomes another cut
    answer = response(method="create_region")
    config, fallback = prompt.mesh_request(answer, "/data", 50, prompt="a LAM")
    assert config["regional"] == {"create_region": {"fitted": "circle"}}
    assert fallback is None
    # A polygon asked for that is made as a rectangle
    answer = response(shape="polygon")
    config, fallback = prompt.mesh_request(answer, "/data", 50, prompt="a polygon")
    assert config["regional"] == {"project_hexes": {"fitted": "rectangle"}}
    assert fallback is None


def test_mesh_request_when_no_shape_fits(monkeypatch, region_tools):
    from chiltepin.agents.mpas import _region_shapes

    def fit(region, method, shape, resolution_km, buffer_km):
        raise _region_shapes.RegionTooLarge(f"No {shape}.")

    monkeypatch.setattr(_region_shapes, "regional_config", fit)
    with pytest.raises(_region_shapes.RegionTooLarge) as error:
        prompt.mesh_request(
            response(shape="rectangle"), "/data", 50, prompt="a rectangle of Texas"
        )
    # Each reason once, with its ways
    assert str(error.value) == (
        "The region fits none of the ways it could be made. As a project_hexes "
        "rectangle or create_region rectangle: No rectangle."
    )
    # With only one choice, its reason alone
    answer = response(shape="circle")
    with pytest.raises(_region_shapes.RegionTooLarge) as error:
        prompt.mesh_request(answer, "/data", 50, prompt="a circle")
    assert str(error.value) == "No circle."


CUT = [("create_region", "circle"), ("create_region", "ellipse")]


@pytest.mark.parametrize(
    ("text", "fields", "suggest", "advice"),
    [
        # Ways the prompt rules out are to be asked for, at any resolution
        (
            "a 7 km polygon of Texas",
            {"resolution": "7km", "shape": "polygon"},
            CUT,
            "Ask for a circle or an ellipse instead.",
        ),
        (
            "a hex projection mesh of Texas",
            {"method": "project_hexes"},
            [("create_region", None)],
            "Reason. Ask for create_region instead.",
        ),
        # Ways tried already are not advised
        ("a mesh of Texas", {"shape": "circle"}, CUT, None),
    ],
)
def test_mesh_request_advises_only_ways_not_tried(
    monkeypatch, region_tools, text, fields, suggest, advice
):
    from chiltepin.agents.mpas import _region_shapes

    def fit(region, method, shape, resolution_km, buffer_km):
        raise _region_shapes.RegionTooLarge("Reason.", suggest)

    monkeypatch.setattr(_region_shapes, "regional_config", fit)
    with pytest.raises(_region_shapes.RegionTooLarge) as error:
        prompt.mesh_request(response(**fields), "/data", 50, prompt=text)
    if advice:
        assert str(error.value).endswith(advice)
    else:
        assert "Ask for" not in str(error.value)
        assert "Use " not in str(error.value)


def test_mesh_request_falls_back_for_a_region_too_small(monkeypatch, region_tools):
    from chiltepin.agents.mpas import _region_shapes

    # A long, thin region can be too small across for a rectangle or polygon
    # and still fit a circle
    tried = []

    def fit(region, method, shape, resolution_km, buffer_km):
        tried.append(shape)
        if shape != "circle":
            raise _region_shapes.RegionTooSmall("Ask for smaller cells.")
        return {method: {"fitted": shape}}

    monkeypatch.setattr(_region_shapes, "regional_config", fit)
    config, fallback = prompt.mesh_request(response(), "/data", 50, prompt="Texas")
    assert config["regional"] == {"create_region": {"fitted": "circle"}}
    assert tried == ["rectangle", "polygon", "circle"]
    assert fallback == {
        "from": "project_hexes rectangle",
        "to": "create_region circle",
        "reason": "Ask for smaller cells.",
    }

    # Too small as every shape, with each shape's reason
    def too_small(region, method, shape, resolution_km, buffer_km):
        raise _region_shapes.RegionTooSmall("Ask for smaller cells.")

    monkeypatch.setattr(_region_shapes, "regional_config", too_small)
    with pytest.raises(_region_shapes.RegionTooSmall) as error:
        prompt.mesh_request(response(), "/data", 50, prompt="Texas")
    assert str(error.value) == (
        "The region fits none of the ways it could be made. As a project_hexes "
        "rectangle or create_region polygon or create_region circle or "
        "create_region ellipse or create_region rectangle: Ask for smaller cells."
    )


def test_mesh_request_of_a_region_too_small_for_every_shape(monkeypatch):
    # Real fits of a region about 30 km across, too small for 120 km cells
    from shapely.geometry import box

    from chiltepin.agents.mpas import _geo_lookup, _region_shapes

    monkeypatch.setattr(
        _geo_lookup, "lookup_region", lambda *a, **k: box(6, 49.5, 6.4, 49.8)
    )
    answer = response(resolution="120km", region_names=["Luxembourg"])
    with pytest.raises(_region_shapes.RegionTooSmall) as error:
        prompt.mesh_request(answer, "/data", 0, prompt="Luxembourg")
    message = str(error.value)
    for method, shape in prompt.method_choices(answer, "Luxembourg"):
        assert f"{method} {shape}" in message
    assert message.count("As a ") == message.count("Ask for smaller cells")


def test_mesh_request_of_a_region(region_tools):
    answer = response(
        resolution="7.5km",
        region_names=["United States of America"],
        exclude_names=["Alaska"],
    )
    config, fallback = prompt.mesh_request(
        answer, "/data", 80, "me@example.org", "/cache"
    )
    assert config == {
        "resolution": "7.5km",
        "name": "texas",
        "regional": {"project_hexes": {"fitted": "rectangle"}},
    }
    assert fallback is None
    assert region_tools["lookup"] == (
        ["United States of America"],
        "/data",
        ["Alaska"],
        "me@example.org",
        "/cache",
    )
    assert region_tools["fit"] == ("the region", "project_hexes", "rectangle", 7.5, 80)
