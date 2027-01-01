"""Tests for the Cloudflare AI Gateway AI Task entities."""

import base64
import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from PIL import Image
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
import voluptuous as vol

from custom_components.cloudflare_ai_gateway.ai_task import _build_image_request_kwargs
from custom_components.cloudflare_ai_gateway.const import (
    CONF_ACCOUNT_ID,
    CONF_CF_API_TOKEN,
    CONF_GATEWAY_ID,
    CONF_IMAGE_HEIGHT,
    CONF_IMAGE_MODEL,
    CONF_IMAGE_STEPS,
    CONF_IMAGE_WIDTH,
    DEFAULT_IMAGE_MODEL,
    DOMAIN,
    SUBENTRY_TYPE_AI_TASK_IMAGE,
)
from homeassistant.components import ai_task
from homeassistant.components.media_source.models import PlayMedia
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.selector import BooleanSelector, NumberSelector, ObjectSelector, SelectSelector, TextSelector


async def test_data_task_entity_is_registered(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
) -> None:
    """Test AI task data entity is set up from ai_task_data subentry."""
    ai_task_ids = [eid for eid in hass.states.async_entity_ids("ai_task") if eid != "ai_task.home_assistant"]
    assert len(ai_task_ids) == 1

    # Should not create a conversation entity
    conversation_ids = [
        eid for eid in hass.states.async_entity_ids("conversation") if eid != "conversation.home_assistant"
    ]
    assert len(conversation_ids) == 0


async def test_generate_data_plain_text(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
) -> None:
    """Test generate_data returns plain text."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    result = await ai_task.async_generate_data(
        hass,
        task_name="test_task",
        entity_id=entity_id,
        instructions="Say hello",
    )

    assert result.data == "Hello!"


async def test_generate_data_structured(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
) -> None:
    """Test generate_data with structured output parses JSON."""
    # Make the mock return JSON
    mock_create_stream.return_value = mock_create_stream.AsyncStreamHelper(
        [
            mock_create_stream.make_text_chunk('{"name": "test", "value": 42}', role="assistant"),
            mock_create_stream.make_text_chunk(None, finish_reason="stop"),
            mock_create_stream.make_usage_chunk(),
        ]
    )

    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    structure = vol.Schema(
        {
            vol.Required("name"): str,
            vol.Required("value"): int,
        }
    )

    result = await ai_task.async_generate_data(
        hass,
        task_name="test_structured",
        entity_id=entity_id,
        instructions="Generate data",
        structure=structure,
    )

    assert result.data == {"name": "test", "value": 42}

    # Verify response_format was passed to the API with strict mode
    call_kwargs = mock_create_stream.last_call_kwargs
    response_format = call_kwargs["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert "tools" not in call_kwargs


@pytest.mark.parametrize(
    ("selector", "json_response", "expected_data", "expected_type"),
    [
        (TextSelector({}), '{"key": "hello"}', {"key": "hello"}, "string"),
        (NumberSelector({}), '{"key": 3}', {"key": 3}, "number"),
        (BooleanSelector({}), '{"key": true}', {"key": True}, "boolean"),
        (
            SelectSelector({"options": ["happy", "neutral", "sad"]}),
            '{"key": "happy"}',
            {"key": "happy"},
            "string",
        ),
    ],
    ids=["text", "number", "boolean", "select"],
)
async def test_generate_data_structured_selector_types(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
    selector,
    json_response: str,
    expected_data: dict,
    expected_type: str,
) -> None:
    """Test structured output with various HA selector types."""
    mock_create_stream.return_value = mock_create_stream.AsyncStreamHelper(
        [
            mock_create_stream.make_text_chunk(json_response, role="assistant"),
            mock_create_stream.make_text_chunk(None, finish_reason="stop"),
            mock_create_stream.make_usage_chunk(),
        ]
    )

    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    structure = vol.Schema({vol.Required("key"): selector})

    result = await ai_task.async_generate_data(
        hass,
        task_name="test_selector",
        entity_id=entity_id,
        instructions="Generate data",
        structure=structure,
    )

    assert result.data == expected_data

    schema = mock_create_stream.last_call_kwargs["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["key"]["type"] == expected_type


async def test_generate_data_structured_optional_fields(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
) -> None:
    """Test structured output with mix of required and optional fields."""
    mock_create_stream.return_value = mock_create_stream.AsyncStreamHelper(
        [
            mock_create_stream.make_text_chunk(
                '{"title": "Test", "description": "Details"}',
                role="assistant",
            ),
            mock_create_stream.make_text_chunk(None, finish_reason="stop"),
            mock_create_stream.make_usage_chunk(),
        ]
    )

    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    structure = vol.Schema(
        {
            vol.Required("title"): TextSelector({}),
            vol.Optional("description"): TextSelector({}),
        }
    )

    result = await ai_task.async_generate_data(
        hass,
        task_name="summary",
        entity_id=entity_id,
        instructions="Summarize",
        structure=structure,
    )

    assert result.data == {"title": "Test", "description": "Details"}

    schema = mock_create_stream.last_call_kwargs["response_format"]["json_schema"]["schema"]
    assert "title" in schema["properties"]
    assert "description" in schema["properties"]
    assert "title" in schema["required"]
    assert "description" not in schema["required"]


async def test_generate_data_structured_nested_object(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
) -> None:
    """Test structured output with nested ObjectSelector."""
    mock_create_stream.return_value = mock_create_stream.AsyncStreamHelper(
        [
            mock_create_stream.make_text_chunk(
                '{"location": {"city": "Portland", "temp": 55}}',
                role="assistant",
            ),
            mock_create_stream.make_text_chunk(None, finish_reason="stop"),
            mock_create_stream.make_usage_chunk(),
        ]
    )

    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    structure = vol.Schema(
        {
            vol.Required("location"): ObjectSelector(
                {
                    "fields": {
                        "city": {"selector": {"text": {}}, "required": True},
                        "temp": {"selector": {"number": {}}, "required": True},
                    }
                }
            ),
        }
    )

    result = await ai_task.async_generate_data(
        hass,
        task_name="weather",
        entity_id=entity_id,
        instructions="Get weather",
        structure=structure,
    )

    assert result.data == {"location": {"city": "Portland", "temp": 55}}

    schema = mock_create_stream.last_call_kwargs["response_format"]["json_schema"]["schema"]
    location = schema["properties"]["location"]
    assert location["type"] == "object"
    assert location["properties"]["city"]["type"] == "string"
    assert location["properties"]["temp"]["type"] == "number"
    # Verify additionalProperties:false is set on nested objects too
    assert location["additionalProperties"] is False


async def test_generate_data_structured_invalid_json(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
) -> None:
    """Test generate_data with structured output raises on invalid JSON."""
    mock_create_stream.return_value = mock_create_stream.AsyncStreamHelper(
        [
            mock_create_stream.make_text_chunk("not valid json", role="assistant"),
            mock_create_stream.make_text_chunk(None, finish_reason="stop"),
            mock_create_stream.make_usage_chunk(),
        ]
    )

    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    structure = vol.Schema({vol.Required("name"): str})

    with pytest.raises(HomeAssistantError):
        await ai_task.async_generate_data(
            hass,
            task_name="test_bad_json",
            entity_id=entity_id,
            instructions="Generate data",
            structure=structure,
        )


async def test_data_task_supports_attachments(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
) -> None:
    """Test that data task entity declares attachment support."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    entity = hass.data[ai_task.const.DATA_COMPONENT].get_entity(entity_id)
    assert ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS in entity.supported_features


async def test_generate_data_with_image_attachment(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
    tmp_path: Path,
) -> None:
    """Test generate_data sends image attachments as base64 image_url content blocks."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    # Create a fake image file
    image_file = tmp_path / "snapshot.jpg"
    image_data = b"\xff\xd8\xff\xe0" + b"\x00" * 50
    image_file.write_bytes(image_data)

    with patch(
        "homeassistant.components.ai_task.task.media_source.async_resolve_media",
        return_value=PlayMedia(url=str(image_file), mime_type="image/jpeg", path=image_file),
    ):
        result = await ai_task.async_generate_data(
            hass,
            task_name="describe_camera",
            entity_id=entity_id,
            instructions="What do you see?",
            attachments=[{"media_content_id": f"media-source://media/{image_file}"}],
        )

    assert result.data == "Hello!"

    # Verify the user message has multi-part content with text + image
    call_kwargs = mock_create_stream.last_call_kwargs
    messages = call_kwargs["messages"]
    user_msg = next(m for m in messages if m["role"] == "user")
    assert isinstance(user_msg["content"], list)

    content_types = [part["type"] for part in user_msg["content"]]
    assert "text" in content_types
    assert "image_url" in content_types

    image_part = next(p for p in user_msg["content"] if p["type"] == "image_url")
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # Verify the base64 content decodes back to the original bytes
    data_url = image_part["image_url"]["url"]
    b64_data = data_url.split(",", 1)[1]
    assert base64.b64decode(b64_data) == image_data


async def test_generate_data_with_multiple_attachments(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
    tmp_path: Path,
) -> None:
    """Test generate_data with multiple image attachments."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    # Create two fake image files
    image1 = tmp_path / "cam1.jpg"
    image1.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)
    image2 = tmp_path / "cam2.png"
    image2.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

    resolve_results = iter(
        [
            PlayMedia(url=str(image1), mime_type="image/jpeg", path=image1),
            PlayMedia(url=str(image2), mime_type="image/png", path=image2),
        ]
    )

    with patch(
        "homeassistant.components.ai_task.task.media_source.async_resolve_media",
        side_effect=lambda *a, **kw: next(resolve_results),
    ):
        result = await ai_task.async_generate_data(
            hass,
            task_name="compare_cameras",
            entity_id=entity_id,
            instructions="Compare these two images",
            attachments=[
                {"media_content_id": f"media-source://media/{image1}"},
                {"media_content_id": f"media-source://media/{image2}"},
            ],
        )

    assert result.data == "Hello!"

    call_kwargs = mock_create_stream.last_call_kwargs
    messages = call_kwargs["messages"]
    user_msg = next(m for m in messages if m["role"] == "user")
    assert isinstance(user_msg["content"], list)

    image_parts = [p for p in user_msg["content"] if p["type"] == "image_url"]
    assert len(image_parts) == 2
    assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert image_parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_generate_data_text_only_still_works(
    hass: HomeAssistant,
    mock_config_entry_with_ai_task_data: MockConfigEntry,
    mock_init_component_with_ai_task_data: None,
    mock_create_stream: AsyncMock,
) -> None:
    """Test that plain text messages without attachments still use simple string content."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    result = await ai_task.async_generate_data(
        hass,
        task_name="simple",
        entity_id=entity_id,
        instructions="Say hello",
    )

    assert result.data == "Hello!"

    # Verify user message content is a plain string, not a list
    call_kwargs = mock_create_stream.last_call_kwargs
    messages = call_kwargs["messages"]
    user_msg = next(m for m in messages if m["role"] == "user")
    assert isinstance(user_msg["content"], str)


async def test_image_task_entity_is_registered(
    hass: HomeAssistant,
    mock_config_entry_with_image_model: MockConfigEntry,
    mock_init_component_with_image_model: None,
) -> None:
    """Test AI task image entity is set up from image model subentry."""
    state = hass.states.async_entity_ids("ai_task")
    assert len(state) >= 1


async def test_generate_image(
    hass: HomeAssistant,
    mock_config_entry_with_image_model: MockConfigEntry,
    mock_init_component_with_image_model: None,
) -> None:
    """Test generate_image returns image data."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    fake_image = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
    fake_b64 = base64.b64encode(fake_image).decode()

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"result": {"image": fake_b64}}
    mock_response.raise_for_status = MagicMock()

    with patch(
        "custom_components.cloudflare_ai_gateway.ai_task.get_async_client",
    ) as mock_get_client:
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.return_value = mock_response

        result = await ai_task.async_generate_image(
            hass,
            task_name="test_image",
            entity_id=entity_id,
            instructions="A cat",
        )

    assert result["mime_type"] == "image/png"
    assert result["width"] == 1024
    assert result["height"] == 1024

    # Verify the API was called with correct params
    call_args = mock_http.post.call_args
    assert "/ai/run/" in call_args[0][0]
    assert call_args[1]["headers"]["Authorization"] == "Bearer test-cf-token"
    assert call_args[1]["headers"]["cf-aig-gateway-id"] == "test-gateway"
    assert call_args[1]["json"]["prompt"] == "A cat"


async def test_generate_image_sends_integer_dimensions(
    hass: HomeAssistant,
) -> None:
    """Test generate_image sends integer dimensions even if stored as floats."""
    # Create entry with float values (as NumberSelector would store)
    entry = MockConfigEntry(
        title="Cloudflare AI Gateway",
        domain=DOMAIN,
        data={
            CONF_ACCOUNT_ID: "test-account-id",
            CONF_GATEWAY_ID: "test-gateway",
            CONF_CF_API_TOKEN: "test-cf-token",
        },
        subentries_data=[
            ConfigSubentryData(
                data={
                    CONF_IMAGE_MODEL: DEFAULT_IMAGE_MODEL,
                    CONF_IMAGE_WIDTH: 512.0,
                    CONF_IMAGE_HEIGHT: 768.0,
                    CONF_IMAGE_STEPS: 8.0,
                },
                subentry_type=SUBENTRY_TYPE_AI_TASK_IMAGE,
                title="Float Image Model",
                unique_id=None,
            ),
        ],
    )
    entry.add_to_hass(hass)

    # Init with mocked CF API
    cf_response = MagicMock()
    cf_response.status_code = 200
    cf_response.json.return_value = {"success": True, "result": {"status": "active"}}

    with (
        patch(
            "custom_components.cloudflare_ai_gateway.get_async_client",
        ) as mock_get_client,
        patch(
            "custom_components.cloudflare_ai_gateway.validate_model",
            new_callable=AsyncMock,
        ),
        patch(
            "custom_components.cloudflare_ai_gateway.coordinator.get_async_client",
        ) as mock_gql_client,
    ):
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.get.return_value = cf_response

        mock_gql_http = AsyncMock()
        mock_gql_client.return_value = mock_gql_http
        mock_gql_http.post.side_effect = httpx.TimeoutException("mock")

        await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    fake_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
    mock_response = MagicMock()
    mock_response.json.return_value = {"result": {"image": fake_b64}}
    mock_response.raise_for_status = MagicMock()

    with patch(
        "custom_components.cloudflare_ai_gateway.ai_task.get_async_client",
    ) as mock_get_client:
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.return_value = mock_response

        await ai_task.async_generate_image(
            hass,
            task_name="test_int_dims",
            entity_id=entity_id,
            instructions="A cat",
        )

    json_body = mock_http.post.call_args[1]["json"]
    assert isinstance(json_body["width"], int)
    assert isinstance(json_body["height"], int)
    assert isinstance(json_body["num_steps"], int)
    assert json_body["width"] == 512
    assert json_body["height"] == 768
    assert json_body["num_steps"] == 8


async def test_generate_image_connection_error(
    hass: HomeAssistant,
    mock_config_entry_with_image_model: MockConfigEntry,
    mock_init_component_with_image_model: None,
) -> None:
    """Test generate_image handles connection errors."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    with patch(
        "custom_components.cloudflare_ai_gateway.ai_task.get_async_client",
    ) as mock_get_client:
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.side_effect = httpx.ConnectError("connection failed")

        with pytest.raises(HomeAssistantError, match="Cannot reach"):
            await ai_task.async_generate_image(
                hass,
                task_name="test_error",
                entity_id=entity_id,
                instructions="A cat",
            )


def _mock_http_status_error(status_code):
    """Create a mock httpx.HTTPStatusError."""
    mock_request = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = status_code
    return httpx.HTTPStatusError(
        message=f"HTTP {status_code}",
        request=mock_request,
        response=mock_response,
    )


async def test_generate_image_auth_error_triggers_reauth(
    hass: HomeAssistant,
    mock_config_entry_with_image_model: MockConfigEntry,
    mock_init_component_with_image_model: None,
) -> None:
    """Test that 401 errors on image generation trigger reauth."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = _mock_http_status_error(401)

    with patch(
        "custom_components.cloudflare_ai_gateway.ai_task.get_async_client",
    ) as mock_get_client:
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.return_value = mock_response

        with pytest.raises(HomeAssistantError, match="Authentication failed"):
            await ai_task.async_generate_image(
                hass,
                task_name="test_auth",
                entity_id=entity_id,
                instructions="A cat",
            )

    flows = hass.config_entries.flow.async_progress()
    assert any(f["context"]["source"] == "reauth" for f in flows)


async def test_generate_image_not_found_error(
    hass: HomeAssistant,
    mock_config_entry_with_image_model: MockConfigEntry,
    mock_init_component_with_image_model: None,
) -> None:
    """Test that 404 errors give a clear model-not-found message."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = _mock_http_status_error(404)

    with patch(
        "custom_components.cloudflare_ai_gateway.ai_task.get_async_client",
    ) as mock_get_client:
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.return_value = mock_response

        with pytest.raises(HomeAssistantError, match="not found.*Check the model name"):
            await ai_task.async_generate_image(
                hass,
                task_name="test_404",
                entity_id=entity_id,
                instructions="A cat",
            )


async def test_generate_image_permission_denied_error(
    hass: HomeAssistant,
    mock_config_entry_with_image_model: MockConfigEntry,
    mock_init_component_with_image_model: None,
) -> None:
    """Test that 403 errors mention API token permissions."""
    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = _mock_http_status_error(403)

    with patch(
        "custom_components.cloudflare_ai_gateway.ai_task.get_async_client",
    ) as mock_get_client:
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.return_value = mock_response

        with pytest.raises(HomeAssistantError, match="Permission denied"):
            await ai_task.async_generate_image(
                hass,
                task_name="test_403",
                entity_id=entity_id,
                instructions="A cat",
            )


@pytest.mark.parametrize(
    ("model", "steps", "expected_fields"),
    [
        (
            "@cf/black-forest-labs/flux-2-klein-9b",
            20,
            {"prompt": (None, "A cat"), "width": (None, "1024"), "height": (None, "1024")},
        ),
        (
            "@cf/black-forest-labs/flux-2-klein-4b",
            4,
            {"prompt": (None, "A cat"), "width": (None, "1024"), "height": (None, "1024")},
        ),
        (
            "@cf/black-forest-labs/flux-2-dev",
            25,
            {
                "prompt": (None, "A cat"),
                "width": (None, "1024"),
                "height": (None, "1024"),
                "steps": (None, "25"),
            },
        ),
    ],
    ids=["flux-2-klein-9b", "flux-2-klein-4b", "flux-2-dev"],
)
def test_build_image_request_kwargs_flux2_multipart(
    model: str,
    steps: int,
    expected_fields: dict[str, tuple[None, str]],
) -> None:
    """Test FLUX.2 models use multipart form-data and omit fixed steps for Klein."""
    kwargs = _build_image_request_kwargs(model, "A cat", 1024, 1024, steps)
    assert "json" not in kwargs
    assert kwargs == {"files": expected_fields}


def test_build_image_request_kwargs_flux1_caps_steps() -> None:
    """Test FLUX.1 Schnell sends JSON with steps capped at 8."""
    kwargs = _build_image_request_kwargs("@cf/black-forest-labs/flux-1-schnell", "A cat", 1024, 1024, 20)
    assert "files" not in kwargs
    assert kwargs == {
        "json": {
            "prompt": "A cat",
            "width": 1024,
            "height": 1024,
            "num_steps": 20,
            "steps": 8,
        }
    }


def test_build_image_request_kwargs_leonardo_json() -> None:
    """Test Leonardo models send JSON with num_steps and no steps alias."""
    kwargs = _build_image_request_kwargs("@cf/leonardo/lucid-origin", "A cat", 1024, 1024, 25)
    assert "files" not in kwargs
    assert kwargs == {
        "json": {
            "prompt": "A cat",
            "width": 1024,
            "height": 1024,
            "num_steps": 25,
        }
    }


async def test_generate_image_flux2_sends_multipart_and_detects_jpeg(
    hass: HomeAssistant,
) -> None:
    """Test end-to-end FLUX.2 Klein 9B request uses files= and sniffs JPEG MIME type."""
    entry = MockConfigEntry(
        title="Cloudflare AI Gateway",
        domain=DOMAIN,
        data={
            CONF_ACCOUNT_ID: "test-account-id",
            CONF_GATEWAY_ID: "test-gateway",
            CONF_CF_API_TOKEN: "test-cf-token",
        },
        subentries_data=[
            ConfigSubentryData(
                data={
                    CONF_IMAGE_MODEL: "@cf/black-forest-labs/flux-2-klein-9b",
                    CONF_IMAGE_WIDTH: 1024,
                    CONF_IMAGE_HEIGHT: 1024,
                    CONF_IMAGE_STEPS: 20,
                },
                subentry_type=SUBENTRY_TYPE_AI_TASK_IMAGE,
                title="FLUX.2 Klein 9B",
                unique_id=None,
            ),
        ],
    )
    entry.add_to_hass(hass)

    cf_response = MagicMock()
    cf_response.status_code = 200
    cf_response.json.return_value = {"success": True, "result": {"status": "active"}}

    with (
        patch("custom_components.cloudflare_ai_gateway.get_async_client") as mock_get_client,
        patch("custom_components.cloudflare_ai_gateway.validate_model", new_callable=AsyncMock),
        patch("custom_components.cloudflare_ai_gateway.coordinator.get_async_client") as mock_gql_client,
    ):
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.get.return_value = cf_response

        mock_gql_http = AsyncMock()
        mock_gql_client.return_value = mock_gql_http
        mock_gql_http.post.side_effect = httpx.TimeoutException("mock")

        await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    entity_ids = hass.states.async_entity_ids("ai_task")
    entity_id = next(eid for eid in entity_ids if eid != "ai_task.home_assistant")

    fake_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 50
    fake_b64 = base64.b64encode(fake_jpeg).decode()
    mock_response = MagicMock()
    mock_response.json.return_value = {"result": {"image": fake_b64}}
    mock_response.raise_for_status = MagicMock()

    with patch("custom_components.cloudflare_ai_gateway.ai_task.get_async_client") as mock_get_client:
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.return_value = mock_response

        result = await ai_task.async_generate_image(
            hass,
            task_name="test_flux2_jpeg",
            entity_id=entity_id,
            instructions="A quilled cat",
        )

    assert result["mime_type"] == "image/jpeg"
    call_kwargs = mock_http.post.call_args[1]
    assert "json" not in call_kwargs
    assert call_kwargs["files"] == {
        "prompt": (None, "A quilled cat"),
        "width": (None, "1024"),
        "height": (None, "1024"),
    }


async def _setup_image_model_entry(hass: HomeAssistant, model: str) -> str:
    """Set up a single image-task subentry for testing and return its entity_id."""
    entry = MockConfigEntry(
        title="Cloudflare AI Gateway",
        domain=DOMAIN,
        data={
            CONF_ACCOUNT_ID: "test-account-id",
            CONF_GATEWAY_ID: "test-gateway",
            CONF_CF_API_TOKEN: "test-cf-token",
        },
        subentries_data=[
            ConfigSubentryData(
                data={
                    CONF_IMAGE_MODEL: model,
                    CONF_IMAGE_WIDTH: 1024,
                    CONF_IMAGE_HEIGHT: 1024,
                    CONF_IMAGE_STEPS: 20,
                },
                subentry_type=SUBENTRY_TYPE_AI_TASK_IMAGE,
                title="Test Image Model",
                unique_id=None,
            ),
        ],
    )
    entry.add_to_hass(hass)

    cf_response = MagicMock()
    cf_response.status_code = 200
    cf_response.json.return_value = {"success": True, "result": {"status": "active"}}

    with (
        patch("custom_components.cloudflare_ai_gateway.get_async_client") as mock_get_client,
        patch("custom_components.cloudflare_ai_gateway.validate_model", new_callable=AsyncMock),
        patch("custom_components.cloudflare_ai_gateway.coordinator.get_async_client") as mock_gql_client,
    ):
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.get.return_value = cf_response

        mock_gql_http = AsyncMock()
        mock_gql_client.return_value = mock_gql_http
        mock_gql_http.post.side_effect = httpx.TimeoutException("mock")

        await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()

    entity_ids = hass.states.async_entity_ids("ai_task")
    return next(eid for eid in entity_ids if eid != "ai_task.home_assistant")


@pytest.mark.parametrize(
    ("model", "expects_attachments"),
    [
        ("@cf/black-forest-labs/flux-1-schnell", False),
        ("@cf/leonardo/lucid-origin", False),
        ("@cf/black-forest-labs/flux-2-klein-4b", True),
        ("@cf/black-forest-labs/flux-2-klein-9b", True),
        ("@cf/black-forest-labs/flux-2-dev", True),
    ],
)
async def test_image_task_attachment_feature_flag_by_model(
    hass: HomeAssistant,
    model: str,
    expects_attachments: bool,
) -> None:
    """Test SUPPORT_ATTACHMENTS is enabled only for FLUX.2 image models."""
    entity_id = await _setup_image_model_entry(hass, model)
    entity = hass.data[ai_task.const.DATA_COMPONENT].get_entity(entity_id)
    assert (ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS in entity.supported_features) is expects_attachments


def test_build_image_request_kwargs_flux2_with_input_images() -> None:
    """Test FLUX.2 multipart kwargs include input_image_0..N binary file parts."""
    images = [
        ("ref0.png", b"\x89PNG\r\n\x1a\nref0", "image/png"),
        ("ref1.jpg", b"\xff\xd8\xff\xe0ref1", "image/jpeg"),
    ]
    kwargs = _build_image_request_kwargs(
        "@cf/black-forest-labs/flux-2-dev",
        "Match style of input_image_0",
        1024,
        1024,
        20,
        input_images=images,
    )
    assert kwargs == {
        "files": {
            "prompt": (None, "Match style of input_image_0"),
            "width": (None, "1024"),
            "height": (None, "1024"),
            "steps": (None, "20"),
            "input_image_0": ("ref0.png", b"\x89PNG\r\n\x1a\nref0", "image/png"),
            "input_image_1": ("ref1.jpg", b"\xff\xd8\xff\xe0ref1", "image/jpeg"),
        }
    }
    request = httpx.Request("POST", "https://example.com/ai/run", **kwargs)
    assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
    body = request.read()
    assert b'name="input_image_0"; filename="ref0.png"' in body
    assert b'name="input_image_1"; filename="ref1.jpg"' in body


async def test_generate_image_flux2_with_attachments_downscales_large_images(
    hass: HomeAssistant,
    tmp_path: Path,
) -> None:
    """Test FLUX.2 image generation sends attachments as input_image_0..N and downscales >512px images."""
    entity_id = await _setup_image_model_entry(hass, "@cf/black-forest-labs/flux-2-dev")

    large_png = tmp_path / "large_style.png"
    Image.new("RGBA", (1024, 768), (66, 165, 245, 255)).save(large_png, format="PNG")

    large_jpg = tmp_path / "large_photo.jpg"
    Image.new("RGB", (800, 600), (239, 83, 80)).save(large_jpg, format="JPEG")

    small_png = tmp_path / "small_icon.png"
    Image.new("RGB", (256, 256), (76, 175, 80)).save(small_png, format="PNG")
    small_png_bytes = small_png.read_bytes()

    resolved_media = iter(
        [
            PlayMedia(url=str(large_png), mime_type="image/png", path=large_png),
            PlayMedia(url=str(large_jpg), mime_type="image/jpeg", path=large_jpg),
            PlayMedia(url=str(small_png), mime_type="image/png", path=small_png),
        ]
    )

    fake_out = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
    mock_response = MagicMock()
    mock_response.json.return_value = {"result": {"image": base64.b64encode(fake_out).decode()}}
    mock_response.raise_for_status = MagicMock()

    with (
        patch(
            "homeassistant.components.ai_task.task.media_source.async_resolve_media",
            side_effect=lambda *a, **kw: next(resolved_media),
        ),
        patch("custom_components.cloudflare_ai_gateway.ai_task.get_async_client") as mock_get_client,
    ):
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http
        mock_http.post.return_value = mock_response

        result = await ai_task.async_generate_image(
            hass,
            task_name="styled_todo_icon",
            entity_id=entity_id,
            instructions="Paper quilling icon in the style of input_image_0",
            attachments=[
                {"media_content_id": f"media-source://media/{large_png}"},
                {"media_content_id": f"media-source://media/{large_jpg}"},
                {"media_content_id": f"media-source://media/{small_png}"},
            ],
        )

    assert result["mime_type"] == "image/png"
    files = mock_http.post.call_args[1]["files"]
    assert files["prompt"] == (None, "Paper quilling icon in the style of input_image_0")

    name0, bytes0, mime0 = files["input_image_0"]
    assert name0 == "large_style.png"
    assert mime0 == "image/png"
    with Image.open(io.BytesIO(bytes0)) as resized0:
        assert resized0.size == (512, 384)

    name1, bytes1, mime1 = files["input_image_1"]
    assert name1 == "large_photo.jpg"
    assert mime1 == "image/jpeg"
    with Image.open(io.BytesIO(bytes1)) as resized1:
        assert resized1.size == (512, 384)

    name2, bytes2, mime2 = files["input_image_2"]
    assert name2 == "small_icon.png"
    assert mime2 == "image/png"
    assert bytes2 == small_png_bytes


async def test_generate_image_flux2_rejects_more_than_4_attachments(
    hass: HomeAssistant,
    tmp_path: Path,
) -> None:
    """Test FLUX.2 image generation rejects more than 4 attachments."""
    entity_id = await _setup_image_model_entry(hass, "@cf/black-forest-labs/flux-2-klein-4b")

    img_path = tmp_path / "ref.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

    with (
        patch(
            "homeassistant.components.ai_task.task.media_source.async_resolve_media",
            return_value=PlayMedia(url=str(img_path), mime_type="image/png", path=img_path),
        ),
        patch("custom_components.cloudflare_ai_gateway.ai_task.get_async_client") as mock_get_client,
    ):
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http

        with pytest.raises(HomeAssistantError, match="at most 4 image attachments"):
            await ai_task.async_generate_image(
                hass,
                task_name="too_many_refs",
                entity_id=entity_id,
                instructions="Too many references",
                attachments=[{"media_content_id": f"media-source://media/{img_path}"} for _ in range(5)],
            )

    mock_http.post.assert_not_called()


async def test_generate_image_flux2_rejects_non_image_attachment(
    hass: HomeAssistant,
    tmp_path: Path,
) -> None:
    """Test FLUX.2 image generation rejects non-image attachments."""
    entity_id = await _setup_image_model_entry(hass, "@cf/black-forest-labs/flux-2-klein-4b")

    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    with (
        patch(
            "homeassistant.components.ai_task.task.media_source.async_resolve_media",
            return_value=PlayMedia(url=str(pdf_path), mime_type="application/pdf", path=pdf_path),
        ),
        patch("custom_components.cloudflare_ai_gateway.ai_task.get_async_client") as mock_get_client,
    ):
        mock_http = AsyncMock()
        mock_get_client.return_value = mock_http

        with pytest.raises(HomeAssistantError, match="only image attachments are supported"):
            await ai_task.async_generate_image(
                hass,
                task_name="bad_mime",
                entity_id=entity_id,
                instructions="Wrong type",
                attachments=[{"media_content_id": f"media-source://media/{pdf_path}"}],
            )

    mock_http.post.assert_not_called()
