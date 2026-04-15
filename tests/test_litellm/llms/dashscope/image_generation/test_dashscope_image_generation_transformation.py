from unittest.mock import MagicMock, patch

import httpx
import pytest

import litellm
from litellm.images.main import image_generation
from litellm.llms.dashscope.image_generation import DashscopeImageGenerationConfig
from litellm.litellm_core_utils.llm_cost_calc.utils import CostCalculatorUtils
from litellm.types.utils import ImageObject, ImageResponse


class TestDashscopeImageGenerationConfig:
    def setup_method(self):
        self.config = DashscopeImageGenerationConfig()
        self.model = "wan2.7-image-pro"
        self.logging_obj = MagicMock()

    def test_transform_image_generation_request(self):
        result = self.config.transform_image_generation_request(
            model=self.model,
            prompt="A flower shop with a wooden door",
            optional_params={"size": "2K", "n": 1, "watermark": False},
            litellm_params={},
            headers={},
        )

        assert result == {
            "model": "wan2.7-image-pro",
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": "A flower shop with a wooden door"}],
                    }
                ]
            },
            "parameters": {"size": "2K", "n": 1, "watermark": False},
        }

    def test_transform_image_generation_response_success(self):
        raw_response = httpx.Response(
            200,
            json={
                "output": {
                    "choices": [
                        {
                            "message": {
                                "content": [
                                    {
                                        "image": "https://example.com/image-1.png",
                                        "type": "image",
                                    }
                                ]
                            }
                        }
                    ],
                    "finished": True,
                },
                "usage": {
                    "image_count": 1,
                    "input_tokens": 10867,
                    "output_tokens": 2,
                    "total_tokens": 10869,
                },
                "request_id": "dashscope-request-id",
            },
        )

        result = self.config.transform_image_generation_response(
            model=self.model,
            raw_response=raw_response,
            model_response=ImageResponse(data=[]),
            logging_obj=self.logging_obj,
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.data) == 1
        assert result.data[0].url == "https://example.com/image-1.png"
        assert result.usage is not None
        assert result.usage.input_tokens == 10867
        assert result.usage.output_tokens == 2
        assert result.usage.total_tokens == 10869
        assert result._hidden_params["request_id"] == "dashscope-request-id"
        assert result._hidden_params["model"] == self.model

    def test_transform_image_generation_response_http_error(self):
        raw_response = httpx.Response(
            400,
            json={
                "request_id": "dashscope-error-request-id",
                "code": "InvalidParameter",
                "message": "num_images_per_prompt must be 1",
            },
        )

        with pytest.raises(Exception) as exc_info:
            self.config.transform_image_generation_response(
                model=self.model,
                raw_response=raw_response,
                model_response=ImageResponse(data=[]),
                logging_obj=self.logging_obj,
                request_data={},
                optional_params={},
                litellm_params={},
                encoding=None,
            )

        assert "InvalidParameter" in str(exc_info.value)
        assert "num_images_per_prompt must be 1" in str(exc_info.value)


def test_route_image_generation_cost_calculator_for_dashscope(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")

    image_response = ImageResponse(
        data=[
            ImageObject(url="https://example.com/image-1.png"),
            ImageObject(url="https://example.com/image-2.png"),
        ]
    )

    cost = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="dashscope/wan2.7-image-pro",
        completion_response=image_response,
        custom_llm_provider=litellm.LlmProviders.DASHSCOPE.value,
    )

    assert round(cost, 10) == round(0.075 * 2, 10)


@patch("litellm.images.main.llm_http_handler")
def test_image_generation_routes_dashscope_to_llm_http_handler(
    mock_llm_http_handler,
):
    mock_llm_http_handler.image_generation_handler.return_value = ImageResponse(
        data=[ImageObject(url="https://example.com/image-1.png")]
    )

    result = image_generation(
        model="dashscope/wan2.7-image-pro",
        prompt="A flower shop with a wooden door",
        api_key="test-dashscope-key",
        size="2K",
        n=1,
        watermark=False,
    )

    assert len(result.data) == 1
    mock_llm_http_handler.image_generation_handler.assert_called_once()

    call_kwargs = mock_llm_http_handler.image_generation_handler.call_args.kwargs

    assert call_kwargs["custom_llm_provider"] in (
        litellm.LlmProviders.DASHSCOPE,
        litellm.LlmProviders.DASHSCOPE.value,
    )
    assert isinstance(
        call_kwargs["image_generation_provider_config"],
        DashscopeImageGenerationConfig,
    )
    assert (
        call_kwargs["image_generation_optional_request_params"]["size"] == "2K"
    )
    assert call_kwargs["image_generation_optional_request_params"]["n"] == 1
    assert (
        call_kwargs["image_generation_optional_request_params"]["watermark"] is False
    )
