from typing import TYPE_CHECKING, Any, List, Optional

import httpx

from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIImageGenerationOptionalParams,
)
from litellm.types.utils import (
    ImageObject,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class DashscopeImageGenerationConfig(BaseImageGenerationConfig):
    """
    Configuration for Dashscope image generation.
    """

    DEFAULT_BASE_URL: str = "https://dashscope-intl.aliyuncs.com"
    IMAGE_GENERATION_ENDPOINT: str = "api/v1/services/aigc/multimodal-generation/generation"

    def get_supported_openai_params(
        self, model: str
    ) -> List[OpenAIImageGenerationOptionalParams]:
        """
        DashScope WAN 2.7 supported request parameters.

        Note: LiteLLM uses this allowlist to validate both OpenAI-style image params
        and provider-native passthrough params before request transformation.
        """
        return [
            "n",
            "size",
            "seed",
            "watermark",
            "thinking_mode",
            "enable_sequential",
            "color_palette",
        ]

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        supported_params = self.get_supported_openai_params(model)

        for k, v in non_default_params.items():
            if k in optional_params:
                continue

            if k in supported_params:
                optional_params[k] = v
            elif drop_params:
                pass
            else:
                raise ValueError(
                    f"Parameter {k} is not supported for model {model}. Supported parameters are {supported_params}. Set drop_params=True to drop unsupported parameters."
                )

        return optional_params

    def get_complete_url(
        self,
        api_base: Optional[str],
        api_key: Optional[str],
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: Optional[bool] = None,
    ) -> str:
        """
        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        complete_url: str = (
            api_base or get_secret_str("DASHSCOPE_API_BASE") or self.DEFAULT_BASE_URL
        )

        complete_url = complete_url.rstrip("/")
        if self.IMAGE_GENERATION_ENDPOINT:
            complete_url = f"{complete_url}/{self.IMAGE_GENERATION_ENDPOINT}"
        return complete_url

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> dict:
        final_api_key: Optional[str] = api_key or get_secret_str("DASHSCOPE_API_KEY")
        if not final_api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set")

        headers["Authorization"] = f"Bearer {final_api_key}"
        headers["Content-Type"] = "application/json"
        return headers

    def transform_image_generation_request(
        self,
        model: str,
        prompt: str,
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        """
        Transform the image generation request to DashScope's multimodal generation format.

        DashScope synchronous WAN 2.7 image generation expects:
        {
            "model": "wan2.7-image-pro",
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": "<prompt>"}]
                    }
                ]
            },
            "parameters": {...}
        }
        """
        request_body: dict = {
            "model": model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": prompt}],
                    }
                ]
            },
        }

        if optional_params:
            request_body["parameters"] = optional_params

        return request_body

    def transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        optional_params: dict,
        litellm_params: dict,
        encoding: Any,
        api_key: Optional[str] = None,
        json_mode: Optional[bool] = None,
    ) -> ImageResponse:
        """
        Transform DashScope WAN 2.7 synchronous image generation responses to ImageResponse.

        Success format:
        {
            "output": {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"image": "https://...", "type": "image"}
                            ]
                        }
                    }
                ],
                "finished": true
            },
            "usage": {
                "image_count": 1,
                "input_tokens": 10867,
                "output_tokens": 2,
                "size": "1488*704",
                "total_tokens": 10869
            },
            "request_id": "..."
        }

        Error format:
        {
            "request_id": "...",
            "code": "InvalidParameter",
            "message": "..."
        }
        """
        try:
            response_data = raw_response.json()
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error transforming image generation response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        if raw_response.status_code >= 400:
            error_code = (
                response_data.get("code", "DashScopeError")
                if isinstance(response_data, dict)
                else "DashScopeError"
            )
            error_message = (
                response_data.get("message", raw_response.text)
                if isinstance(response_data, dict)
                else raw_response.text
            )
            raise self.get_error_class(
                error_message=f"{error_code}: {error_message}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        if not model_response.data:
            model_response.data = []

        output = response_data.get("output", {})
        choices = output.get("choices", [])
        for choice in choices:
            message = choice.get("message", {})
            content = message.get("content", [])
            for content_item in content:
                if (
                    isinstance(content_item, dict)
                    and content_item.get("type") == "image"
                    and content_item.get("image")
                ):
                    model_response.data.append(
                        ImageObject(
                            url=content_item["image"],
                            b64_json=None,
                        )
                    )

        usage = response_data.get("usage", {})
        if usage:
            input_tokens = usage.get("input_tokens", 0)
            model_response.usage = ImageUsage(
                input_tokens=input_tokens,
                input_tokens_details=ImageUsageInputTokensDetails(
                    image_tokens=0,
                    text_tokens=input_tokens,
                ),
                output_tokens=usage.get("output_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
            )

        request_id = response_data.get("request_id")
        if request_id:
            model_response._hidden_params["request_id"] = request_id

        model_response._hidden_params["model"] = model

        return model_response
