from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)

class DashscopeImageGenerationConfig(BaseImageGenerationConfig):
    """
    Configuration for Dashscope image generation.
    """

    DEFAULT_BASE_URL: str = "https://dashscope-intl.aliyuncs.com"
    IMAGE_GENERATION_ENDPOINT: str = "api/v1/services/aigc/multimodal-generation/generation"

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