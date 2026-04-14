from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)

from .transformation import DashscopeImageGenerationConfig

__all__ = [
    "DashscopeImageGenerationConfig",
]


def get_dashscope_image_generation_config(model: str) -> BaseImageGenerationConfig:
    return DashscopeImageGenerationConfig()
