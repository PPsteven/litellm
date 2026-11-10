"""Transform requests and responses for DashScope multimodal embeddings."""

from collections.abc import Mapping, Sequence
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse, PromptTokensDetailsWrapper, Usage

from ..common_utils import DashScopeError

DEFAULT_API_BASE: Final = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"
)
_CONTENT_BLOCK: Final = TypeAdapter(Mapping[str, object])
_CONTENT_BLOCKS: Final = TypeAdapter(Sequence[Mapping[str, object]])


class _TokenDetails(BaseModel):
    model_config = ConfigDict(frozen=True)
    image_tokens: int | None = None
    text_tokens: int | None = None


class _MultimodalUsage(BaseModel):
    model_config = ConfigDict(frozen=True)
    input_tokens: int = 0
    total_tokens: int | None = None
    image_tokens: int | None = None
    input_tokens_details: _TokenDetails | None = None


class _Embedding(BaseModel):
    model_config = ConfigDict(frozen=True)
    index: int | None = None
    embedding: tuple[float, ...] = ()


class _Output(BaseModel):
    model_config = ConfigDict(frozen=True)
    embeddings: tuple[_Embedding, ...] = ()


class _MultimodalResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    output: _Output = _Output()
    usage: _MultimodalUsage | None = None
    request_id: str | None = None
    code: str | None = None
    message: str | None = None


class DashScopeMultimodalEmbeddingConfig(BaseEmbeddingConfig):
    @staticmethod
    def is_multimodal_embedding(model: str) -> bool:
        base: Final = model.rsplit("/", 1)[-1].lower()
        return any(keyword in base for keyword in ("multimodal", "vl", "vision"))

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base interface requires a list
        return ["dimensions"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool = False,
    ) -> dict[str, object]:  # mutable-ok: base interface requires a dict
        return {
            **optional_params,
            **({"dimension": non_default_params["dimensions"]} if "dimensions" in non_default_params else {}),
        }

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: base interface requires a dict
        resolved_key: Final = api_key if api_key is not None else get_secret_str("DASHSCOPE_API_KEY")
        if resolved_key is None:
            raise ValueError(
                "DashScope API key is required. Set 'DASHSCOPE_API_KEY' env var or pass api_key explicitly."
            )
        return {"Content-Type": "application/json", "Authorization": f"Bearer {resolved_key}", **headers}

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        user_base: Final = get_secret_str("DASHSCOPE_API_BASE")
        if user_base:
            return user_base
        if not api_base or "/compatible-mode/" in api_base:
            return DEFAULT_API_BASE
        base: Final = api_base.rstrip("/")
        if base.endswith("/multimodal-embedding"):
            return base
        return f"{base}/services/embeddings/multimodal-embedding/multimodal-embedding"

    def _normalize_content_block(self, block: Mapping[str, object]) -> Mapping[str, object]:
        if block.get("type") == "text":
            return {"text": block.get("text", "")}
        if block.get("type") != "image_url":
            return block
        image_url: Final = block.get("image_url", {})
        return {
            "image": image_url
            if isinstance(image_url, str)
            else _CONTENT_BLOCK.validate_python(image_url).get("url", "")
        }

    def _normalize_content_blocks(self, content: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
        return [self._normalize_content_block(block) for block in content]

    def _normalize_input_item(self, item: object) -> Mapping[str, object]:
        if isinstance(item, str):
            return {"text": item}
        if isinstance(item, list):
            blocks: Final = self._normalize_content_blocks(_CONTENT_BLOCKS.validate_python(item))
            return blocks[0] if len(blocks) == 1 else {"content_list": blocks}
        return _CONTENT_BLOCK.validate_python(item)

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> dict[str, object]:  # mutable-ok: base interface requires a dict
        inputs: Final[Sequence[object]] = input if isinstance(input, list) else [input]
        parameters: Final = {
            key: optional_params[key] for key in ("dimension", "output_type") if key in optional_params
        }
        return {
            "model": model,
            "input": {"contents": [self._normalize_input_item(item) for item in inputs]},
            **({"parameters": parameters} if parameters else {}),
        }

    def transform_embedding_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: EmbeddingResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        request_data: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> EmbeddingResponse:
        try:
            response: Final = _MultimodalResponse.model_validate_json(raw_response.text)
        except ValueError as error:
            raise DashScopeError(
                status_code=raw_response.status_code, message=f"Failed to parse DashScope response as JSON: {error}"
            ) from error
        logging_obj.post_call(  # pyright: ignore[reportUnknownMemberType]  # upstream logging method is untyped
            input=request_data.get("input"),
            api_key=api_key,
            additional_args={"complete_input_dict": request_data},
            original_response=raw_response.text,
        )
        if response.code is not None:
            raise DashScopeError(status_code=raw_response.status_code, message=response.message or raw_response.text)
        embeddings: Final = [
            {
                "object": "embedding",
                "index": embedding.index if embedding.index is not None else index,
                "embedding": list(embedding.embedding),
            }
            for index, embedding in enumerate(response.output.embeddings)
        ]
        usage: Final = response.usage or _MultimodalUsage()
        details: Final = usage.input_tokens_details
        image_tokens: Final = details.image_tokens if details is not None else usage.image_tokens
        text_tokens: Final = (
            details.text_tokens if details is not None else usage.input_tokens if image_tokens is not None else None
        )
        input_tokens: Final = usage.input_tokens + (image_tokens or 0) if details is None else usage.input_tokens
        reported_total: Final = usage.total_tokens if usage.total_tokens is not None else usage.input_tokens
        total_tokens: Final = (
            max(reported_total, input_tokens) if details is None and image_tokens is not None else reported_total
        )
        return model_response.model_copy(
            update={
                "object": "list",
                "data": embeddings,
                "model": model,
                "usage": Usage(
                    prompt_tokens=input_tokens,
                    completion_tokens=0,
                    total_tokens=total_tokens,
                    prompt_tokens_details=(
                        PromptTokensDetailsWrapper(image_tokens=image_tokens, text_tokens=text_tokens)
                        if image_tokens is not None or text_tokens is not None
                        else None
                    ),
                ),
                **({"id": response.request_id} if response.request_id is not None else {}),
            }
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, str] | httpx.Headers
    ) -> BaseLLMException:
        return DashScopeError(status_code=status_code, message=error_message, headers=httpx.Headers(headers))
