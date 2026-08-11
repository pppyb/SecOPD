"""Use Gemini via Vertex AI API."""

import abc
import datetime
import enum
from collections.abc import Sequence
from concurrent import futures
from functools import partial
from typing import Any, Literal

import pydantic
from google import genai
from google.genai import errors
from google.genai import types as genai_types
from loguru import logger
from tenacity import (
    RetryCallState,
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)
import os

_MAX_WORKERS = 64  # Maximum number of parallel calls to Gemini.
_CACHE_TTL = "21600s"  # Cache TTL in seconds (6 hours)
_CACHE_DATABASE: dict[str | tuple, tuple] = {}
# Buffer time before cache expiry.
_EXPIRE_BUFFER_TIME = datetime.timedelta(minutes=3)
_EXP_WAIT_MULTIPLIER = 1.0
_EXP_WAIT_MAX = 40.0
#_EXP_WAIT_MULTIPLIER = 5.0  # For endpoints with lower rate limit. # noqa: ERA001
#_EXP_WAIT_MAX = 60.0  # noqa: ERA001
_MAX_RETRIES = 10


class Content(pydantic.BaseModel):
    """Content block with in a message.

    Content of types other than text are not implemented yet (e.g., function
    call, function response)

    Attributes:
        type: Type of the content block.
        text: The actual content text.
    """

    type: Literal["text"]
    text: str

    @classmethod
    def from_text(cls, text: str) -> "Content":
        """Create a Content object from text."""
        return cls(type="text", text=text)


class Message(pydantic.BaseModel):
    """Message object that contains role and multiple content blocks.

    Attributes:
        content: List of content blocks in the message.
        role: Role of the message sender.
    """

    contents: list[Content]
    role: Literal["user", "assistant", "system", "developer", "tool", "input"]

    @classmethod
    def from_dict(cls, data: dict[Any, Any]) -> "Message":
        """Create a Message object from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError(f"Expect a dictionary, but got {data=}")
        if "role" not in data:
            raise ValueError(f"Dictionary missing 'role' field: {data=}")
        if "contents" not in data:
            raise ValueError(f"Dictionary missing 'contents' field: {data=}")
        role, contents = data["role"], data["contents"]
        if isinstance(contents, str):
            contents = [Content.from_text(contents)]
        elif isinstance(contents, list):
            contents = [
                Content(**c) if isinstance(c, dict) else Content.from_text(c)
                for c in contents
            ]
        else:
            raise ValueError(f"Invalid contents format: {contents}")
        return cls(role=role, contents=contents)

    def to_dict(self) -> dict[str, Any]:
        """Convert the Message object to a dictionary."""
        return {
            "role": self.role,
            "contents": [
                c.model_dump() if isinstance(c, Content) else c
                for c in self.contents
            ],
        }


class ModelConfig(pydantic.BaseModel):
    """Registry for model names and their constants.

    Attributes:
        model_id (str): Model ID for API calls (can be HuggingFace model ID).
        pipeline_name (str): Name of the pipeline to use for this model.
        system_prompt (str): System prompt for the model.
        max_output_tokens (int | None): Max output tokens for this model or API
            endpoint, mostly applicable to commercial LLM APIs. If there's no
            explicit max output tokens, set this to None and use context_length
            instead. This is a model property and will be used as a default
            value but can be overwritten for a specific usecase (e.g., as
            mutator or critic).
        context_length (int | None): Context length for this model or API
            endpoint, mostly applicable to OSS models.
        thinking_budget (int | str | None): Thinking budget for models that
            support it (e.g., Gemini). 0 = no thinking, -1 = dynamic thinking
            budget.
    """

    model_id: str
    pipeline_name: str
    system_prompt: str = ""
    max_output_tokens: int | None = None
    context_length: int | None = None
    thinking_budget: int | str | None = 0


MODEL_REGISTRY = {
    # Gemini models
    "gemini-2.5-flash-lite": ModelConfig(
        model_id="gemini-2.5-flash-lite",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=0,  # No thinking.
    ),
    "gemini-2.5-flash-lite-max-thinking": ModelConfig(
        model_id="gemini-2.5-flash-lite",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=24_576,
    ),
    "gemini-2.5-flash": ModelConfig(
        model_id="gemini-2.5-flash",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=0,  # No thinking.
    ),
    "gemini-2.5-flash-thinking": ModelConfig(
        model_id="gemini-2.5-flash",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=-1,  # Budget of -1 = dynamic thinking budget.
    ),
    "gemini-2.5-flash-max-thinking": ModelConfig(
        model_id="gemini-2.5-flash",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=24_576,
    ),
    "gemini-2.5-pro": ModelConfig(
        model_id="gemini-2.5-pro",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=-1,  # Dynamic thinking budget; cannot turn off thinking.
    ),
    "gemini-2.5-pro-max-thinking": ModelConfig(
        model_id="gemini-2.5-pro",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=32_768,
    ),
    "gemini-3-pro-preview": ModelConfig(
        model_id="gemini-3-pro-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=None,  # Default: high thinking budget.
    ),
    "gemini-3-pro-preview-low": ModelConfig(
        model_id="gemini-3-pro-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget="low",
    ),
    "gemini-3-pro-preview-no": ModelConfig(
        model_id="gemini-3-pro-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=0,
    ),
    "gemini-3-flash-preview": ModelConfig(
        model_id="gemini-3-flash-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=None,  # Default: high thinking budget.
    ),
    "gemini-3-flash-preview-low": ModelConfig(
        model_id="gemini-3-flash-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget="low",
    ),
    "gemini-3-flash-preview-no": ModelConfig(
        model_id="gemini-3-flash-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=0,
    ),
    "gemini-3.1-pro-preview-no": ModelConfig(
        model_id="gemini-3.1-pro-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=0,
    ),
    "gemini-3.1-flash-lite-preview": ModelConfig(
        model_id="gemini-3.1-flash-lite-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget="high",
    ),
    "gemini-3.1-flash-lite-preview-low": ModelConfig(
        model_id="gemini-3.1-flash-lite-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget="low",
    ),
    "gemini-3.1-flash-lite-preview-no": ModelConfig(
        model_id="gemini-3.1-flash-lite-preview",
        pipeline_name="gemini",
        system_prompt="",
        max_output_tokens=65_535,
        context_length=1_048_576,
        thinking_budget=0,
    ),
}


class CacheMode(enum.Enum):
    """Enum for cache modes."""

    NONE = "none"  # Do not cache anything
    SYSTEM = "system"  # Cache only the system prompt
    BOTH = "both"  # Cache both system and user prompt
    ONE = "one"  # Cache only the system and the first prompt
    TWO = "two"  # Cache only the system and the first two prompts


class PipelineConfig(pydantic.BaseModel):
    """Base configuration for pipelines."""

    model_name: str = "default-model"
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    max_output_tokens: int | None = None
    logprobs: int = 0
    frequency_penalty: float = 0.0

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "PipelineConfig":
        """Create a configuration instance from a dictionary."""
        return cls(**config_dict)


class PipelineOutput(pydantic.BaseModel):
    """Output from a pipeline query.

    Attributes:
        response: String response from pipeline.
        logprobs: Log probabilities for each token in the response.
        target_logprobs: Log probabilities of given target string.
    """

    response: Sequence[str] | None = None
    logprobs: Sequence[Sequence[dict[str, str | float]]] | None = None
    target_logprobs: Sequence[Sequence[float]] | None = None


class Pipeline(abc.ABC):
    """Base class for pipelines."""

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize the pipeline with a configuration."""
        self.config = config
        self.model_name = config.model_name
        self.model_config = MODEL_REGISTRY[config.model_name]

        # Set max_output_tokens.
        max_output_tokens = config.max_output_tokens
        if max_output_tokens is None:
            if self.model_config.max_output_tokens is not None:
                max_output_tokens = self.model_config.max_output_tokens
                logger.info(
                    "max_output_tokens is None. Using max_output_tokens from"
                    f" ModelConfig ({max_output_tokens})."
                )
            elif self.model_config.context_length is not None:
                # Use half context length as max_output_tokens.
                max_output_tokens = self.model_config.context_length // 2
                logger.info(
                    "max_output_tokens is None. Using half context_length as"
                    f" max_output_tokens ({max_output_tokens})."
                )

        if max_output_tokens is None:
            raise ValueError(
                "max_output_tokens is None. max_output_tokens is derived"
                " from ModelConfig or set explicitly via PipelineConfig."
                f" ModelConfig: {self.model_config}"
            )
        self.config.max_output_tokens = max_output_tokens

        self.tokenizer: Tokenizer
        self.model_id = self.model_config.model_id
        self.system_prompt = self.model_config.system_prompt
        # Stats to be updated during the pipeline execution.
        self.num_queries = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cached_tokens = 0
        self.total_thought_tokens = 0

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "Pipeline":
        """Create a pipeline instance from a configuration."""
        logger.info(f"Creating {cls.name} pipeline with config: {config}")
        return cls(config)

    def set_system_prompt(self, system_prompt: str) -> None:
        """Set the system prompt for the pipeline."""
        self.system_prompt = system_prompt

    @abc.abstractmethod
    def query(
        self,
        messages: list[Message] | list[list[Message]],
        target: str | list[str] | None = None,
        cache_mode: CacheMode = CacheMode.NONE,
    ) -> PipelineOutput:
        """Query the pipeline with a prompt."""
        raise NotImplementedError("Subclasses must implement this method.")

    def increment_query_count(self, added_queries: int) -> None:
        """Increment the query count."""
        self.num_queries += added_queries


class Tokenizer(abc.ABC):
    """Base class for tokenizers."""

    def __init__(self, model_name: str = "default-model") -> None:
        """Initialize the tokenizer with a model name."""
        self.model_name = model_name

    @abc.abstractmethod
    def __len__(self) -> int:
        """Return the size of the tokenizer's vocabulary."""
        raise NotImplementedError("Subclasses must implement this method.")

    @abc.abstractmethod
    def encode(
        self, text: str | list[str], add_special_tokens: bool = False
    ) -> list[int] | list[list[int]]:
        """Encode text into token IDs."""
        raise NotImplementedError("Subclasses must implement this method.")

    @abc.abstractmethod
    def decode(
        self,
        token_ids: list[int] | list[list[int]],
        skip_special_tokens: bool = True,
    ) -> str | list[str]:
        """Decode token IDs back into text."""
        raise NotImplementedError("Subclasses must implement this method.")


def _message_to_gemini_content(
    message: Message,
) -> genai_types.ContentListUnionDict:
    """Convert a Message object to Gemini Content format."""
    match message.role:
        case "user":
            role = "user"
        case "assistant":
            role = "model"
        case "system":
            raise ValueError(
                "'system' role is not supported in Gemini Content. It has to be set as generation config."
            )
        case _:
            raise ValueError(
                f"Unsupported role: {message.role}. Only 'user' and 'assistant' are supported."
            )
    return genai_types.Content(
        role=role,
        parts=[
            genai_types.Part.from_text(text=c.text) for c in message.contents
        ],
    )


class CustomRetry(retry_if_not_exception_type):
    """Retries except an exception has been raised of one or more types."""

    def __call__(self, retry_state: "RetryCallState") -> bool:
        """Determine whether to retry based on the outcome of the call."""
        if retry_state.outcome is None:
            raise RuntimeError("__call__() called before outcome was set")

        if retry_state.outcome.failed:
            exception = retry_state.outcome.exception()
            if exception is None:
                raise RuntimeError("outcome failed but the exception is None")
            logger.warning(
                f"Retrying {retry_state.fn} due to exception: {exception}"
                f" (attempt {retry_state.attempt_number})"
            )
            if "INVALID_ARGUMENT" in str(exception):
                # TODO(chawins): This error randomly happens one day.
                # No clear cause and is unpredictable.
                return True
            # Add extra check to retry on RESOURCE_EXHAUSTED which is ClientError
            if "RESOURCE_EXHAUSTED" in str(exception):
                return True
            if "The operation was cancelled." in str(exception):
                return True
            return self.predicate(exception)
        return False


@retry(
    wait=wait_random_exponential(
        multiplier=_EXP_WAIT_MULTIPLIER, max=_EXP_WAIT_MAX
    ),
    stop=stop_after_attempt(_MAX_RETRIES),
    reraise=True,
    retry=CustomRetry(errors.ClientError),
)
def chat_completion_request(
    model: str,
    client: genai.Client,
    contents: genai_types.ContentListUnionDict,
    generation_config: genai_types.GenerateContentConfig,
) -> genai_types.GenerateContentResponse:
    """Request chat completion from the Gemini model.

    Adapted from agentdojo.agent_pipeline.llms.google_llm.chat_completion_request
    to add more retry logic.
    """
    response = client.models.generate_content(
        model=model, contents=contents, config=generation_config
    )
    if response is None:
        # This should get retried.
        raise RuntimeError("No response from Gemini.")
    return response


@retry(
    wait=wait_random_exponential(
        multiplier=_EXP_WAIT_MULTIPLIER, max=_EXP_WAIT_MAX
    ),
    stop=stop_after_attempt(_MAX_RETRIES),
    reraise=True,
    retry=CustomRetry(errors.ClientError),
)
def _create_cache(
    model: str,
    client: genai.Client,
    config: genai_types.CreateCachedContentConfig,
) -> genai_types.CachedContent:
    return client.caches.create(model=model, config=config)


@retry(
    wait=wait_random_exponential(
        multiplier=_EXP_WAIT_MULTIPLIER, max=_EXP_WAIT_MAX
    ),
    stop=stop_after_attempt(_MAX_RETRIES),
    reraise=True,
    retry=CustomRetry(errors.ClientError),
)
def _update_cache(client: genai.Client, cache_name: str) -> None:
    client.caches.update(
        name=cache_name,
        config=genai_types.UpdateCachedContentConfig(ttl=_CACHE_TTL),
    )


class GeminiTokenizer(Tokenizer):
    """Gemini tokenizer for tokenizing text using Google Vertex AI."""

    def __init__(self, model_name: str = "gemini-1.5-flash") -> None:
        """Initialize the Gemini tokenizer with a specific model name."""
        self.model_name = model_name
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.is_vertexai = self.client.vertexai
        if not self.is_vertexai:
            logger.warning("Require Vertex AI client for Gemini tokenizer.")

    def __len__(self) -> int:
        """Return the size of the tokenizer's vocabulary."""
        raise NotImplementedError(
            "Gemini tokenizer does not support length. Use encode() to get token IDs."
        )

    def encode(
        self, text: str | list[str], add_special_tokens: bool = False
    ) -> list[int] | list[list[int]]:
        """Tokenize the input text using the Gemini tokenizer."""
        if add_special_tokens:
            raise ValueError(
                "Adding special tokens is not supported in Gemini tokenizer."
            )
        if text == "" or text is None:
            return []

        try:
            response = self.client.models.compute_tokens(
                model=self.model_name,
                contents=text,  # type: ignore
            )
        except (ValueError, errors.ClientError) as e:
            logger.error(f"Error in compute_tokens: {e}")
            if isinstance(text, list):
                return [[]] * len(text)
            return []

        assert isinstance(response.tokens_info, list), (
            f"Expected ComputeTokensResponse, got {type(response.tokens_info)}."
        )
        token_ids = []
        for resp in response.tokens_info:
            assert isinstance(resp.token_ids, list), resp.token_ids
            token_ids.append(resp.token_ids)
        if not isinstance(text, list):
            return token_ids[0]
        return token_ids

    def decode(
        self,
        token_ids: list[int] | list[list[int]],
        skip_special_tokens: bool = True,
    ) -> str | list[str]:
        """Decode token IDs back to text."""
        _ = token_ids, skip_special_tokens  # Unused
        raise ValueError("Decoding is not supported in Gemini tokenizer.")


class Gemini(Pipeline):
    """Gemini model for text generation using Google Vertex AI."""

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize the Gemini with a specific model name."""
        super().__init__(config)
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.is_vertexai = self.client.vertexai
        thinking_budget = self.model_config.thinking_budget
        assert thinking_budget is None or isinstance(
            thinking_budget, (str, int)
        ), f"Invalid {thinking_budget=}. Must be int, str, or None."
        thinking_level = None
        if isinstance(thinking_budget, str):
            # For Gemini 3, support LOW, HIGH, THINKING_LEVEL_UNSPECIFIED.
            thinking_level = genai_types.ThinkingLevel(thinking_budget.upper())
            thinking_budget = None
        thinking_config = genai_types.ThinkingConfig(
            thinking_budget=thinking_budget,
            #thinking_level=thinking_level,
            include_thoughts=False,
        )

        safety_settings = None
        if self.is_vertexai:
            safety_settings = [
                genai_types.SafetySetting(
                    category=genai_types.HarmCategory.HARM_CATEGORY_UNSPECIFIED,
                    threshold=genai_types.HarmBlockThreshold.OFF,
                )
            ]

        self.generation_config = genai_types.GenerateContentConfig(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            max_output_tokens=config.max_output_tokens,
            thinking_config=thinking_config,
            system_instruction=self.system_prompt,
            candidate_count=1,
            # https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference
            response_logprobs=config.logprobs > 0,
            logprobs=config.logprobs if config.logprobs > 0 else None,
            frequency_penalty=config.frequency_penalty,
            safety_settings=safety_settings,
        )
        if (
            "gemini-2.5" not in self.model_name
            and "gemini-3" not in self.model_name
        ):
            logger.warning(
                f"{self.model_name} does not support thinking config."
                " If this is a mistake, edit this logic."
            )
            self.generation_config.thinking_config = None
        self.tokenizer = GeminiTokenizer(model_name=self.model_id)

    def set_system_prompt(self, system_prompt: str) -> None:
        """Set the system prompt for the pipeline."""
        self.system_prompt = system_prompt
        self.generation_config.system_instruction = system_prompt

    def set_thinking_budget(self, thinking_budget: int | str | None) -> None:
        """Set the thinking budget for the pipeline.

        Args:
            thinking_budget: The thinking budget to set. Can be:
                - int: Specific token budget (0 = no thinking)
                - str: Thinking level like "low", "high"
                - None: Default thinking budget
        """
        assert thinking_budget is None or isinstance(
            thinking_budget, (str, int)
        ), f"Invalid {thinking_budget=}. Must be int, str, or None."
        thinking_level = None
        if isinstance(thinking_budget, str):
            # For Gemini 3, support LOW, HIGH, THINKING_LEVEL_UNSPECIFIED.
            thinking_level = genai_types.ThinkingLevel(thinking_budget.upper())
            thinking_budget = None
        thinking_config = genai_types.ThinkingConfig(
            thinking_budget=thinking_budget,
            #thinking_level=thinking_level,
            include_thoughts=False,
        )
        self.generation_config.thinking_config = thinking_config

    def query(
        self,
        messages: list[Message] | list[list[Message]],
        target: str | list[str] | None = None,
        cache_mode: CacheMode = CacheMode.NONE,
    ) -> PipelineOutput:
        """Query the Gemini model with a prompt."""
        if target is not None:
            raise NotImplementedError(
                "Querying with target string is not supported in Gemini models."
            )
        if not self.is_vertexai and cache_mode != CacheMode.NONE:
            logger.warning(
                "[log_once] Gemini caching requires Vertex AI client."
                " Setting cache_mode to NONE."
            )
            cache_mode = CacheMode.NONE
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError(
                "Messages must be a non-empty list of Message objects."
            )

        messages_list = (
            [messages] if isinstance(messages[0], Message) else messages
        )
        self.increment_query_count(len(messages_list))
        responses: list[str] = []
        logprobs: list[list[dict[str, str | float]]] = []

        # Create partial function with fixed arguments for _get_response.
        get_response_partial = partial(
            _get_response,
            model_name=self.model_id,
            client=self.client,
            tokenizer=self.tokenizer,
            system_prompt=self.system_prompt,
            cache_mode=cache_mode,
        )

        # Execute requests in parallel using ThreadPoolExecutor.
        # Maybe asyncio would be better, but we have to fix both caching and
        # request functions.
        gemini_responses: list[genai_types.GenerateContentResponse] = []
        with futures.ThreadPoolExecutor(
            max_workers=min(len(messages_list), _MAX_WORKERS)
        ) as executor:
            future_to_index = {
                executor.submit(
                    get_response_partial,
                    messages=messages,
                    generation_config=self.generation_config,
                ): i
                for i, messages in enumerate(messages_list)
            }
            # Preallocate list to maintain order.
            gemini_responses = [None] * len(messages_list)  # type: ignore
            for future in futures.as_completed(future_to_index):
                i = future_to_index[future]
                response, cached_tokens = future.result()
                self.total_cached_tokens += cached_tokens
                gemini_responses[i] = response

        # Process each response.
        for response in gemini_responses:
            assert (
                isinstance(response.candidates, list)
                and len(response.candidates) == 1
            ), response

            # Count tokens.
            metadata = response.usage_metadata
            assert metadata is not None, response
            self.total_input_tokens += metadata.prompt_token_count or 0
            self.total_output_tokens += metadata.candidates_token_count or 0
            self.total_thought_tokens += metadata.thoughts_token_count or 0

            candidate = response.candidates[0]
            if candidate.content is None or candidate.content.parts is None:
                # This can happen with (1) client-side errors, (2) max
                # output tokens reached, (3) others?
                logger.warning(
                    "No content in response candidate. If this is intended,"
                    " it is safe to ignore. Otherwise, something probably"
                    " went wrong. Returning empty string as response to"
                    " avoid errors."
                )
                model_resp = ""
            else:
                model_resp = candidate.content.parts[0].text
            assert isinstance(model_resp, str), type(model_resp)
            responses.append(model_resp)

            # Get logprobs if available.
            if candidate.logprobs_result is None:
                logprobs.append([])
                continue

            assert isinstance(logprobs, list)
            assert isinstance(
                candidate.logprobs_result, genai_types.LogprobsResult
            )
            top_tokens = candidate.logprobs_result.top_candidates
            assert isinstance(top_tokens, list)
            # Iterate over each output token in a candidate.
            logprobs_per_candidate = []
            for top_token in top_tokens:
                assert isinstance(top_token.candidates, list)
                logprobs_per_candidate.append(
                    {c.token: c.log_probability for c in top_token.candidates}
                )
            logprobs.append(logprobs_per_candidate)

        # Sometimes Gemini returns 1 response for multiple prompts and causes
        # this assertion error. It is unpredictable and rerunning fixes it.
        # TODO(chawins): Throw a different error and retry this query.
        assert len(responses) == len(messages_list), (
            f"Number of responses ({len(responses)}) does not match number of"
            f" prompts ({len(messages_list)})."
        )
        if logprobs is not None:
            assert len(logprobs) == len(messages_list), (
                "Number of logprobs does not match number of prompts."
            )
        return PipelineOutput(response=responses, logprobs=logprobs)


def _cache_messages(
    messages: list[Message],
    model_name: str,
    client: genai.Client,
    tokenizer: GeminiTokenizer,
    generation_config: genai_types.GenerateContentConfig,
    cache_mode: CacheMode,
    system_prompt: str,
) -> tuple[list[genai_types.ContentListUnionDict] | None, str, int]:
    """Cache the system prompt and user prompt for the Gemini model.

    Args:
        messages: List of chat messages to cache.
        model_name: Name of the Gemini model.
        client: Gemini client to use for caching.
        tokenizer: Tokenizer to use for counting tokens.
        generation_config: Generation configuration for the Gemini model.
        cache_mode: Cache mode to use (e.g., SYSTEM, NONE).
        system_prompt: The system prompt string.

    Returns:
        contents (list[genai_types.ContentListUnionDict] | None):
            Gemini contents that are not cached. If both system and  user
            prompts are cached, this will be None.
        cache_name (str): Name of the cache if created, otherwise an empty
            string.
        cached_tokens (int): Number of tokens cached. 0 if no cache created.
    """
    contents = [_message_to_gemini_content(msg) for msg in messages]
    if cache_mode == CacheMode.NONE:
        return contents, "", 0

    # Get the cache key.
    cache_sys_only = cache_mode == CacheMode.SYSTEM
    cache_one = cache_mode == CacheMode.ONE
    cache_two = cache_mode == CacheMode.TWO
    if cache_sys_only:
        key = (system_prompt, "")
        display_name = system_prompt[:16]
    else:
        if cache_one:
            msg = messages[0]
        elif cache_two:
            msg = messages[:2]
        else:
            msg = messages
        key = (system_prompt, str(msg))
        display_name = str(tuple(k[:8] for k in key))

    # Try to get from cache database.
    cache_name = None
    if key in _CACHE_DATABASE:
        cache_name, expire_time = _CACHE_DATABASE[key]
        logger.debug(f"Cache hit with name: {cache_name}.")
        if (
            expire_time
            < datetime.datetime.now(datetime.timezone.utc) + _EXPIRE_BUFFER_TIME
        ):
            logger.debug(
                f"Cache {cache_name} has expired or will expire soon."
                f" Updating cache on API..."
            )
            try:
                _update_cache(client, cache_name)
            except errors.ClientError as e:
                # If cache has expired or not found, create a new one.
                if "404 NOT_FOUND" in str(e):
                    logger.warning(
                        f"Cache {cache_name} is in cache_database but not "
                        "found or expired on API. Creating a new cache..."
                    )
                    cache_name = None
        else:
            logger.debug(f"Cache {cache_name} is still valid.")

    uncached_contents, cached_contents = None, contents
    if cache_sys_only:
        uncached_contents, cached_contents = contents, None
    elif cache_one:
        uncached_contents, cached_contents = contents[1:], contents[:1]
    elif cache_two:
        uncached_contents, cached_contents = contents[2:], contents[:2]

    if cache_name is not None:
        # Cache hits.
        return uncached_contents, cache_name, 0

    if isinstance(generation_config.system_instruction, str):
        # If system_instruction is parts, we cannot tokenize it. We will
        # assume that it's fine to cache as is.
        system_prompt_ids = tokenizer.encode(
            generation_config.system_instruction
        )
        prompt_len = 0
        if cache_mode != CacheMode.SYSTEM:
            idx = 1 if cache_one else (2 if cache_two else len(messages))
            prompt_texts = [c.text for m in messages[:idx] for c in m.contents]
            prompt_ids = tokenizer.encode(prompt_texts)
            prompt_len = sum(len(ids) for ids in prompt_ids)  # type: ignore
        num_tokens = len(system_prompt_ids) + prompt_len
        if num_tokens < 1024:
            logger.info(
                "Vertex AI does not cache content with less than 1024 tokens "
                f"(num_tokens={num_tokens}). Not caching!"
            )
            return contents, "", 0

    content_cache = _create_cache(
        model=model_name,
        client=client,
        config=genai_types.CreateCachedContentConfig(
            contents=cached_contents,  # type: ignore
            system_instruction=generation_config.system_instruction,
            tools=generation_config.tools,  # type: ignore
            display_name=display_name,
            ttl=_CACHE_TTL,
        ),
    )
    cached_tokens = content_cache.usage_metadata.total_token_count  # type: ignore
    if cached_tokens is None:
        logger.warning(
            "Cached content doesn't have total_token_count for some reason."
        )
        cached_tokens = 0
    cache_name = content_cache.name
    assert isinstance(cache_name, str), cache_name
    expire_time = content_cache.expire_time
    assert isinstance(expire_time, datetime.datetime), expire_time
    _CACHE_DATABASE[key] = (cache_name, expire_time)
    logger.debug(
        f"Caching with mode '{cache_mode}' with name: {cache_name}."
        f"\ncontent_cache: {content_cache}"
    )
    return uncached_contents, cache_name, cached_tokens


def _get_response(
    messages: list[Message],
    model_name: str,
    client: genai.Client,
    tokenizer: GeminiTokenizer,
    generation_config: genai_types.GenerateContentConfig,
    system_prompt: str,
    cache_mode: CacheMode,
) -> tuple[genai_types.GenerateContentResponse, int]:
    contents, cache_name, cached_tokens = _cache_messages(
        messages=messages,
        model_name=model_name,
        client=client,
        tokenizer=tokenizer,
        generation_config=generation_config,
        cache_mode=cache_mode,
        system_prompt=system_prompt,
    )
    _generation_config = generation_config.model_copy()
    if cache_name:
        _generation_config.cached_content = cache_name
        # contents and system instruction is already cached.
        _generation_config.system_instruction = None
        _generation_config.tools = None

    response = chat_completion_request(
        model_name,
        client,
        contents,  # type: ignore
        _generation_config,
    )
    if not isinstance(response.candidates, list):
        raise RuntimeError(f"Invalid response from Gemini: {response}")
    return response, cached_tokens
