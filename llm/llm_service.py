import logging
import os
from dataclasses import dataclass
from typing import Optional

from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError

logger = logging.getLogger(__name__)


# ==========================================
# Response Model
# ==========================================

@dataclass(slots=True)
class LLMResponse:
    answer: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


# ==========================================
# LLM Service
# ==========================================

class LLMService:
    """
    Wrapper around Hugging Face Inference Providers (chat completions API).

    IMPORTANT: not every model on the Hub is deployed as a "conversational"
    (chat) model behind the router. If you get:
        "The requested model 'X' is not a chat model."
    it means that model only supports plain text-generation, or isn't
    deployed on any provider that speaks the chat schema. Pick a model
    that is explicitly listed as chat-compatible for the provider you use,
    e.g. on the model's Hub page under "Inference Providers".
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "meta-llama/Llama-3.1-8B-Instruct",
        provider: str = "auto",
        temperature: float = 0.2,
        max_tokens: int = 512,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        token = api_key or os.getenv("HF_API_KEY")
        if not token:
            raise ValueError("HF_API_KEY missing. Add it to your .env file.")

        # provider="auto" lets HF pick an available provider for the model.
        # You can also pin one explicitly, e.g. provider="together" / "fireworks-ai" / "hf-inference"
        self.client = InferenceClient(
            model=self.model,
            token=token,
            provider=provider,
        )

        logger.info("Loaded LLM: %s (provider=%s)", self.model, provider)

    def generate(self, prompt: str) -> LLMResponse:
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            answer = completion.choices[0].message.content.strip()
            usage = getattr(completion, "usage", None)

            return LLMResponse(
                answer=answer,
                model=self.model,
                prompt_tokens=getattr(usage, "prompt_tokens", 0),
                completion_tokens=getattr(usage, "completion_tokens", 0),
                total_tokens=getattr(usage, "total_tokens", 0),
            )

        except HfHubHTTPError as exc:
            logger.exception("HF Inference API rejected the request")
            if "not a chat model" in str(exc):
                raise RuntimeError(
                    f"Model '{self.model}' is not deployed as a chat/conversational "
                    "model on the selected provider. Check the model's page on "
                    "huggingface.co under 'Inference Providers' for a chat-compatible "
                    "option, or switch to a known chat model "
                    "(e.g. 'meta-llama/Llama-3.1-8B-Instruct', 'Qwen/Qwen2.5-7B-Instruct')."
                ) from exc
            raise RuntimeError(f"LLM Error: {exc}") from exc

        except Exception as exc:
            logger.exception("LLM generation failed")
            raise RuntimeError(f"LLM Error: {exc}") from exc
