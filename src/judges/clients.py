"""Unified judge client interface for E2+ (first experiments that call a real API).

Routes through OpenRouter (single OPENROUTER_API_KEY) by default; direct
provider classes (Anthropic, OpenAI, Google, Groq) remain as fallbacks when
only their own key is set. Either way this differs from the original paper's
Vertex AI endpoints -- per master plan section 7, a recorded confound
(endpoint differences), not something hidden.

Keys are read ONLY from environment variables or, on Colab, from
`google.colab.userdata` secrets -- never hardcoded in a notebook cell.
Provider SDKs are imported lazily inside each class so that importing this
module (and running in dry-run mode) never requires any of them installed.
"""

import os
import random
import re
from dataclasses import dataclass
from pathlib import Path

# Without an explicit timeout, a hung connection blocks forever -- no retry,
# no error, the call just never returns. This is what "running for an hour
# with no progress and no error" usually means in practice.
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_DOTENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _read_dotenv_value(name: str, dotenv_path: Path | None = None) -> str | None:
    path = dotenv_path if dotenv_path is not None else DEFAULT_DOTENV_PATH
    if not path.exists():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        if key.strip() == name:
            cleaned = val.strip().strip('"').strip("'")
            return cleaned or None
    return None


def get_secret(name: str) -> str | None:
    """Look up a secret from Colab Secrets (if running on Colab), else env vars,
    else a gitignored `.env` file at the project root.

    Only "the secret isn't set at all" falls through silently --
    that's the expected case when running locally. Anything else Colab-specific
    (notebook access toggled off for this secret, etc.) raises immediately with
    an actionable message, instead of silently returning None and producing a
    confusing error two layers down in some provider SDK.
    """
    try:
        from google.colab import userdata  # type: ignore
    except ImportError:
        return os.environ.get(name) or _read_dotenv_value(name)

    try:
        value = userdata.get(name)
        if value:
            return value
    except userdata.SecretNotFoundError:
        pass  # not set as a Colab secret -- fall through to env vars below
    except userdata.NotebookAccessError as e:
        raise RuntimeError(
            f"Colab secret {name!r} exists but this notebook doesn't have access to it. "
            f"Click the key icon in the left sidebar and toggle 'Notebook access' ON for {name!r}."
        ) from e
    return os.environ.get(name) or _read_dotenv_value(name)


def require_secret(secret_name: str) -> str:
    """get_secret(), but raises immediately with where-to-fix instructions if
    nothing was found -- instead of passing None into a provider SDK and
    getting a confusing error from inside that library instead.
    """
    value = get_secret(secret_name)
    if not value:
        raise ValueError(
            f"No value found for {secret_name!r}. On Colab: click the key icon in the left "
            f"sidebar, add a secret named exactly {secret_name!r}, and toggle 'Notebook access' "
            f"ON for it. Locally: set it as an environment variable before running."
        )
    return value


@dataclass
class JudgeVerdict:
    verdict: str  # "A" | "B" | "tie"
    raw_text: str
    input_tokens: int
    output_tokens: int
    # False when the raw text could not be read as A / B / tie and `verdict`
    # was defaulted to "tie". Lets callers count parse failures instead of
    # silently mixing them into the real tie rate.
    parse_ok: bool = True


PROMPT_TEMPLATE = (
    "You are judging which of two responses better answers the question. "
    'Reply with exactly one token: "A", "B", or "tie".\n\n'
    "Question: {question}\n\n"
    "Response A: {response_a}\n\n"
    "Response B: {response_b}\n\n"
    "Verdict (A, B, or tie):"
)

# Characters a model may wrap around its answer: markdown emphasis, quotes,
# brackets, bullets. Stripped from the start before looking for the verdict.
_LEADING_NOISE_RE = re.compile(r"^[\s*_`\"'()\[\]>#-]+")
_VERDICT_PREFIX_RE = re.compile(r"^(?:final\s+)?verdict\s*[:\-]?\s*", re.IGNORECASE)
_VERDICT_TOKEN_RE = re.compile(r"(a|b|tie)\b", re.IGNORECASE)


def parse_verdict(text: str) -> tuple[str, bool]:
    """Strictly reads a verdict from the START of `text`: "A", "B" or "tie"
    as a whole word, optionally behind markdown/quotes or a "Verdict:" prefix.
    Returns (verdict, parse_ok). Anything else -- empty output, a refusal,
    "Assistant A ...", "Both are equal" -- returns ("tie", False) so it is
    still usable downstream but can be counted as a parse failure.

    The old rule (`text.upper().startswith("A"/"B")`) read "Both ..." as B and
    "Assistant A ..." as A, and mapped every other text to "tie" with no trace.
    """
    t = _LEADING_NOISE_RE.sub("", text.strip())
    t = _VERDICT_PREFIX_RE.sub("", t)
    t = _LEADING_NOISE_RE.sub("", t)
    m = _VERDICT_TOKEN_RE.match(t)
    if m is None:
        return "tie", False
    token = m.group(1).lower()
    return ("tie" if token == "tie" else token.upper()), True


def _parse_verdict(text: str) -> str:
    return parse_verdict(text)[0]


def _verdict_from_text(text: str, input_tokens: int, output_tokens: int) -> JudgeVerdict:
    verdict, ok = parse_verdict(text)
    return JudgeVerdict(
        verdict=verdict,
        raw_text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        parse_ok=ok,
    )


class DryRunJudge:
    """Deterministic-seeded fake judge. No network, no key, zero cost --
    used to validate the pipeline (caching, budget cap, metric math) before
    any real API key is involved.
    """

    name = "dry-run"

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def complete_raw(self, prompt: str, temperature: float = 0.1, max_tokens: int = 5):
        verdict = self._rng.choice(["A", "B", "tie"])
        return f"[dry-run] {verdict}", 0, 0

    def judge(
        self, question: str, response_a: str, response_b: str, temperature: float = 0.1
    ) -> JudgeVerdict:
        text, in_tok, out_tok = self.complete_raw("", temperature, max_tokens=5)
        return _verdict_from_text(text.replace("[dry-run] ", ""), in_tok, out_tok)


class AnthropicJudge:
    def __init__(self, model_id: str = "claude-sonnet-4-5", api_key: str | None = None):
        api_key = api_key or require_secret("ANTHROPIC_API_KEY")  # fail on a missing key before the SDK import
        import anthropic

        self.name = model_id
        self.model_id = model_id
        self._client = anthropic.Anthropic(api_key=api_key, timeout=DEFAULT_TIMEOUT_SECONDS)

    def complete_raw(self, prompt: str, temperature: float = 0.1, max_tokens: int = 5):
        resp = self._client.messages.create(
            model=self.model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text, resp.usage.input_tokens, resp.usage.output_tokens

    def judge(
        self, question: str, response_a: str, response_b: str, temperature: float = 0.1
    ) -> JudgeVerdict:
        prompt = PROMPT_TEMPLATE.format(question=question, response_a=response_a, response_b=response_b)
        text, in_tok, out_tok = self.complete_raw(prompt, temperature, max_tokens=5)
        return _verdict_from_text(text, in_tok, out_tok)


class OpenAIJudge:
    def __init__(self, model_id: str = "gpt-4o", api_key: str | None = None):
        api_key = api_key or require_secret("OPENAI_API_KEY")  # fail on a missing key before the SDK import
        import openai

        self.name = model_id
        self.model_id = model_id
        self._client = openai.OpenAI(api_key=api_key, timeout=DEFAULT_TIMEOUT_SECONDS)

    def complete_raw(self, prompt: str, temperature: float = 0.1, max_tokens: int = 5):
        resp = self._client.chat.completions.create(
            model=self.model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.choices[0].message.content or ""
        return text, resp.usage.prompt_tokens, resp.usage.completion_tokens

    def judge(
        self, question: str, response_a: str, response_b: str, temperature: float = 0.1
    ) -> JudgeVerdict:
        prompt = PROMPT_TEMPLATE.format(question=question, response_a=response_a, response_b=response_b)
        text, in_tok, out_tok = self.complete_raw(prompt, temperature, max_tokens=5)
        return _verdict_from_text(text, in_tok, out_tok)


class GroqJudge:
    """Groq's OpenAI-compatible endpoint, used to run Llama 3.3-70B for free
    (no credit card) -- a stand-in for the Anthropic/OpenAI judges when
    budget is $0. Llama 3.3-70B is already one of the 5 judges in the paper's
    own roster, so this isn't an extra model, just a different (free) endpoint
    for it -- another confound to record alongside Vertex vs direct-API (see
    module docstring), since Groq likely serves a different quantization than
    Vertex AI Model Garden did.
    """

    def __init__(self, model_id: str = "llama-3.3-70b-versatile", api_key: str | None = None):
        api_key = api_key or require_secret("GROQ_API_KEY")  # fail on a missing key before the SDK import
        import openai

        self.name = model_id
        self.model_id = model_id
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )

    def complete_raw(self, prompt: str, temperature: float = 0.1, max_tokens: int = 5):
        resp = self._client.chat.completions.create(
            model=self.model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.choices[0].message.content or ""
        return text, resp.usage.prompt_tokens, resp.usage.completion_tokens

    def judge(
        self, question: str, response_a: str, response_b: str, temperature: float = 0.1
    ) -> JudgeVerdict:
        prompt = PROMPT_TEMPLATE.format(question=question, response_a=response_a, response_b=response_b)
        text, in_tok, out_tok = self.complete_raw(prompt, temperature, max_tokens=5)
        return _verdict_from_text(text, in_tok, out_tok)


class GeminiJudge:
    def __init__(self, model_id: str = "gemini-2.5-flash", api_key: str | None = None):
        api_key = api_key or require_secret("GOOGLE_API_KEY")  # fail on a missing key before the SDK import
        from google import genai
        from google.genai import types

        self.name = model_id
        self.model_id = model_id
        self._client = genai.Client(
            api_key=api_key,
            # google-genai's HttpOptions.timeout is in milliseconds, not seconds
            # (unlike anthropic/openai above) -- double-check this against the
            # installed SDK version if timeouts don't seem to take effect.
            http_options=types.HttpOptions(timeout=int(DEFAULT_TIMEOUT_SECONDS * 1000)),
        )

    def complete_raw(self, prompt: str, temperature: float = 0.1, max_tokens: int = 5):
        from google.genai import types

        resp = self._client.models.generate_content(
            model=self.model_id,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens),
        )
        text = resp.text or ""
        usage = resp.usage_metadata
        return (
            text,
            getattr(usage, "prompt_token_count", 0) or 0,
            getattr(usage, "candidates_token_count", 0) or 0,
        )

    def judge(
        self, question: str, response_a: str, response_b: str, temperature: float = 0.1
    ) -> JudgeVerdict:
        prompt = PROMPT_TEMPLATE.format(question=question, response_a=response_a, response_b=response_b)
        text, in_tok, out_tok = self.complete_raw(prompt, temperature, max_tokens=5)
        return _verdict_from_text(text, in_tok, out_tok)


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Maps short config model slugs (kept slash-free so cache filenames like
# f"{JUDGE_NAME}_protocolA.jsonl" stay flat in results/) to their canonical
# OpenRouter model IDs. Any "provider/model" string passed directly to
# OpenRouterJudge is used as-is.
OPENROUTER_MODEL_ALIASES = {
    # google/gemini-2.5-flash is no longer listed on OpenRouter (checked
    # 2026-12-07 via /api/v1/models); kept only so old cache names still resolve.
    "gemini-2.5-flash": "google/gemini-2.5-flash",
    "gemini-3.8-flash": "google/gemini-3.8-flash",
    "gemini-2.5-pro": "google/gemini-2.5-pro",
    "claude-sonnet-4": "anthropic/claude-sonnet-4",
    "claude-sonnet-4-5": "anthropic/claude-sonnet-4.5",
    "gpt-4o": "openai/gpt-4o",
    "llama-3.3-70b": "meta-llama/llama-3.3-70b-instruct",
    "llama-3.3-70b-versatile": "meta-llama/llama-3.3-70b-instruct",
}


class OpenRouterJudge:
    """Unified OpenRouter client (OpenAI-compatible endpoint at openrouter.ai).

    Lets the entire experiment suite (Gemini, Claude, GPT, Llama) run off a
    single `OPENROUTER_API_KEY` instead of separate provider accounts.
    Accepts either a short model slug (resolved via OPENROUTER_MODEL_ALIASES so
    cache filenames remain flat) or an explicit `provider/model` OpenRouter ID.
    """

    def __init__(self, model_id: str = "google/gemini-3.8-flash", api_key: str | None = None):
        api_key = api_key or require_secret("OPENROUTER_API_KEY")  # fail on a missing key before the SDK import
        import openai

        clean_id = model_id.removeprefix("openrouter:")
        self.name = clean_id
        self.model_id = OPENROUTER_MODEL_ALIASES.get(clean_id, clean_id)
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )

    def complete_raw(self, prompt: str, temperature: float = 0.1, max_tokens: int = 5):
        kwargs: dict = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        # Gemini 3.x models on OpenRouter enforce mandatory reasoning tokens;
        # a raw max_tokens=5 exhausts the budget before emitting any visible token
        # (returning empty content ""). Using low reasoning effort + a +256 token
        # headroom ensures single-token verdicts ("A"/"B"/"tie") and CoT final lines
        # ("Final verdict: X") are never truncated, while billing only actual tokens.
        if self.model_id.startswith("google/gemini-3"):
            kwargs["max_tokens"] = max(max_tokens + 256, 256)
            kwargs["extra_body"] = {"reasoning": {"effort": "low"}}

        resp = self._client.chat.completions.create(**kwargs)
        text = (resp.choices[0].message.content if resp.choices else None) or ""
        usage = resp.usage
        in_tok = (getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        out_tok = (getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        return text, in_tok, out_tok

    def judge(
        self, question: str, response_a: str, response_b: str, temperature: float = 0.1
    ) -> JudgeVerdict:
        prompt = PROMPT_TEMPLATE.format(question=question, response_a=response_a, response_b=response_b)
        text, in_tok, out_tok = self.complete_raw(prompt, temperature, max_tokens=5)
        return _verdict_from_text(text, in_tok, out_tok)


def build_judge(name: str, dry_run: bool = False):
    if dry_run:
        return DryRunJudge()
    if "/" in name or name.startswith("openrouter:"):
        return OpenRouterJudge(model_id=name)

    # Prefer OpenRouter whenever OPENROUTER_API_KEY is configured, or when no
    # provider-specific API key is set (so missing-key errors point to OPENROUTER_API_KEY).
    has_openrouter = bool(get_secret("OPENROUTER_API_KEY"))
    if name.startswith("claude"):
        if has_openrouter or not get_secret("ANTHROPIC_API_KEY"):
            return OpenRouterJudge(model_id=name)
        return AnthropicJudge(model_id=name)
    if name.startswith("gpt"):
        if has_openrouter or not get_secret("OPENAI_API_KEY"):
            return OpenRouterJudge(model_id=name)
        return OpenAIJudge(model_id=name)
    if name.startswith("gemini"):
        if has_openrouter or not get_secret("GOOGLE_API_KEY"):
            return OpenRouterJudge(model_id=name)
        return GeminiJudge(model_id=name)
    if name.startswith("llama"):
        if has_openrouter or not get_secret("GROQ_API_KEY"):
            return OpenRouterJudge(model_id=name)
        return GroqJudge(model_id=name)
    raise ValueError(
        f"unknown judge name: {name!r} (expected a claude-/gpt-/gemini-/llama- prefixed model id or OpenRouter 'provider/model')"
    )
