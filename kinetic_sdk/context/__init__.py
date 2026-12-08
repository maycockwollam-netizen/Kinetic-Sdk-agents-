"""Context package: context-window management (Stage 2)."""

from kinetic_sdk.context.assembly import (
    assemble_request,
    build_system_prompt,
    classify_message,
    content_kind,
)
from kinetic_sdk.context.injection import InjectionGuard
from kinetic_sdk.context.manager import (
    ContextBudget,
    ContextManager,
    ContextSummarizer,
    LLMContextSummarizer,
    NoopContextManager,
    ProgressiveSummarizer,
    SimpleTruncateContextManager,
    StructuredSummary,
    SummarizingContextManager,
    ToolOutputCompressor,
    estimate_tokens,
)
from kinetic_sdk.context.tokens import (
    ProviderTokenCounter,
    RustTokenCounter,
    TiktokenCounter,
    default_token_counter,
)
from kinetic_sdk.context.validation import validate_messages, validate_state

__all__ = [
    "ContextManager",
    "ContextBudget",
    "ContextSummarizer",
    "LLMContextSummarizer",
    "NoopContextManager",
    "ProgressiveSummarizer",
    "StructuredSummary",
    "SimpleTruncateContextManager",
    "SummarizingContextManager",
    "ProviderTokenCounter",
    "RustTokenCounter",
    "TiktokenCounter",
    "default_token_counter",
    "ToolOutputCompressor",
    "InjectionGuard",
    "estimate_tokens",
    "validate_messages",
    "validate_state",
    "assemble_request",
    "build_system_prompt",
    "classify_message",
    "content_kind",
]
