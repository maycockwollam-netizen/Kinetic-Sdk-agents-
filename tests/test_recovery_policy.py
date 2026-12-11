"""Unit tests for the agent-level recovery taxonomy (M4, finding R-5/R-8).

``kinetic_sdk/agent/recovery.py`` maps every failure class to ONE strategy:
permission rejection is never retried, cancellation is never resumed blindly,
checkpoint corruption aborts, and unknown failures never default to retry.
"""

from __future__ import annotations

from kinetic_sdk.agent import (
    RecoveryCategory,
    RecoveryStrategy,
    classify_exception,
    classify_tool_result,
    recovery_strategy,
    should_retry,
)
from kinetic_sdk.tool import ToolFailureCategory, ToolResult


def test_permission_rejection_is_never_retried():
    assert recovery_strategy(RecoveryCategory.PERMISSION_REJECTION) is RecoveryStrategy.NOOP
    assert not should_retry(RecoveryCategory.PERMISSION_REJECTION)


def test_cancellation_and_checkpoint_corruption_are_not_retried():
    assert not should_retry(RecoveryCategory.CANCELLATION)
    assert recovery_strategy(RecoveryCategory.CHECKPOINT_CORRUPTION) is RecoveryStrategy.ABORT
    assert not should_retry(RecoveryCategory.CHECKPOINT_CORRUPTION)
    assert recovery_strategy(RecoveryCategory.PROCESS_INTERRUPTION) is RecoveryStrategy.RESUME


def test_transient_and_provider_failures_are_retried():
    assert should_retry(RecoveryCategory.TRANSIENT_FAILURE)
    assert should_retry(RecoveryCategory.PROVIDER_FAILURE)
    assert not should_retry(RecoveryCategory.PERMANENT_FAILURE)


def test_unknown_category_is_conservative_noop():
    assert recovery_strategy("nonsense") is RecoveryStrategy.NOOP
    assert recovery_strategy(RecoveryCategory.UNKNOWN) is RecoveryStrategy.NOOP
    assert not should_retry("nonsense")


def test_classify_tool_result():
    assert classify_tool_result(ToolResult(output="ok")) is RecoveryCategory.TRANSIENT_FAILURE
    assert (
        classify_tool_result(ToolResult(error="e", failure_category=ToolFailureCategory.TRANSIENT))
        is RecoveryCategory.TRANSIENT_FAILURE
    )
    assert (
        classify_tool_result(ToolResult(error="e", failure_category=ToolFailureCategory.PERMANENT))
        is RecoveryCategory.PERMANENT_FAILURE
    )
    # unclassified error => generic tool failure (replan, not blind retry)
    assert classify_tool_result(ToolResult(error="boom")) is RecoveryCategory.TOOL_FAILURE


def test_classify_exception_maps_categories():
    assert classify_exception(TimeoutError()) is RecoveryCategory.PROVIDER_FAILURE
    assert classify_exception(ConnectionError()) is RecoveryCategory.PROVIDER_FAILURE

    class DeniedError(RuntimeError):
        pass

    assert classify_exception(DeniedError()) is RecoveryCategory.PERMISSION_REJECTION
    assert classify_exception(KeyboardInterrupt()) is RecoveryCategory.PROCESS_INTERRUPTION


def test_classify_exception_honours_llm_error_category():
    class FakeLLMError(RuntimeError):
        category = "transient"

    assert classify_exception(FakeLLMError()) is RecoveryCategory.PROVIDER_FAILURE

    class FakeLLMErrorPermanent(RuntimeError):
        category = "permanent_model_error"

    assert classify_exception(FakeLLMErrorPermanent()) is RecoveryCategory.PERMANENT_FAILURE


def test_asyncio_cancelled_is_a_deliberate_cancellation():
    class CancelledError(BaseException):
        pass

    assert classify_exception(CancelledError()) is RecoveryCategory.CANCELLATION