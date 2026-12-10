"""Optional-dependency resilience (LLM Engine, Phase G).

The SDK must import and function for the parts that don't need ``litellm``
even when the package is absent, and ``LiteLLMClient`` must fail with a clear
``ImportError`` instead of a cryptic one. These are deterministic sub-process
checks because this environment installs the ``[llm]`` extra.
"""

from __future__ import annotations

import subprocess
import sys

_SCRIPT = r"""
import builtins, sys

_real_import = builtins.__import__
def _block_litellm(name, *args, **kwargs):
    if name.split('.')[0] == 'litellm':
        raise ImportError("No module named 'litellm'")
    return _real_import(name, *args, **kwargs)
builtins.__import__ = _block_litellm
sys.modules.pop('litellm', None)

# The shared contract / taxonomy / capabilities modules never touch litellm.
import kinetic_sdk.llm.errors as errors
import kinetic_sdk.llm.capabilities as caps
assert caps.model_capabilities('openai/gpt-4o').supports_vision is True
assert errors.RateLimitError().retryable is True
print('modules-ok')

# Constructing LiteLLMClient without litellm must raise a CLEAR ImportError.
from kinetic_sdk.llm.client import LiteLLMClient
try:
    LiteLLMClient(model='openai/gpt-4o')
    print('UNEXPECTED-NO-ERROR')
except ImportError as exc:
    assert 'litellm' in str(exc), str(exc)
    print('clear-import-error-ok')
"""


def test_import_and_clear_error_without_litellm() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "modules-ok" in result.stdout, result.stdout + result.stderr
    assert "clear-import-error-ok" in result.stdout, result.stdout + result.stderr
    assert "UNEXPECTED-NO-ERROR" not in result.stdout
    assert result.returncode == 0, result.stderr