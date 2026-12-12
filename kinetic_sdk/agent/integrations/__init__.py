"""Agent Integration & Protocol (PR #209, MCP + A2A)."""
from kinetic_sdk.agent.integrations.integrations import (
    A2AAdapter,
    A2AMessage,
    ExternalValidation,
    IntegrationRegistry,
    MCPAdapter,
    ProtocolAdapter,
    validate_external,
)

__all__ = ["A2AAdapter", "A2AMessage", "ExternalValidation", "IntegrationRegistry",
           "MCPAdapter", "ProtocolAdapter", "validate_external"]
