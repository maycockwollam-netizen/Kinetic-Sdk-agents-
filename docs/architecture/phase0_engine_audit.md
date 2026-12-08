# Phase 0 — Engine-Based Architecture: Read-only Audit

- **Ngày:** 2026-12-08 (session mở đầu engine-based transformation)
- **HEAD được audit:** `579a9ecab23d7846df2a0d4d59c7b5cf06116a75` (branch `main`, shallow clone)
- **Phạm vi:** toàn bộ `kinetic_sdk/`, `tests/`, `pyproject.toml`, packaging (maturin + rust), CLI, server, docs.
- **Tính chất:** Phase 0 CHỈ ĐỌC. Không sửa code.

> Tài liệu này độc lập với `docs/architecture_upgrade_audit.md` (audit parity commit `a8f4cb7`)
> và `docs/adr/0001-shared-agent-orchestrator.md`. Ở đây chúng tôi audit với **mục tiêu
> engine-based modular architecture** — ranh giới trách nhiệm, dependency graph, coupling,
> circular dependency, public API surface.

---

## 1. Repository snapshot

| Mục | Giá trị |
| --- | --- |
| Remote | `https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-` |
| Branch | `main`, lên tới `origin/main`, working tree clean |
| HEAD | `579a9ecab23d7846df2a0d4d59c7b5cf06116a75` — merge PR #167 (shared agent orchestrator, ADR-0001) |
| Shallow | Có (`git rev-parse --is-shallow-repository` = true) |
| Package | `kinetic-agent-sdk==0.3.0` (pyproject); `__version__` trong `kinetic_sdk/__init__.py` = `0.2.0` (*bất nhất nhỏ — cần chú ý*) |
| Python runtime | 3.13.15 (sandbox); pyproject yêu cầu `>=3.10` |
| Build backend | maturin + PyO3 (`_kinetic_rs`, tiktoken + file utils) |
| CI | `.github/workflows/test.yml` (lint, typecheck, test matrix 3.10/3.11/3.12, integration non-blocking) |

### Baseline (chạy lại trong sandbox, extra `[dev,llm,tokens,ui]`)

| Công việc | Lệnh | Kết quả |
| --- | --- | --- |
| Test | `python -m pytest -q` | **1829 passed, 11 skipped, 13 deselected, 4 warnings** ✅ |
| Lint | `python -m ruff check kinetic_sdk tests` | **All checks passed** ✅ |
| Type check | `python -m mypy kinetic_sdk` | **1 error**: `kinetic_sdk/cli/main.py:437: Any? not callable [misc]` (pre-existing, ngoài phạm vi) |

> Lưu ý baseline: readme/AGENTS.md ghi ~1450 tests; snapshot hiện tại đã lớn hơn nhiều (1829).
> Báo cáo này lấy kết quả thực chạy trong sandbox làm baseline.

---

## 2. Module inventory — toàn bộ `kinetic_sdk/` (35 packages)

Số liệu LOC theo `find ... -name '*.py' | xargs wc -l` (không tính `__pycache__`).

| Package | LOC | Trách nhiệm hiện tại | Public API (qua `__init__.py`) | Dependencies (internal) | Consumers chính | Test files |
| --- | --- | --- | --- | --- | --- | --- |
| `agent/` | 5536 | Loop tool-calling sync+async, classifier, modes, budget, plan, verify, structured output, settings, stuck detector, effort, decision, shared orchestration helpers | `Agent`, `AsyncAgent`, `AgentMode`, `AgentResult`, `AgentSettings`, classify..., `RunBudget`, `Plan`, `AnswerVerifier`, `StuckDetector`, ... | context, conversation, event, hooks, llm, memory, observability, replay, secret, security, subagent, tool, verify | mọi nơi (root re-export), cli, server, subagent | 35+ |
| `ask_user/` | ~40 | Tool hỏi người dùng (human-in-the-loop) | `AskUserTool` | tool | cli (ask_handler) | — |
| `browser/` | 2309 | Playwright browser automation + egress | `BrowserTool` | conversation, llm, secret, tool, workspace | cli, agent (tool) | test_browser_* |
| `cli/` | 3934 | CLI: `kinetic`/`gow`, TUI (textual), secrets, plan mode | `main` entry | hầu hết mọi module | users (entry point) | test_cli_* (12+) |
| `codemap/` | 1000 | Codebase map builder + tree-sitter | `build_codebase_map`, `CodebaseMapTool`, `TreeSitterScanner`, ... | skills, tool, workspace | cli, agent (tool) | test_codemap* |
| `context/` | 1228 | Context window: compaction, token estimate, injection guard, optimizer | `ContextManager`, `SimpleTruncateContextManager`, `SummarizingContextManager`, `InjectionGuard`, `TiktokenCounter`, ... | conversation, event, llm, security (+`_kinetic_rs`) | agent, subagent | test_context_manager, test_injection_guard, ... |
| `conversation/` | 516 | Message state (Anthropic shape), persistence store, fork/rewind, sessions | `ConversationState`, `ConversationStore`, `JsonFileConversationStore`, `fork_store`, `rewind_state` | llm | agent, replay, context, server, cli | test_conversation*, test_conversation_store*, test_conversation_sessions |
| `eval/` | ~80 | Eval harness | `EvalCase`, `EvalRunner`, scorers | agent, observability | users | test_benchmark_harness |
| `event/` | ~120 | EventBus publish/subscribe | `EventBus` | — (zero internal dep) | 13 modules | test_event_bus |
| `files/` | 1642 | File tools + history + patch + search + snapshots | `FileTool`, `ApplyPatchTool`, `GlobTool`, `GrepTool`, `FileHistoryTool`, `GitSnapshotStore` | agent, git, subagent, tool, workspace | agent (tools), cli | test_files*, test_apply_patch*, test_search_tools, test_git_snapshot* |
| `git/` | 378 | GitTool | `GitTool`, `GitRunner` | secret, security, tool | agent (tool), profiles | test_git_tool |
| `hooks/` | ~200 | Lifecycle hooks | `Hook`, `HookRegistry`, `HookPoint`, `HookContext`, `HookResult` | event, llm, security, tool | agent, skills | test_hooks, test_confirmation* |
| `llm/` | 1568 | LLM client ABC + LiteLLM + async + registry + retry + usage | `LLMClient`, `LiteLLMClient`, `AsyncLiteLLMClient`, `FallbackLLMClient`, `LLMRegistry`, `UsageAccumulator`, ... | secret, security | agent + 17 module | test_llm*, test_litellm_client, test_async_llm_client, test_llm_registry, test_usage_tracking, test_run_budget |
| `mcp/` | 2148 | MCP client/server/transport/protocol/registry/adapter | `MCPClient`, `AsyncMCPClient`, `MCPServer`, `MCPServerConfig`, `MCPServerRegistry`, `MCPToolAdapter`, ... | secret, security, tool | plugin (docker_loader, runtime), cli, agent | test_mcp_* (10) |
| `memory/` | 1200 | Memory providers + search + tool + consolidation + vector | `MemoryProvider`, `InMemoryMemory`, `JsonFileMemory`, `VectorMemory`, `MemoryTool`, `MemoryConsolidator`, ... | llm, secret, security, tool | agent | test_memory, test_memory_consolidation, test_vector_memory |
| `observability/` | 1200 | Logger, metrics, OTel, trace, tracer, execution trace, routing metrics | `ConsoleObservabilityLogger`, `InMemoryObservabilityLogger`, `OTelObservabilityLogger`, `MetricsCollector`, `RunTrace`, `Tracer`, ... | event, routing, security | agent, eval, testing, cli | test_observability, test_otel_export, test_execution_trace, test_hierarchical_tracer, test_routing* |
| `plugin/` | 1716 | Plugin discovery/scan/load/registry/runtime/docker isolation | `PluginRegistry`, `PluginLoader`, `DockerPluginLoader`, `PluginManifest`, `StaticPluginScanner`, ... | mcp, security, skills, tool | agent, cli | test_plugin_* (8) |
| `profiles/` | ~70 | Preset config: dev/production | `dev_profile`, `production_profile` | context, git, llm, observability, security | users (no internal consumers) | test_profiles |
| `provider/` | 824 | Provider catalog + connection test + manager + profiles | `ProviderManager`, `ProviderSpec`, `ModelInfo`, `test_connection`, `ProfileManager`, ... | llm, security, web | cli/TUI, routing | test_provider_* |
| `replay/` | 940 | Replay/debug: recorder, store, deterministic replay, debugger, checkpoint resume | `ReplayRecorder`, `ReplayStore`, `ReplayDebugger`, `CheckpointManager`, `DeterministicToolReplay`, ... | agent, conversation, event, llm, security, tool | agent | test_replay |
| `routing/` | 420 | Model routing: mode, cost guard, router | `ModelRouter`, `CostGuard`, `classify_task_type`, `RoutingMode`, ... | provider | observability (routing_metrics), cli/TUI | test_routing |
| `secret/` | ~250 | Secret lifecycle: provider, registry, value | `SecretValue`, `SecretRegistry`, `SecretProvider`, `DictSecretProvider`, `EnvSecretProvider` | — (zero internal dep) | llm, mcp, git, agent, memory, browser | test_secret |
| `security/` | 650 | Permission policy, audit, redaction | `PermissionPolicy`, `AllowListPolicy`, `PermissivePolicy`, `RuleBasedPolicy`, `AuditLogger`, `InMemoryAuditLogger`, `JSONLAuditLogger`, `redact_secrets`, `redact_value` | tool | 21 module | test_security, test_rule_based_policy, test_policy_path_prefix, test_verifier_fail_closed |
| `server/` | 1274 | Agent-as-a-service REST + SSE + settings + static UI | `AgentServer`, `ServerSettings` | agent, conversation, event, workspace | users | test_server_* (8) |
| `skills/` | 1667 | Skill parse/load/registry/vet/zip/activation | `SkillRegistry`, `FileSystemSkillLoader`, `ZipSkillLoader`, `vet_skill`, `rank_skills`, `SkillActivationHook`, ... | hooks, llm, security, workspace | plugin, codemap, cli, subagent | test_skill* (8) |
| `subagent/` | 3746 | Delegation, budget, breaker, pool, orchestrator, recruiter, review, tree, filelock | `DelegateTool`, `AsyncDelegateTool`, `SubagentSpec`, `SpawnBudget`, `run_subagent`, `map_reduce_subagents`, `SubagentOrchestrator`, `produce_and_review`, `Workflow`, ... | agent, conversation, event, files, llm, security, skills, tool, workspace | agent, workflow, files | test_subagent_* (17) |
| `terminal/` | 551 | TerminalTool + docker wrapper | `TerminalTool`, `docker_exec_wrapper`, `docker_run_wrapper` | tool, workspace | agent (tool), workspace | test_standard_tools, test_docker_wrapper_hardening |
| `testing/` | 499 | Public test utilities | `MockLLMClient`, `MockTool`, `AsyncMockLLMClient`, `AsyncMockTool`, assertions | agent, llm, observability, tool | tests, users | test_testing_utils |
| `todo/` | 339 | Todo stores + tool | `TodoItem`, `TodoList`, `TodoStore`, `TodoReadTool`, `TodoWriteTool` | tool | agent (tool) | test_todo |
| `tool/` | 730 | Tool ABC + result + validation + cache + registry | `Tool`, `ToolResult`, `validate_tool_input`, `ToolCache`, `CachedTool`, `ToolRegistry`, capability enums | llm (retry_policy), security (policy), tool | 20 module | test_tool*, test_tool_cache, test_tool_validation, test_tool_recovery, test_tool_execution_policies, test_runtime_upgrade |
| `verify/` | ~60 | Verification contract schema | `VerificationEvidence`, `verification_schema` | — (zero internal dep) | agent, root re-export | test_verification_contract |
| `web/` | ~200 | WebFetchTool + SSRF guard | `WebFetchTool`, `WebFetchError`, `assert_public_settable` | security, tool | agent (tool), provider | test_web_fetch |
| `workflow/` | ~150 | Composition layer (Workflow) | `Workflow`, `WorkflowResult` | agent, subagent | users | test_workflow |
| `workflows/` | ~80 | Preset workflow patterns | `goal_completion_loop`, `iterative_refinement` | agent | users | test_workflow_presets |
| `workspace/` | 948 | Workspace base/manager/docker/k8s/remote | `Workspace`, `LocalWorkspace`, `DockerWorkspace`, `KubernetesWorkspace`, `RemoteAPIWorkspace`, `WorkspaceBase` | terminal | agent, files, skills, browser, server | test_workspace, test_docker_workspace, test_k8s_workspace |

Ngoài ra: `rust/src/lib.rs` (`_kinetic_rs`), `kpi_sdk/` (bench harness), `benchmarks/` (10 task + baseline.json), `examples/` (11 file), `scripts/`.

---

## 3. Dependency graph (mức top-module, sinh tự động bằng AST)

```
<root>      -> agent, conversation, event, llm, security, tool, verify
agent       -> context, conversation, event, hooks, llm, memory, observability, replay, secret, security, subagent, tool, verify
ask_user    -> ask_user, tool
browser     -> browser, conversation, llm, secret, tool, workspace
cli         -> <root>, agent, ask_user, cli, codemap, conversation, files, git, hooks, llm, mcp, memory, observability, provider, routing, secret, security, server, skills, terminal, testing, todo, tool, workspace
codemap     -> codemap, skills, tool, workspace
context     -> <root>, context, conversation, event, llm, security
conversation-> conversation, llm
eval        -> agent, eval, observability
event       -> event
files       -> <root>, agent, files, git, subagent, tool, workspace
git         -> git, secret, security, tool
hooks       -> event, hooks, llm, security, tool
llm         -> llm, secret, security
mcp         -> mcp, secret, security, tool
memory      -> <root>, llm, memory, secret, security, tool
observability-> event, observability, routing, security
plugin      -> <root>, mcp, plugin, security, skills, tool
profiles    -> context, git, llm, observability, profiles, security
provider    -> llm, provider, security, web
replay      -> agent, conversation, event, llm, replay, security, tool
routing     -> provider, routing
secret      -> secret
security    -> security, tool
server      -> agent, conversation, event, server, workspace
skills      -> hooks, llm, security, skills, workspace
subagent    -> agent, conversation, event, files, llm, security, skills, subagent, tool, workspace
terminal    -> terminal, tool, workspace
testing     -> agent, llm, observability, testing, tool
todo        -> todo, tool
tool        -> llm, security, tool
verify      -> verify
web         -> security, tool, web
workflow    -> agent, subagent
workflows   -> agent, workflows
workspace   -> terminal, workspace
```

### 3.1 Circular dependency findings (SCC, mức top-module)

| # | SCC | Chi tiết | Bản chất quan sát |
| --- | --- | --- | --- |
| C1 | `llm → security → tool → llm` | `tool/registry.py` import `llm.retry_policy` + `security.policy` (top-level); `llm/retry_policy.py` → `llm.client`; `llm/client.py` → `security.redact`; `security/audit.py` → `tool.base` | Coupling logic 3 chiều. **Không phá import-time** (xác minh bằng fresh-process import: cả 3 module import OK) vì các vòng chỉ đi qua symbol dùng lúc runtime, nhưng rất dễ vỡ khi sắp xếp import thay đổi |
| C2 | `terminal ↔ workspace` | `terminal/tool.py` → `workspace.base` (top-level); `workspace/docker_workspace.py` → `terminal.docker` (top-level); `terminal/__init__` import cả `terminal.tool` lẫn `terminal.docker`; `workspace/__init__` import `docker_workspace` | Coupling 2 chiều thật giữa 2 package. Không vỡ vì thứ tự import may mắn, nhưng là ứng viên đáng refactor |
| C3 | `<root> → agent → … → replay/subagent/files/context` | `<root>/__init__` → `agent`; `agent` → `replay/checkpoint` (import `agent` **chỉ** trong function + TYPE_CHECKING — an toàn), `agent` → `subagent`/`files`/`context`; `replay/checkpoint.py` L305 etc import `agent.agent` trong function → quay về `agent` | Chu trình "thần kinh trung tâm": mọi thứ quay quanh `agent`. Nhờ deferred import nên chạy được, nhưng là dấu hiệu `agent` đang ôm quá nhiều trách nhiệm |

**Kết luận:** C1, C2, C3 đều **không gây ImportError lúc runtime** (đã chạy thử import từng module trong process mới — tất cả OK). Chúng là **coupling nặng / cycle logic**, là mục tiêu giảm dần trong Phase 4, không phải lỗi đang chặn hoạt động.

### 3.2 Cross-engine internal imports (module này import submodule nội bộ của module khác)

Nhóm đáng chú ý (danh sách đầy đủ ở `/tmp/import_analysis.txt`):

- `files/` import `subagent.exceptions`, `subagent.filelock`, `subagent.delegation` → **files phụ thuộc subagent** (dùng FileLock cho apply-patch/history). FileLock thực ra là utility khóa file trên workspace, không phải logic subagent.
- `subagent.filelock` import `workspace.manager` → subagent phụ thuộc workspace.
- `plugin/` import `mcp.*` (docker_loader/runtime), `skills.*` (manifest/vet/scanner) — plugin dựng lại trên MCP transport + skill vetting.
- `browser.tool` import `workspace.docker_workspace` (dùng Docker cho browser sandbox).
- `observability.routing_metrics` import `routing.router` (telemetry dùng type của routing).
- `context.tokens` import `_kinetic_rs` (extension Rust qua `kinetic_sdk` root).
- `provider.catalog` import `web.tool` (`assert_public_settable` SSRF guard tái dùng).
- `cli/` import từ gần như mọi module (được kỳ vọng — CLI là nơi lắp ráp).
- `testing/` import `agent/llm/observability/tool` (public test utilities — được kỳ vọng).

### 3.3 Các module trùng/đan trách nhiệm

1. **Docker logic rải 3 nơi:** `terminal/docker.py` (wrapper runtime), `workspace/docker_workspace.py` (Workspace container), `plugin/docker_loader.py` (plugin sandbox), + `browser/egress.py` (network egress). Giải pháp hướng tới: **Docker Engine** là nơi sở hữu wrapper runtime; workspace/plugin/browser dùng qua public API.
2. **Checkpoint trùng tên/vai trò:** `conversation/checkpoint.py` (`fork_store`/`rewind_state`) vs `replay/checkpoint.py` (`CheckpointManager` resume run). Hai mục đích khác nhau nhưng cùng concept "checkpoint".
3. **Classifier 2 nơi:** `agent/classifier.py` (in-loop FLASH/MAX) vs `routing/classify_task_type` (chọn model ở tầng provider). Khác mục đích, giữ tách biệt có chủ đích.
4. **Verify tách mảnh:** `verify/models.py` (contract), `agent/verifier.py` (`LLMAnswerVerifier`), `agent/planning.py` (`AnswerVerifier`) — cùng "verification" concept.
5. **workflow vs workflows:** `workflow/` (composition layer, subagent-heavy) vs `workflows/` (loop preset, agent-run heavy). Tên gần gây nhầm.
6. **Token counting:** `context/tokens.py` (`TiktokenCounter`, `ProviderTokenCounter`) + `_kinetic_rs` (Rust BPE). Hợp nhất được nhưng không gấp.
7. **ProfileStore/ProfileManager:** `llm/registry.py` (LLMProfile, ProfileStore) vs `provider/profiles.py` (ProviderProfile, ProfileManager) — wrapper chồng nhau ở tầng provider.

---

## 4. Public API / Backward-compatibility surface

### 4.1 Root `kinetic_sdk/__init__.py` (bắt buộc giữ nguyên)

`Agent, AgentMode, AgentResult, AllowListPolicy, AsyncAgent, AsyncLLMClient, ConversationState, Event, EventBus, LLMClient, LLMResponse, PermissionDecision, PermissionPolicy, PermissivePolicy, StreamEvent, Tool, ToolCall, ToolResult, VerificationEvidence, verification_schema, __version__`

### 4.2 Compatibility path đã tồn tại

- `kinetic_sdk.workspace.Workspace` là alias **giữ cho cũ** của `LocalWorkspace` (đã nêu trong docstring).
- `kinetic_sdk.llm` re-export `LLMClient` từ `llm/client.py`; `kinetic_sdk.agent` re-export nhiều thứ.
- `kinetic_sdk.testing` là module public re-export từ `_helpers`? (không — testing/ là package riêng).
- Entry points CLI: `kinetic`, `gow` → `kinetic_sdk.cli.main:main`.

### 4.3 Mức độ dùng public imports (proxy: grep trong tests + examples)

`tests/` dùng rất nhiều đường dẫn cũ (`from kinetic_sdk.agent import Agent`, `from kinetic_sdk.tool import ToolResult`, `from kinetic_sdk.security import ...`). Mọi re-export mới phải giữ đúng các đường này. **Compatibility layer là BẮT BUỘC** nếu đổi thư mục.

---

## 5. Engine ownership mapping (đề xuất cho Phase 1)

Dựa trên code thực tế (không áp đặt sơ đồ):

| Engine (đề xuất) | Package hiện tại gom vào | Lý do |
| --- | --- | --- |
| **Agent Engine** | `agent/` + `conversation/` + `hooks/` | Loop, lifecycle, state, session, checkpoint, hooks đều là vòng đời agent |
| **Execution Engine** | `tool/registry.py` (hạt giống) + phần execute trong `agent` *(tách sau, rủi ro cao)* | Orchestration execution thực sự nằm trong `_execute_one`; trình sắp xếp/dependency/cache/validation ở `tool/` |
| **LLM Engine** | `llm/` | Request lifecycle, streaming, token usage, retry |
| **Provider Engine** | `provider/` + `routing/` | Catalog, discovery, profiles, cost, route model |
| **Workspace Engine** | `workspace/` | Filesystem abstraction, scoped root, container workspaces |
| **Docker Engine** | `terminal/docker.py` (+ tách phần runtime khỏi `docker_workspace`/`docker_loader`) | Runtime/container lifecycle |
| **Security Engine** | `security/` + `secret/` | Policy/audit/redact + credential lifecycle |
| **Browser Engine** | `browser/` | Lifecycle, automation, session, egress |
| **MCP Engine** | `mcp/` | Client/server/transport/registry/adapter/resources/prompts |
| **Memory Engine** | `memory/` | Storage, retrieval, index, consolidation |
| **Context Engine** | `context/` | Budget, token, compaction, injection |
| **Subagent Engine** | `subagent/` (trừ `filelock` — xem Finding) | Delegation, pool, orchestrator, budget guard |
| **Plugin Engine** | `plugin/` | Discovery, vetting, load, runtime |
| **Skills Engine** | `skills/` | Discovery, metadata, ranking, activation |
| **Observability Engine** | `observability/` | Logs, metrics, traces, OTel |
| **Event Engine** | `event/` | Mature, giữ nguyên cải thiện nhẹ |

### Subsystem / Tool layer (không tách import — gom logic tool)

`:git/`, `:files/`, `:terminal/tool.py`, `:web/`, `:ask_user/`, `:todo/`, `:codemap/`
→ hoạt động như **"standard tool farm"** (cung cấp Tool cho Agent Engine); giữ package riêng, chỉ chuẩn hóa contract.

### Shared contracts / utilities (không phải Engine)

`:tool/` (Tool ABC + ToolResult + validation — 20 module dùng), `:event/` (EventBus), `:secret/` (SecretValue/Registry — 13 module dùng), `:verify/`.

### Điểm đặc biệt cần cân nhắc

- `:profiles/` → helper utility (trả kwargs cho `Agent`), không phải Engine.
- `:eval/`, `:testing/`, `:replay/` → subsystem phát triển độc lập (dev tooling).
- `:server/`, `:cli/` → lớp lắp ráp (adapter), không chứa business logic.

### Deferred (Phase 4+): tách Execution Engine khỏi `agent/`

Rủi ro cao nhất (đụng lõi loop). CHỈ làm sau khi các Engine khác ổn định và có architecture test ngăn chặn.

---

## 6. Kết luận Phase 0

1. Repository là một **monolith hướng module**: 35 module, `agent/` là trung tâm (5536 LOC) với `async_agent` (~clone sync), nhưng đã có rất nhiều ranh giới rõ (llm, mcp, memory, context, skills, plugin, subagent, security...).
2. **3 cycle logic** (C1 llm↔security↔tool, C2 terminal↔workspace, C3 xoay quanh agent) — không phá runtime nhưng cần ghi nhận cho Phase 4.
3. **Không có module nào nên bị xóa vì "thừa"**; nhưng có **4-6 chỗ trùng/đan trách nhiệm** cần hợp nhất có chủ đích (Docker rải 3 nơi, checkpoint 2 nơi, verify 3 mảnh, workflow đôi).
4. **Public API surface** tập trung ở root + 35 `__init__.py` module — đây là compatibility contract bắt buộc giữ.
5. **Cơ hội tách Engine an toàn (ít rủi ro)**: memory, context, skills, git, event, secret, verify, provider+routing. **Rủi ro cao**: có Execution Engine tách khỏi agent.

Trạng thái: **Đã audit** (module inventory, dependency graph, circular dep, public API). Chưa thiết kế chi tiết (Phase 1). Chưa implement (Phase ≥2).