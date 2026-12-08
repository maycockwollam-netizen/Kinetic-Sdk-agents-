# KINETIC Agent Core — Architecture Upgrade Report (2026-12-08)

Quy trình: **Deep Audit → Architecture Design → Incremental Refactoring → Verification**
Học có chọn lọc từ OpenCode (DecisionClient, Session Runner) và OpenHands
(Agent/Conversation/Workspace/Executor separation) — **không clone**.

Trạng thái định danh khi làm việc:
- Repo: `https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-`
- Branch: `main` — Commit baseline: `a8f4cb7` (shallow clone)
- Python 3.13.15 — cài `pip install -e ".[dev,llm,tokens,ui]"`

---

## 1. Executive Summary

Agent Core của KINETIC đã trưởng thành hơn rất nhiều so với mô tả gốc trong
AGENTS.md: phần lớn hạ tầng của các milestone M2–M6 (session, checkpoint/replay,
event bus, context manager, parallel tool, subagent, security, provider/routing)
**đã tồn tại và có test**. Đợt nâng cấp này tập trung vào đúng trọng tâm đề bài:

1. **Tách shared orchestration** khỏi hai monolith `agent.py`/`async_agent.py`:
   tạo `kinetic_sdk/agent/orchestrator.py` (hàm thuần túy, runtime-agnostic) làm
   nguồn chân lý DUY NHẤT cho 9 helper bị duplicate byte-identical giữa sync/async.
2. **Đóng 3 parity gap sync/async** thật sự: `last_result`, tool-error guidance,
   verification (`verify`).

Kết quả: **1829 tests pass** (+62 so với baseline), ruff sạch, mypy sạch (vùng
đã sửa), benchmark before/after không có regression.

## 2. Architecture trước và sau

**Trước** — hai monolith song song:
```
Agent (agent.py, ~2075 dòng)          AsyncAgent (async_agent.py, ~1755 dòng)
├─ loop / routing / budget            ├─ loop / routing / budget
├─ tool dispatch (thread pool)        ├─ tool dispatch (asyncio.gather)
├─ ~9 method trùng lặp byte-for-byte  ├─ ~9 method trùng lặp byte-for-byte
├─ last_result / verify / guidance    ├─ (thiếu last_result / verify / guidance)
```

**Sau** — orchestration core dùng chung, runtime giữ bản chất riêng:
```
                 Agent API (sync)   AsyncAgent API (async)
                       |                  |
              agent/orchestrator.py (pure, shared)  <--+-- Agent
                  assistant_content, format_tool_output, |-- AsyncAgent
                  system_prompt_append, idempotency_key, |
                  budget_check, verification_problems ...|
                       |                  |
                  sync loop (thread)   async loop (asyncio)
```
Không ép sync qua event loop, không biến async thành wrapper sync, không global
mutable state, không tạo bản thứ hai của event/context/session/security.

## 3. Modules được thay đổi

| File | Thay đổi |
|---|---|
| `kinetic_sdk/agent/orchestrator.py` | **MỚI** — shared orchestration core (11 hàm thuần túy) |
| `kinetic_sdk/agent/agent.py` | Delegate 9 method trùng lặp về shared module; bỏ 4 import không dùng |
| `kinetic_sdk/agent/async_agent.py` | Delegate 9 method; **thêm** `last_result`/`_build_result`, `verify`/`verification_required`/`_effective_verify`/`verification_evidence`, `consecutive_tool_error_guidance`/`_maybe_inject_tool_error_guidance`; port verification branch vào `_check_structured` + `_verification_problems`; compliant budget qua `budget_check` |
| `tests/test_agent_async_parity.py` | Thêm 2 scenario parity (verification_unverified, tool_error_guidance) + 2 test parity mới (last_result, verification_evidence) |
| `tests/test_orchestrator_shared.py` | **MỚI** — 11 test pin shared helpers |
| `benchmarks/micro_orchestration.py` | **MỚI** — micro-benchmark orchestration (startup/loop/parallel speedup) |
| `docs/adr/0001-shared-agent-orchestrator.md` | **MỚI** — ADR cho M1 |
| `docs/architecture_upgrade_audit.md` | **MỚI** — deep audit A–F |
| `docs/architecture_upgrade_report.md` | **MỚI** — report này |

## 4. Abstraction được tạo hoặc tái sử dụng

- **Tạo**: `agent/orchestrator.py` — hàm runtime-agnostic thuần túy
  (`assistant_content`, `format_tool_output`, `tool_output_for_state`, `preview`,
  `system_prompt_append`, `accepts/needs/idempotency_key`, `first_user_message`,
  `budget_check`, `verification_problems`).
- **Tái sử dụng (KHÔNG tạo bản thứ hai)**: `EventBus`, `SessionStore` +
  `fork_store`/`rewind_state`, `replay/` (PendingConfirmationError, recorder),
  `context/` (ContextBudget, ProgressiveSummarizer, token counters),
  `conversation/`, `subagent/`, `security/`, `tool/`, `provider/`+`routing/`,
  `observability/`.

## 5. Sync/Async parity

**Trạng thái parity sau M1:**
- 9 helper dùng chung → parity đảm bảo bởi CẤU TRÚC (cùng một hàm).
- `last_result`/`AgentResult`: async giờ có, khớp field field với sync.
- `agent.tool_error_guidance`: async giờ phát như sync (có test).
- `agent.verification_unverified` + `verify`/`verification_required`: async giờ có
  (có test).
- Contrat parity có thể chạy: `pytest tests/test_agent_async_parity.py` — **16 pass**
  (trước: 12; thêm 4 chạm đúng các gap đã đóng).

**Khác biệt hợp lệ giữ nguyên** (runtime-required): sync dùng
`threading.Event/Lock/BoundedSemaphore/ThreadPoolExecutor`; async dùng
`asyncio.Event/Lock/asyncio.gather`; async `_adopt_delegate` nâng cấp sync
DelegateTool → AsyncDelegateTool; sync có `effort_policy` (feature gap,
KHÔNG phải bug — ghi trong limitation).

## 6. Lifecycle & session changes

- **KHÔNG đổi hành vi lifecycle**: cancel/pause/resume, checkpoint pending
  confirmation, sticky MAX, escalation FLASH→MAX 1 chiều đều giữ nguyên.
- Kết luận audit: `SessionStore` (opencode-style) + `conversation/checkpoint.py`
  (`fork_store`, `rewind_state` replay-valid) + `replay/` đã đáp ứng
  session/checkpoint/resume/parent-child tracking. Chưa thấy thiếu hụt cần sửa.

## 7. Event system changes

- Không xây event system thứ hai — `EventBus` (sync + async publish, wildcard,
  snapshot subscriber, subscriber-lỗi bị log+nuốt, coroutine skip ở sync publish
  có warn) đủ cho yêu cầu hiện tại.
- Đóng 2 event mà async từng không phát (parity): `agent.tool_error_guidance`,
  `agent.verification_unverified`. → tập event giữa sync/async giờ **bằng nhau**.

## 8. Concurrent tool execution

- Đã có sẵn: `parallel_tool_execution=True` (OPT-IN), gating tuần tự trước khi
  execute, finalize theo thứ tự model, `BoundedSemaphore(8)` giới hạn concurrency,
  partial failure an toàn, timeout riêng, retry chỉ cho idempotent tool, policy+
  audit trước execute, thread_safe contract + KINETIC_ENFORCE_THREAD_SAFE.
- Kiểm chứng: benchmark speedup ~7.4x cho batch 8 tool độc lập (20ms mỗi tool),
  bằng cả trước và sau refactor.

## 9. Context intelligence

- Đã có sẵn: ContextBudget, ToolOutputCompressor, ProgressiveSummarizer/
  StructuredSummary, SimpleTruncateContextManager (group-boundary an toàn), token
  counters (Provider/Rust/Tiktoken, fallback + telemetry), optimizer bảo toàn user
  guidance turns, SummarizingContextManager (LLM summary + fallback + scrub
  redaction).
- Gap ghi nhận (đề xuất M5 sau): chưa thấy context restoration (khôi phục bản
  compact sau resume) — checkpoint runtime state chưa snapshot context manager.

## 10. Test results

| Bước | Kết quả |
|---|---|
| Baseline (trước thay đổi) | 1767 passed, 15 skipped, 13 deselected |
| Sau M1 | **1829 passed**, 11 skipped, 13 deselected (integration) |
| `pytest tests/test_agent_async_parity.py` | 16 passed |
| `pytest tests/test_orchestrator_shared.py` | 11 passed |
| `ruff check kinetic_sdk tests` | All checks passed |
| `mypy kinetic_sdk/agent` | Success: no issues (198 file: 1 lỗi pre-existing ở `cli/main.py:437`, ngoài vùng thay đổi) |

## 11. Benchmark before/after (mocked LLM, best-of-3, CPU thật)

| Metric | Before | After | Ghi chú |
|---|---|---|---|
| Sync loop 5 tool calls | 0.00045 s | 0.00045 s | giống hệt |
| Async loop 5 tool calls | 0.00122 s | 0.00146 s | trong nhiễu (sub-ms) |
| Parallel speedup (8 tools, 20 ms/tool) | 7.34× | 7.41× | ~noise |

Kết luận: refactor shared-orchestration **không làm regression hiệu năng**.
Lệnh chạy lại: `python benchmarks/micro_orchestration.py`.

## 12. Security impact

- **Không đổi** bất kỳ path policy/audit/redact nào. Tool output vẫn đi qua
  `_finalize_call` → redact trước event; `permission_policy.check` vẫn chạy trước
  execution; `injection_guard` vẫn bọc tool output qua `tool_output_for_state`
  (giờ dùng chung, hành vi y hệt — có test).
- Shared `verification_problems`/`budget_check` giữ fail-closed semantics cũ
  (verifier exception → reject; budget exception → graceful stop, không escape).

## 13. Compatibility impact

- Public API giữ nguyên: `Agent`/`AsyncAgent` constructor & method names không đổi;
  tham số MỚI ở async (`verification_required`, `consecutive_tool_error_guidance`)
  và run-param `verify` đều có default bảo toàn hành vi cũ → không phá caller.
- `agent.orchestrator` là module mới, không ảnh hưởng import cũ.

## 14. Known limitations

- **Đã implement**: shared orchestrator + 3 parity fix async + tests + benchmark.
- **Đã test**: toàn bộ suite, parity contract, shared helpers, lint, mypy (vùng sửa).
- **Đã benchmark**: before/after orchestration + parallel speedup.
- **Chưa kiểm chứng**: integration tests thật (cần API key — deselected mặc định);
  performance trên LLM thật.
- **Đề xuất cho giai đoạn sau** (không implement trong đợt này):
  1. `context restoration` sau resume (M5).
  2. `effort_policy` cho AsyncAgent (feature parity — hiện sync-only).
  3. Event correlation field riêng trên Event (hiện dùng `run_id` trong payload).
  4. Wire `provider/`+`routing/` vào Agent loop (hiện chỉ chọn model ở tầng cao).
  5. Slow-subscriber backpressure/queue có giới hạn cho EventBus.
  6. Sửa lỗi mypy pre-existing `cli/main.py:437`.

## 15. Commit SHA và PR link

- Baseline commit: `a8f4cb7` (main).
- Commit thay đổi: `5d595e5` (branch `feat/shared-agent-orchestrator`).
- **PR: https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-/pull/167** (base `main`, open).