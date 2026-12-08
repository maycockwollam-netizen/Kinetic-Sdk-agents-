# KINETIC Agent Core — Deep Audit (2026-12-08)

Phần 2 của đề bài. Mẫu đánh giá dựa trên **code thực tế** (không giả định).
Commit được audit: `a8f4cb7` (branch `main`, shallow clone đầy đủ về cấu trúc).

| Thành phần | Mức độ trùng lặp / vấn đề |
| --- | --- |
| `agent/agent.py` | Monolith sync ~2075 dòng, chứa mọi thứ (loop, policy, budget, memory, verification, planning, replay, checkpoint, parallel pool) |
| `agent/async_agent.py` | Monolith async ~1755 dòng, gần như clone của sync với `await` |
| `agent/provider|routing` (package `kinetic_sdk/provider`, `routing`) | Tầng discovery/routing model, KHÔNG nằm trong Agent loop (chọn model ở tầng cao hơn) |

---

## A. Sync/Async Parity — Agent vs AsyncAgent

### Logic thực sự dùng chung (đã xác minh byte-identical)

`_assistant_content`, `_format_tool_output`, `_tool_output_for_state`,
`_preview`, `_system_prompt_append`, `_accepts_idempotency_key`,
`_needs_idempotency_key`, `_idempotency_key`, `_first_user_message` — cùng
docstring, cùng body ở cả hai class → **ứng viên rõ ràng cho shared module** (ADR-0001).

`_run_with_guard`, `_run_loop`, `_execute_tool_calls(_parallel)`,
`_dispatch_and_record`, `_prepare_call`, `_finalize_call`, `_run_tool`,
`_invoke_tool`, `_checkpoint_runtime_state`, `_restore_checkpoint_runtime_state`,
`_resolve_pending_confirmation` — tiến trình gần như giống hệt, chỉ khác
`await`/`await _emit`/`asyncio.to_thread`; điểm khác là **bắt buộc** do runtime.

### Bằng chứng parity gap (so sánh tập event type phát ra)

Diff tập event sync-only vs async-only:
- Sync phát `agent.tool_error_guidance` — async KHÔNG (thiếu `_maybe_inject_tool_error_guidance`).
- Sync phát `agent.verification_unverified` — async KHÔNG (thiếu flow `verify`).

Các gap khác:
- Async thiếu `last_result` / `_build_result` (`AgentResult`) — sync set ở cả
  đường thành công lẫn lỗi của `run()`.
- Async thiếu `verify` (run param) và `verification_required` (constructor).
- Async thiếu `effort_policy`/`Effort` (feature gap, KHÔNG phải parity bug).
- `_adopt_delegate` chỉ có ở async (upgrade sync DelegateTool → AsyncDelegateTool) — hợp lệ, ko bug.

### Đánh giá rủi ro state transition
- Cả hai dùng chung field `_sticky_max`, `mode`, `_pending_confirmation`,
  `_pending_remaining_calls` — chưa thấy lệch.
- Khác biệt an toàn: sync dùng `threading.Event/Lock/Queue`; async dùng
  `asyncio.*`. Đó là runtime-required, không phải drift.

## B. Agent Lifecycle

Các stage hiện có (chứng cứ: `run()` → `_run_with_guard` → `_run_loop`):
creation → classify/route (FLASH/MAX, sticky MAX) → plan (`_create_plan`) →
loop: compact → hooks → LLM → structured check → execute tools → memory
recall/store → verification → persist → resume/cancel/pause.

- **Transition hợp lệ**: escalation FLASH→MAX 1 chiều; cancel ở boundary
  replay-valid; checkpoint pending-confirmation; `_resuming_checkpoint`.
- **Rủi ro thấy được**: `AsyncAgent.run()` không set `last_result` → gọi đến
  `async_agent.last_result` là AttributeError (gap A).
- Hủy giữa batch: call còn lại nhận error tool_result → history không dangling.

## C. Orchestration

Agent phụ thuộc trực tiếp (đều DI qua constructor — tốt): `llm`, `classifier`,
`context_manager`, `permission_policy`, `audit_logger`, `observability_logger`,
`hooks`, `memory`, `planner`, `answer_verifier`, `run_budget`, `state_store`,
`checkpoint_manager`, `replay_recorder`, `stuck_detector`.

- Logic điều phối (loop), thực thi (tool dispatch), state, policy, error,
  LLM+tool quản lý nằm **trong cùng một class** → đề xuất tách: shared pure
  orchestration (ADR-0001) + giữ runtime loop riêng.
- `security/` (policy/audit/redact), `tool/` (validation/cache/registry) đã
  tách tốt — KHÔNG tạo bản thứ hai.

## D. Event System

`EventBus` hiện đủ: sync `publish` + async `publish_async`, wildcard `"*"`,
subscriber snapshot + lock (chậm/re-entrant không block publish khác),
subscriber lỗi bị log+nuốt (không hỏng emitter), coroutine skip ở sync publish
(có warn). **Không xây event system thứ hai.**

Điểm còn thiếu so với đề bài:
- Correlation: dùng `run_id` trong payload (không có field riêng trên Event).
- Ordering: tuần tự theo thứ tự publish; `publish_async` await tuần tự.
- Replay: đã có module `replay/` (recorder + debugger + deterministic).
- Slow subscriber: snapshot giúp không block publisher, nhưng KHÔNG có hàng
  đợi có giới hạn / backpressure → nếu cần bức thiết, đưa vào M3.

## E. Context Intelligence

Đã rất đầy đủ: `ContextBudget`, `ToolOutputCompressor`, `ProgressiveSummarizer`
+ `StructuredSummary`, `SimpleTruncateContextManager` (group-boundary an toàn
cho parallel tool groups), `SummarizingContextManager` (LLM summary + fallback),
token counters `ProviderTokenCounter`/`RustTokenCounter`/`TiktokenCounter`
(fallback heuristic + telemetry), optimizer (`dedupe_consecutive`,
compress tool output) bảo toàn user messages.

- Rủi ro mất thông tin khi compaction: `keep_user_messages=True` bảo toàn
  guidance turn; summary spans loại user turns → tốt.
- Gap: **chưa thấy "context restoration"** (restore bản compact sau resume) —
  checkpoint/runtime state có `_restore_checkpoint_runtime_state` nhưng chưa
  thấy compact snapshot. Đề xuất M5.

## F. Tool Runtime

- Tuần tự có sẵn; parallel OPT-IN (`parallel_tool_execution=True`): gating
  (hooks/policy/confirm/validation) tuần tự trước, execute trên pool/`gather`,
  finalize theo thứ tự model.
- Timeout: `tool_timeout` (sync pool thread, async `wait_for`); cancel:
  cooperative, boundary replay-valid; retry: `max_transient_retries` +
  idempotency guard (KHÔNG retry non-idempotent); circuit breaker per-tool.
- Validation input schema trước execute; policy+audit trước execute; partial
  failure giữ kết quả từng call theo id.
- Concurrency limit: `BoundedSemaphore(8)`; không chạy song song tool xung
  đột workspace (thread_safe contract + `KINETIC_ENFORCE_THREAD_SAFE`).
- **Gap nhỏ**: sync `_dispatch_and_record`/parallel path có chỗ dùng
  `tool.risk_level` (idempotency) khác nhau? — chưa; `_needs_idempotency_key`
  dùng `ToolRiskLevel.WRITE/DESTRUCTIVE` giống cả hai.

---

## Kết luận audit

Core đã trưởng thành vượt bậc so với mô tả AGENTS.md gốc. Việc nâng cấp có
giá trị nhất đúng trọng tâm đề bài: **tách shared orchestration khỏi 2
monolith** (loại bỏ trùng lặp, đảm bảo parity) và **đóng 3 parity gap async**.
Các mảng khác (session/checkpoint, event bus, context, subagent, security,
provider/routing) đã có sẵn hạ tầng — không tạo bản thứ hai, chỉ cải thiện nếu
có bằng chứng thiếu hụt.