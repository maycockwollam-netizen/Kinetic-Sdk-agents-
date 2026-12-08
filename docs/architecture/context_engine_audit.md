# KINETIC Context Engine — Giai đoạn 1: Kiểm toán (trước khi nâng cấp)

- **Ngày:** 2026-12-08 · **Branch:** `feat/context-engine-upgrade`
- **Phạm vi:** `kinetic_sdk/context/*`, `kinetic_sdk/agent/*` (tích hợp), `kinetic_sdk/conversation/state.py`, `kinetic_sdk/memory/*` (retrieval), test liên quan.
- **Bản chất:** audit CHỈ ĐỌC trước khi sửa (theo yêu cầu GĐ1).

## 1. Kiến trúc Context hiện tại (trước nâng cấp)

| Module | Trách nhiệm |
| --- | --- |
| `context/manager.py` (951) | `ContextManager` ABC (`should_compact`/`compact`, immutable-style), `ContextBudget` (phân số từng section — **chỉ dùng cho diagnostic**), `SimpleTruncateContextManager` (default), `SummarizingContextManager` (LLM summary + trunc fallback), `ProgressiveSummarizer`, `tool_output_compressor`, `estimate_tokens` |
| `context/tokens.py` (130) | `TiktokenCounter`/`RustTokenCounter`/`ProviderTokenCounter` — counter nâng cao, **OPT-IN** |
| `context/optimizer.py` (97) | `dedupe_consecutive`, `compress_tool_outputs` — pure helpers |
| `context/injection.py` (16) | `InjectionGuard` — fenc untrusted data |
| `conversation/state.py` | `ConversationState.for_llm()` → `(system, messages)` (dùng trong `_call_llm`) |

**Tích hợp Agent Loop** (`agent/agent.py` + `async_agent.py`):
- `_run_loop`: `_recall_memory` (chèn `[Recalled memories]` user message) → `_maybe_compact_context` (trước mỗi LLM call) → `_call_llm`.
- `_call_llm`: `state.for_llm()` (system+history) → `system_append` (plan/hooks) → tools → `llm.chat/chat_stream`.
- Compaction emit `context.compacted` + `context.summarization_failed`.

## 2. Luồng dữ liệu
```
Agent.run → _recall_memory (memory engine → history)
         → _maybe_compact_context (context manager, immutable copy)
         → _call_llm → ConversationState.for_llm() → LLMProvider
         → tool execution → tool_result append vào state
         → (lặp / verifier / memory store)
Subagent → kế thừa context_manager + state (context isolation qua task_prompt)
```

## 3. Vấn đề chính được kiểm tra — orphan tool_result SAU parallel compaction

**Kết luận: ĐÃ ĐƯỢC SỬA + CÓ regression test** (xác minh bằng source + test thực).

- Nguyên nhân gốc cũ (đã fix trong hardening pass): tail được neo tại "1 message trước tool_result thứ N-từ-cuối". Với parallel calls (1 assistant message chứa N `tool_use` + N message `tool_result` rời), anchor rơi GIỮA nhóm → giữ kết quả mồ côi `tool_result` mà không có `tool_use`, provider trả 400.
- Fix hiện hành: `SimpleTruncateContextManager._expand_to_group_boundary` lùi `tail_start` cho tới khi **mọi `tool_result` trong tail đều có `tool_use` tương ứng**; nếu không resolve được (history đã corrupt) → trả về state không đổi (no-op, KHÔNG bao giờ xuất history invalid).
- Regression tests: `test_compact_never_orphans_parallel_tool_results`, `test_compact_parallel_groups_integrity_fuzz`, `test_compact_elides_orphaned_result_left_behind_the_tail` (+ helper assert trong `test_context_manager.py`).
- **Không mặc định sai được:** kiểm tra bằng chạy `pytest tests/test_context_manager.py` — 66 pass.

## 4. Vấn đề phát hiện khác (đối chiếu P0/P1 của nhiệm vụ)

### P0 — Token Budget Management (GAP lớn nhất)
1. **Default `estimate_tokens` = `len(text)//4` (char-based)** — vi phạm "không dùng riêng char để ước token". `tokens.py` có `TiktokenCounter`/`RustTokenCounter`(bundled BPE)/`ProviderTokenCounter` nhưng **đều OPT-IN** — manager mặc định vẫn dùng heuristic char/4 và **underestimate** tiếng Việt/code (không "dự phòng thận trọng").
2. **Không có reserve rõ ràng cho output token + system token** trong quyết định compaction. `model_context_limit` so với `estimate_state_tokens` trực tiếp × `safety_threshold` (0.8) — không dành riêng output/system.
3. **Tool schema / tool result** chỉ ước qua `_stringify_content`, không có kế toán token riêng cho tools.

### P0 — Context Integrity
4. **Không có bước validate cấu trúc history TRƯỚC khi gửi provider** (chỉ compaction tự bảo đảm nhóm tool). Tool input có `validate_tool_input` nhưng message/history thì không.

### P0 — Context Assembly
5. **Không có bước assembly deterministic** với phân cấp ưu tiên + phân biệt rõ "gốc vs tóm tắt". Hiện: `for_llm()` + `system_append` + memory-recall-as-user-message (ad-hoc). Memory recall chèn như user message — không tách "retrieved memory" khỏi history thật.

### P1 — Tool Result Management
6. `max_tool_result_chars` (truncation trong `SimpleTruncateContextManager`) đã có + giữ link call/result; nhưng **không đếm số lần truncated**, không có metadata "truncated" rõ.

### P1 — Observability
7. Chỉ emit `context.compacted` (messages_before/after/removed + estimated_tokens_after) + `context.summarization_failed`. **Thiếu:** usage % window, duration compaction, số tool_result bị cắt, assembly time, số validation fail.

### P0/P2 — Retrieval & Concurrency
8. Memory retrieval: dùng `memory.search(query, limit=...)` fail-soft — ổn, không cần nâng cấp lớn (tránh thành "Memory DB thứ hai").
9. Concurrency: agent loop non-reentrant + compact immutable (a good). Parallel execution (thread/async) không sửa state chung (execution tách) — không race giữa compact và execute.

## 5. Module bị ảnh hưởng khi triển khai
- `context/manager.py` (+ có thể `context/tokens.py`, `context/validation.py` mới, `context/observability.py` mới).
- `agent/agent.py` + `agent/async_agent.py` (wire validation/budget/reserve) — **giới hạn, không đổi API public.**
- `tests/test_context_manager.py` (+ test mới).
- **KHÔNG** đụng: mcp, subagent core, memory core, provider (chỉ dùng lại interface sẵn có).

## 6. Báo cáo trước khi triển khai — kết luận
- **Đã kiểm chứng:** orphan tool_result = FIXED + tested. Phần lớn compaction integrity tốt.
- **Cần nâng cấp (P0 tập trung):** default token counter (dùng BPE/Rust khi có, fallback thận trọng), reserve output/system trong budget, validation history trước LLM, assembly structural (tách memory recall, phân biệt gốc/summary), observability metrics.
- Không rewrite toàn bộ; tái sử dụng interface hiện có, giữ API public.

Trạng thái: **GĐ1 DONE (audit).** Báo cáo này là checkpoint — tiếp tục GĐ2 chỉ sau khi có xác nhận hoặc theo nhiệm vụ đã duyệt.