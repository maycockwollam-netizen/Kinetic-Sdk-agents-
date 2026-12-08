# KINETIC Context Engine — Định hướng kiến trúc (GĐ4)

Ranh giới trách nhiệm **logic** của Context Engine (KHÔNG bắt buộc tạo từng
thư mục — map tới module hiện có). Mục tiêu: dễ hiểu, ít coupling, không
circular dep, giữ API public.

## Bản đồ trách nhiệm → module

| Trách nhiệm logic | Nơi triển khai | Ghi chú |
| --- | --- | --- |
| **Assembly** (ghép context) | `ConversationState.for_llm()` + `Agent._call_llm` (`system_append`, `tool_schemas`) + `Agent._recall_memory` | Deterministic; prio: system → memory-retrieval → history |
| **Budgeting** | `ContextManager._count_tokens` / `estimate_state_tokens`, `ContextBudget`, `SimpleTruncateContextManager.should_compact` (+ `output/system_token_reserve`), `context/tokens.py` | Reserve output/system; counter cắm được (Rust BPE / tiktoken / provider) |
| **Compaction** | `SimpleTruncateContextManager.compact`, `SummarizingContextManager`, `ProgressiveSummarizer` | Tool-block integrity (`_expand_to_group_boundary`), summarizer fail-safe |
| **Message Management** | `ConversationState` (append, add_tool_result), `context/optimizer.py` (dedupe/compress) | Giữ thứ tự + nhóm tool |
| **Integrity Validation** | `context/validation.py` + `Agent._check_context_integrity` | Trước khi gửi provider, emit `context.integrity_failed`, KHÔNG đổi state |
| **Retrieval Integration** | `memory/` (search), `Agent._recall_memory` | Fail-soft, limit, phân biệt memory vs history qua `[Recalled memories]` |
| **Observability** | Events `context.compacted` / `context.summarization_failed` / `context.integrity_failed` (+ `total_failures`, `tool_results_truncated`, `duration_ms`) | KHÔNG log secret/credential/content |

## Context priority (hành vi thực tế)

**Ở tầng Assembly** (`assemble_request`): priority được đảm bảo bằng **thứ tự
deterministic** (không reorder, không duplicate): system prompt → task append
(`plan`/hooks) → retrieved memory (chèn tại vị trí recall, gắn nhãn
`[Recalled memories]`) → conversation history (nguyên thứ tự, gồm summary
placeholder tại chỗ cũ). Phân biệt **gốc vs tóm tắt** qua `classify_message`.

**Ở tầng Budgeting** (`SimpleTruncateContextManager.compact`): khi ngân sách
cạn, cơ chế là **elision theo thứ tự, giữ head + tail** (không phải ranking
theo nội dung):

- **System Instructions** nằm ngoài messages → không bao giờ bị bỏ.
- **Task constraints** trong các user-message được giữ (`keep_user_messages`, mặc định True).
- **Tool call/result** luôn giữ nguyên nhóm (`_expand_to_group_boundary`).
- **Không bỏ message tùy tiện**: chỉ elide ở khoảng giữa; nếu không đủ điều kiện → no-op.

> Giới hạn trung thực: kiến trúc hiện **bảo toàn thứ tự + giữ head/tail**,
> **chưa có ranking theo mức độ liên quan** khi cần cắt sâu hơn (với các
> message trung gian). "Nội dung bị lược bỏ" được báo qua event
> `context.compacted` (`messages_removed`), placeholder ghi số tin nhắn elide.

## Nguyên tắc giữ
- **Một module = một trách nhiệm rõ.** Không lặp logic đếm token (tất cả qua `_count_tokens`/counter); không nhiều compaction cạnh tranh (chỉ SimpleTruncate + Summarizing-on-top, không thêm).
- **Interface đọc dễ, test dễ.** Heavy logic pure (validation, truncate, budget).
- **Không circular dep:** `context/tokens.py` import `manager.estimate_tokens` qua local import trong function (tránh cycle manager↔tokens).
- **Không phá API:** mọi thêm mới đều additive (param default giữ hành vi cũ, re-export, event mới).
- **Không tối ưu sớm:** GĐ6 đo trước khi quyết định optimize.