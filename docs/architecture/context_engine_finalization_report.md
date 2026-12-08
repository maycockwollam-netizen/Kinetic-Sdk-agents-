# KINETIC Context Engine — Báo cáo Finalization & Correctness Fixes

- **Ngày:** 2026-12-08 · **Branch:** `feat/context-finalization` · **PR:** #180 (open)
- **Trạng thái phân loại:** *đã triển khai+kiểm chứng* / *đã triển khai chưa kiểm chứng* / *chưa triển khai* / *ngoài phạm vi*.

## 1. Vấn đề đã xác minh (audit)
1. **`ContextManager._count_tokens()` dùng `estimate_tokens()` (char/4)**, không dùng `default_token_counter()` — token counter mới không được dùng ở default path. ✅ **Xác minh bằng source** (dòng code thực).
2. **`classify_message()` trả `"other"`** cho structured content (tool_use, tool_result, image...) vì chỉ join `b.get("text","")`. ✅ **Xác minh** bằng test.

## 2. Nguyên nhân gốc rễ
- (1) `default_token_counter()` có ở `tokens.py` nhưng `_count_tokens` (ABC + SimpleTruncate) vẫn mặc định heuristic; counter nâng cao chỉ dùng khi inject thủ công.
- (2) Classification dựa text-sniffing thay vì cấu trúc content-block.

## 3. Thay đổi đã triển khai
- **P0 Token counter:** `_DEFAULT_COUNTER = default_token_counter()` (BPE→fallback); `ContextManager._count_tokens` + `SimpleTruncate` default dùng nó; custom `token_counter`/legacy `chars_per_token`(≠4) vẫn được ưu tiên. Một counter duy nhất cho estimate/budget/compact/truncate/budget-report.
- **P1 Classification:** `content_kind()` (text/tool_use/tool_result/image/multimodal/mixed/empty/unknown) + `classify_message` dựa cấu trúc → tool/image/multimodal = original; `_compaction` metadata ưu tiên, rồi summary markers.
- **P1 Priority:** xác minh + tài liệu (assembly order-preserving; budgeting giữ system/user/tool-group; ghi rõ giới hạn không ranking).

## 4. Files tạo / sửa / xóa
- **Tạo:** `docs/architecture/context_engine_finalization_report.md` (báo cáo này).
- **Sửa:** `context/{manager,assembly,__init__}.py`, `tests/{test_context_integrity,test_context_manager}.py`, `tests/data/architecture_baseline.json`, `docs/architecture/context_engine_architecture.md`.
- **Xóa:** không.

## 5. Token counter TRƯỚC / SAU
- Trước: default = `estimate_tokens` (len//4), counter tốt opt-in.
- Sau: default = `_DEFAULT_COUNTER` (Rust BPE nếu có → conservative len//3 fallback); custom inject vẫn hoạt động; legacy `chars_per_token` giữ nguyên khi truyền tường minh.

## 6. Message classification TRƯỚC / SAU
- Trước: text-sniffing; tool/image/multimodal → `"other"`.
- Sau: cấu trúc; tool_use/tool_result/image/multimodal/mixed → `"original"`; `_compaction` metadata → `"summary"`; text marker fallback.

## 7. Context priority hành vi thực tế
Assembly: order-preserving (system→task→memory→history). Budgeting: giữ system + user constraints + tool groups; deterministic middle elision; **không ranking theo liên quan** (ghi rõ limit).

## 8. Regression tests mới
+9: default wired (BPE>heuristic VN), custom injected, default-not-shadowed, content_kind all shapes, classify tool/image/mixed, `_compaction` metadata, priority invariants (system/task/tool-group).

## 9. Full test suite
**1875 passed** (trước 1866), 0 regression, 11 skip, 13 deselected. Sync/Async/MCP/Subagent/Compaction/Observability phủ bởi full suite + targeted 159 pass.

## 10. Ruff & Mypy
- Ruff (`kinetic_sdk tests scripts`): **All checks passed**.
- Mypy: **clean** (1 lỗi pre-existing `cli/main.py:437` — ngoài phạm vi, không đổi).

## 11. CI status
- PR #180 chưa có kết quả CI cuối tại thời điểm ghi (chờ pipeline). Code đã qua full suite local + ruff + mypy. ⚠️ **Chưa kiểm chứng CI remote** — cần xác nhận sau khi pipeline chạy.

## 12. Giới hạn còn tồn tại / ngoài phạm vi
- **Không tuyên bố bộ đếm token chính xác tuyệt đối cho mọi provider** — BPE cl100k chỉ gần đúng tiktoken/GPT; provider-specific qua `ProviderTokenCounter` (có sẵn, opt-in). Ghi rõ limit.
- Default counter vẫn là BPE/Rust gần đúng, không phải tokenizer provider-exact.
- Classification nhận diện `_compaction` metadata NHƯNG built-in compaction vẫn dùng placeholder text (chưa gắn metadata vào wire để tránh đổi format) — chấp nhận.
- Budgeting chưa có ranking theo mức độ liên quan (chỉ giữ thứ tự) — giới hạn trung thực đã ghi.
- **Ngoài phạm vi:** không viết lại engine, không mở rộng kiến trúc, không đổi public API.

**Chốt:** DoD đạt phần lõi (counter wired, custom works, fallback safe, classification structural, priority documented đúng thực tế, tool-call integrity giữ, sync/async compat). CI remote chờ xác nhận.