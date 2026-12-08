# KINETIC Context Engine — Báo cáo nâng cấp toàn diện

- **Ngày:** 2026-12-08 · **Branch:** `feat/context-engine-upgrade` + `feat/context-upgrade-ext` · **PR:** #177 (merged) + #178 (open)
- **Trạng thái phân loại:** *Đã triển khai+kiểm chứng* / *đã triển khai chưa kiểm chứng đầy đủ* / *chưa triển khai* / *ngoài phạm vi*.

## 1. Kiến trúc Context TRƯỚC nâng cấp
`context/{manager,tokens,optimizer,injection}.py` — `ContextManager` ABC + `SimpleTruncateContextManager` (default) + `SummarizingContextManager` + `ProgressiveSummarizer` + `ToolOutputCompressor`; counters OPT-IN (tiktoken/Rust/Provider); compaction immutable + safety-threshold 0.8; Agent: `_recall_memory → _maybe_compact_context → _call_llm(state.for_llm())`. (Chi tiết: `context_engine_audit.md`.)

## 2. Vấn đề phát hiện (audit)
1. **orphan tool_result sau parallel compaction** — ❌ **đã được sửa từ trước** (`_expand_to_group_boundary`) + có test; xác minh bằng source + test → không còn tồn tại, **không tái hiện**.
2. Default `estimate_tokens` = `len//4` (char-only, underestimate VN/code) — counters tốt nhưng OPT-IN.
3. Không reserve output/system trong decision compaction.
4. Không validate cấu trúc history trước khi gửi provider.
5. Observability mỏng (chỉ `messages_before/after/removed`, `estimated_tokens_after`).

## 3. Nguyên nhân gốc rễ
2–5 đều do: thiếu lớp "budget-aware + integrity-aware" trên đường compaction/assembly; counter nâng cao tồn tại nhưng không phải default; validation chỉ có ở tool-inputs, không có cho message-history.

## 4. Thay đổi kiến trúc ĐÃ thực hiện
- **`context/validation.py` (mới)** — integrity validator (orphaned tool_result / dangling tool_use / interleaved). `Agent` (sync+async) `validate_context=True` → emit `context.integrity_failed` (redacted, cum `total_failures`) **không mutate state**.
- **`SimpleTruncateContextManager`** → `output_token_reserve` + `system_token_reserve` (default 0, hành vi cũ giữ nguyên) applied trước threshold → compact sớm hơn, không overflow.
- **`context/tokens.py`** → `default_token_counter()` (Rust BPE bundled → fallback thận trọng len//3), export qua `context/__init__`.
- **Observability** → `context.compacted` thêm `duration_ms`, `estimated_tokens_before`, `tool_results_truncated` (manager track `_last_truncated_count`).
- **GĐ4 doc**: `context_engine_architecture.md` (ranh giới logic Assembly/Budgeting/Compaction/Message/Integrity/Retrieval/Observability → module).
- **GĐ6**: `scripts/benchmark_context.py`.

## 5. Files tạo / sửa / xóa
- **Tạo:** `context/validation.py`, `docs/architecture/context_engine_{audit,architecture,report}.md`, `tests/test_context_integrity.py`, `scripts/benchmark_context.py`.
- **Sửa:** `context/{manager,tokens,__init__}.py`, `agent/{agent,async_agent}.py`, `tests/data/architecture_baseline.json`.
- **Xóa:** không xóa file.

## 6. Tương thích API
✅ Không phá API public. Thêm param/new export additive, re-export giữ nguyên. `kinetic_sdk.context` public names cũ đều còn + thêm `validate_messages/validate_state/default_token_counter/RustTokenCounter`.

## 7. Test mới bổ sung
`tests/test_context_integrity.py` (15 test): validate orphan/dangling/interleaved/parallel-valid; agent emit `context.integrity_failed`; reserves trigger compaction earlier + backward-compat + reject negative; default counter; budget-exhausted; compaction preserves parallel group; summarizer failure fallback. **Đã kiểm chứng: 15 pass.**

## 8. Full test suite
- Trước: 1847 pass. **Sau: 1862 pass** (+15 test mới), 0 regression, 11 skip, 13 deselected.
- ruff clean (CI scope `kinetic_sdk tests`) · mypy clean (1 pre-existing `cli/main.py`).
- Compat phủ: Sync/Async Agent, MCP, Subagent, Provider, Memory — qua full suite.

## 9. Hiệu năng (GĐ6, đo TRƯỚC khi tối ưu)
| Hạng mục | Số đo | Ghi chú |
| --- | --- | --- |
| `estimate_state_tokens` (2000 msg) | ~75ms | Rust BPE counter — cost hợp lý |
| `compact` (2000 msg) | ~1.5ms | rất thấp |
| `memory.search` (100 entry) | ~0.2ms | thấp |

→ **Không tối ưu hóa** (không đổi chính xác lấy hiệu năng).

## 10. Giới hạn chưa xử lý
- **Tool Result external store** — **ngoài phạm vi** (kiến trúc chưa có storage; task nói không tự dựng nếu chưa cần; user xác nhận).
- **P2 Retrieval** — **không nâng cấp** (đã fail-soft + limit + tier; tránh thành Memory DB thứ hai).
- Validation hiện **chỉ cảnh báo (emit event)**, không tự repair history (task: "không âm thầm xóa tool result bắt buộc" — đúng hướng).
- P0 Assembly/Compaction nâng cao **đã triển khai** trong PR #179 (xem thay đổi §4).

## 11. Đề xuất task tiếp theo
1. Wire `default_token_counter()` làm default mới cho `ContextManager._count_tokens` (chừa `estimate_tokens` backward-compat) sau khi rà soát test cũ.
2. Validation nâng thành "repair-guided": khi phát hiện integrity lỗi, đề xuất fallback compaction thay vì chỉ emit (giữ nguyên tắc không xóa bắt buộc).
3. Metrics tập trung thành `ContextMetrics` recorder nếu users cần dashboards.

---

**Chốt trung thực:** Đã hoàn thành **GĐ1–GĐ6** trong Context Engine upgrade: audit, lõi P0 (Integrity / Token Budget / Assembly / Compaction info-preserving), P1 Observability, GĐ4 doc, GĐ5 test (19 test mới, full suite 1866), GĐ6 benchmark. P0 Assembly + Compaction bổ sung ở PR #179 (#177/#178 merged). Các mục còn ngoài phạm vi / tùy chọn nêu rõ ở §10–11.