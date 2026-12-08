# Phase 2 — Pilot Engine: Agent (Agent Engine boundaries)

- **Ngày:** 2026-12-08
- **HEAD:** `579a9ecab23d7846df2a0d4d59c7b5cf06116a75` → sau pilot (xem commit log)
- **Pilot:** Agent Engine — theo quyết định của người dùng ("agent trước").

---

## 1. Mục tiêu pilot

Chứng minh phương pháp migration của từng Engine trên **Agent Engine** mà không:

- đổi public API (`kinetic_sdk.agent` + `_kinetic_sdk/__init__.py` bất biến, được test pin);
- đổi tên package/đường dẫn import;
- thay đổi behavior (1800+ tests hiện có là lưới an toàn).

Kết quả: **Engine sở hữu logic nội bộ của nó**, giảm trùng lặp, có test boundary
riêng, và các rule governance (Phase 1) kiểm soát coupling.

## 2. Vấn đề được xử lý

`agent/agent.py` (2039 dòng, `Agent`) và `agent/async_agent.py` (1835 dòng,
`AsyncAgent`) lặp byte-identical một nhóm quyết định execution-policy:

| Logic | Nơi cũ (trùng) | Nơi mới |
| --- | --- | --- |
| `_tool_timeout` | agent.py + async_agent.py | `execution.resolve_tool_timeout` |
| `_max_transient_retries` | agent.py + async_agent.py | `execution.resolve_max_transient_retries` |
| `_circuit_is_open` | agent.py + async_agent.py | `execution.circuit_is_open` |
| `_record_circuit_result` | agent.py + async_agent.py | `execution.record_circuit_result` |
| gating `KINETIC_ENFORCE_THREAD_SAFE` | agent.py + async_agent.py | `execution.enforce_parallel_thread_safety` |

Đây tiếp nối ADR-0001 (`agent/orchestrator.py`): module-thuần chung cho sync+async,
cả 2 class delegate qua method mỏng giữ nguyên bề mặt method nội bộ.

## 3. Thay đổi

### Tạo mới
- `kinetic_sdk/agent/execution.py` — module thuần (runtime-agnostic), không giữ
  state agent loop; caller truyền state (`_circuit_breakers`) vào.
- `tests/test_agent_execution.py` — test boundary của riêng execution module
  (10 test, không cần chạy loop).

### Sửa
- `agent/agent.py`, `agent/async_agent.py`: bỏ logic theme, delegate vào
  `execution.*`; xóa import `os`/`warnings` không còn dùng.
- **Hợp nhất message thread-safety:** bản async trước đây copy-paste sai hint
  trong raise ("Set KINETIC_ENFORCE_THREAD_SAFE=error..." thay vì "...=warn
  to downgrade to a warning."). Nay dùng message nhất quán của bản sync —
  thay đổi duy nhất về nội dung message, không test nào assert nó
  (chỉ match `"thread_safe=False"`).

## 4. Xác minh

| Hạng mục | Kết quả |
| --- | --- |
| `pytest tests/test_agent_execution.py` | 10 passed |
| `pytest -q` (full suite) | **1834 passed** (1829 baseline + 5 architecture tests mới), 0 regression |
| `ruff check kinetic_sdk tests` | All checks passed |
| `mypy kinetic_sdk` | 1 lỗi pre-existing (cli/main.py:437) — không phát sinh mới |
| Architecture tests | pass (baseline đã regenerate sau khi tinh luật shared-contract) |

## 5. Bài học cho Phase 3+

1. Luật governance cần **loại shared contracts** (`tool`, `event`, `secret`,
   `verify`) khỏi danh sách cross-engine — mọi engine đều phải drop xuống
   `tool.base`/`event.bus`. Sau khi tinh chỉnh, baseline cross-import giảm
   từ 260 → 196.
2. Mẫu "module thuần chung sync/async + method mỏng delegate" (ADR-0001 +
   pilot này) là **template an toàn** để rút monolith: đổi nội bộ, giữ API,
   test suite bảo vệ.

## 6. Không làm trong pilot (Phase 3+)

- Tách `_run_loop`/`_execute_one` stateful ra khỏi `Agent` (rủi ro cao — trì hoãn).
- Tạo Execution Engine riêng (hiện `tool/registry.py` là hạt giống) — chờ thêm
  Engine ổn định và rule governance đủ mạnh.

Trạng thái: **Đã thiết kế + Đã implement + Đã kiểm thử.**