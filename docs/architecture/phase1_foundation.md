# Phase 1 — Architecture Foundation (Engine boundaries & governance)

- **Ngày:** 2026-12-08
- **HEAD:** `579a9ecab23d7846df2a0d4d59c7b5cf06116a75`
- **Quyết định:** GIỮ NGUYÊN tên package hiện tại (không đổi thành `*_engine/`).
  Engine = ranh giới trách nhiệm được khai báo + kiểm soát, không nhất thiết
  là tên thư mục mới.

---

## 1. Naming convention

- **Engine** = một package top-level trong `kinetic_sdk/` sở hữu một bounded
  responsibility (theo mapping ở Phase 0 §5). Tên package GIỮ NGUYÊN để không
  phá vỡ public import paths.
- **Shared contract** = package chỉ chứa contract/primitive, không có
  business logic engine (`tool`, `event`, `secret`, `verify`).
- **Subsystem / tool farm** = các package cung cấp Tool cho Agent
  (`git`, `files`, `terminal`, `web`, `ask_user`, `todo`, `codemap`).
- **Layer lắp ráp** = `cli`, `server` — không chứa business logic engine.

## 2. Engine ownership map (khai báo chính thức)

| Engine | Package(s) | Trách nhiệm (bounded) |
| --- | --- | --- |
| Agent | `agent`, `conversation`, `hooks` | Orchestration, lifecycle, state, session, checkpoint, hooks |
| LLM | `llm` | Model request lifecycle, streaming, normalization, token usage, retry |
| Provider | `provider`, `routing` | Model catalog, discovery, profiles, cost, route |
| Workspace | `workspace` | Filesystem abstraction, scoped root, container workspaces |
| Docker | `terminal/docker.py` (runtime) | Container runtime, wrapper lifecycle |
| Security | `security`, `secret` | Policy, audit, redaction, credential lifecycle |
| Browser | `browser` | Browser lifecycle, automation, session, egress |
| MCP | `mcp` | Client/server/transport/protocol/registry/resources |
| Memory | `memory` | Storage, retrieval, index, consolidation |
| Context | `context` | Budget, token estimate, compaction, injection |
| Subagent | `subagent` | Delegation, pool, orchestrator, budget guard |
| Plugin | `plugin` | Discovery, vetting, load, runtime |
| Skills | `skills` | Discovery, metadata, ranking, activation |
| Observability | `observability` | Logs, metrics, traces, exporters |
| Event | `event` | Publish/subscribe, routing, lifecycle |

## 3. Dependency rules (được kiểm tra tự động)

1. **Không cycle mới:** tập SCC của đồ thị import cấp package không được tăng
   (baseline hiện có 3 cycle logic C1/C2/C3 — xem Phase 0 §3.1; xóa cycle
   được khuyến khích, không áp đặt).
2. **Không import nội bộ chéo mới:** một file không được import
   `kinetic_sdk.<package-khác>.<submodule>` ngoài baseline 260 entry đã ghi.
   Mọi coupling mới PHẢI đi qua public `__init__.py` của package đích.
3. **Không phá public API:** `kinetic_sdk.__all__` được pin chính xác; mọi
   package `__all__` phải giữ là superset của baseline (không xóa tên public).

### Cách thực thi

- `tests/test_architecture.py` — 5 test governance, chạy như mọi test khác
  trong CI (không cần CI riêng).
- `tests/data/architecture_baseline.json` — snapshot 3 nhóm dữ liệu nêu trên.
- `scripts/architecture_governance.py` — kernel phân tích AST (dùng chung cho
  test + generator).
- `scripts/generate_architecture_baseline.py` — regenerate snapshot khi cố
  ý thay đổi kiến trúc (review diff trước khi commit).

## 4. Compatibility strategy

- KHÔNG đổi public import path trong transformation này.
- Mọi thay đổi cấu trúc nội bộ phải giữ `__init__.py` re-export ổn định.
- Root `kinetic_sdk/__init__.py` là hợp đồng bất biến (được test pin).
- CLI entry points `kinetic`/`gow` và server API ổn định (test riêng).

## 5. Điều kiện hoàn thành Phase 1

- [x] 5 architecture tests mới pass trên baseline (`pytest tests/test_architecture.py`).
- [x] Test bắt được violation (đã kiểm chứng thủ công bằng import giả).
- [x] Baseline snapshot khớp code hiện tại (`test_baseline_file_is_current`).
- [x] Tài liệu này ghi rõ naming, ownership, dependency rules, compatibility.
- [ ] (Phase sau) tiếp tục rút gọn baseline cross-imports và cycle.

Trạng thái: **Đã thiết kế + Đã implement (governance tests) + Đã kiểm thử.**