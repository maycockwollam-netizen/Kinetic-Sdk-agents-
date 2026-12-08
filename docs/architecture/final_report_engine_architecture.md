# KINETIC — Báo cáo chuyển đổi kiến trúc theo hướng Engine-Based

- **Ngày:** 2026-12-08
- **PR:** [#168](https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-/pull/168) (open) — nhánh `feat/engine-based-architecture` → `main`
- **Trạng thái:** báo cáo trung thực, phân biệt rõ *đã audit · đã thiết kế · đã implement · đã kiểm thử · chưa kiểm chứng · đề xuất tiếp theo*
- **Người thực hiện:** OpenHands agent (theo đề bài transformation)

---

## 1. Repository snapshot

| Mục | Giá trị |
| --- | --- |
| Remote | `https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-` |
| Baseline (gốc) | `579a9ecab23d7846df2a0d4d59c7b5cf06116a75` (`main`, shallow) |
| Nhánh làm việc | `feat/engine-based-architecture` (đã push) |
| PR | **#168 — open** (5 commit, xem §11) |

## 2. Số lượng module được kiểm tra

- **35 package top-level** trong `kinetic_sdk/` + root `__init__.py`
  (agent, ask_user, browser, cli, codemap, context, conversation, eval, event,
  files, git, hooks, llm, mcp, memory, observability, plugin, profiles,
  provider, replay, routing, secret, security, server, skills, subagent,
  terminal, testing, todo, tool, verify, web, workflow, workflows, workspace).
- **201 file `.py`** trong core (198 gốc + 3 mới: `agent/execution.py`,
  `docker/__init__.py`, `docker/wrappers.py`).
- **146 test files** (143 gốc + 3 mới: `test_architecture.py`,
  `test_agent_execution.py`, `test_docker_compat.py`).
- Kèm theo: `kpi_sdk/`, `rust/src/lib.rs` (`_kinetic_rs`), `benchmarks/`,
  `examples/`, `scripts/` (thêm 2 script governance).

## 3. Engine ownership mapping

Bảng đầy đủ ở `phase1_foundation.md` §2. Tóm tắt:

| Bậc | Gồm package | Ghi chú |
| --- | --- | --- |
| **Engine** | agent(+conversation+hooks), llm, provider(+routing), workspace, **docker (mới)**, security(+secret), browser, mcp, memory, context, subagent, plugin, skills, observability, event | 15+1 engine |
| **Shared contract** | tool, event, secret, verify | import khắp nơi được phép |
| **Tool farm** | git, files, terminal(tool), web, ask_user, todo, codemap | cung cấp Tool cho Agent |
| **Lắp ráp** | cli, server | không chứa business logic |
| **Dev tooling** | profiles, eval, testing, replay, workflow, workflows | phát triển độc lập |

> Quyết định: **giữ nguyên tên package hiện tại** — engine = ranh giới + governance,
> không đổi tên đường dẫn (an toàn public API).

## 4. Cấu trúc cũ → mới

**Cũ:** 35 package phẳng; docker runtime ẩn trong `terminal/docker.py`; logic
execution-policy trùng lặp giữa `agent/agent.py` ↔ `agent/async_agent.py`;
3 vòng phụ thuộc logic (C1, C2, C3).

**Mới:**
- `kinetic_sdk/docker/` — Docker Engine (tách khỏi terminal).
- `kinetic_sdk/agent/execution.py` — execution-policy chung sync/async.
- `scripts/architecture_governance.py` + `tests/test_architecture.py` —
  ranh giới engine được kiểm soát tự động.
- `terminal/docker.py` → compat shim (public import cũ giữ nguyên).

## 5. Dependency graph

- Edge matrix top-module sinh bằng AST (đầy đủ tại `phase0_engine_audit.md` §3).
- Governance test khóa mọi thay đổi đồ thị; baseline tại
  `tests/data/architecture_baseline.json`.

## 6. Circular dependency findings

| Cycle | Mô tả | Trạng thái |
| --- | --- | --- |
| **C1** | `llm ↔ security ↔ tool` (qua `tool/registry.py` ↔ `llm.retry_policy`, `security.audit` ↔ `tool.base`) | ⚠️ **Chưa bẻ** — đề xuất tiếp |
| **C2** | `terminal ↔ workspace` | ✅ **Đã bẻ** (Phase 3/4) |
| **C3** | vòng quanh `agent` (`<root>→agent→replay/subagent/context→…`) | ⚠️ **Chưa bẻ** — nhờ deferred import không vỡ runtime, đề xuất tách dần |

Tất cả cycle đều **không phá import-time** (đã xác minh fresh-process import).
Sau khi bẻ C2, số SCC giảm **3 → 2**, cross-engine internal imports baseline
**196 → 195**.

## 7. Public API compatibility

- ✅ `kinetic_sdk.__all__` **không đổi** — được test pin (exact match).
- ✅ Mọi package `__all__` giữ superset baseline (không xóa tên public).
- ✅ `kinetic_sdk.terminal.docker.*` vẫn hoạt động qua compat shim (có test).
- ✅ CLI `kinetic`/`gow` hoạt động (`kinetic version` = 0.3.0).
- ⚠️ **Chưa kiểm chứng:** plugin external, integration real-LLM (deselected
  mặc định, cần API key).

## 8. Test architecture

- **Governance tests** (`tests/test_architecture.py`, 5 test): không cycle mới,
  không cross-engine internal import mới, `__all__` ổn định, baseline phải
  regenerate khi đổi graph. Đã kiểm chứng bắt được violation bằng import giả.
- **Engine test boundary mới** (`test_agent_execution.py` 10 test,
  `test_docker_compat.py` 3 test).
- Toàn bộ test cũ giữ nguyên; không di chuyển test integration xuyên engine.

## 9. Migration strategy — các phase

| Phase | Mô tả | Trạng thái |
| --- | --- | --- |
| 0 | Audit read-only | ✅ done (commit `0ce5633`) |
| 1 | Foundation + governance + compatibility | ✅ done (commit `8a08d12`) |
| 2 | Pilot Agent | ✅ done (commit `2c4da36`) |
| 3 | Core extraction (Docker Engine) | ✅ done một phần (commit `12a26ee`) |
| 4 | Dependency cleanup (bẻ C2) | ✅ C2 done; ⚠️ C1/C3 còn lại |
| 5 | Final verification | ✅ (trừ wheel-build from scratch + integration) |

## 10. Files thay đổi (19 files, +1973 −282)

**Tạo mới (14):**
```
kinetic_sdk/agent/execution.py
kinetic_sdk/docker/__init__.py
kinetic_sdk/docker/wrappers.py
scripts/architecture_governance.py
scripts/generate_architecture_baseline.py
tests/test_architecture.py
tests/test_agent_execution.py
tests/test_docker_compat.py
tests/data/architecture_baseline.json
docs/architecture/phase0_engine_audit.md
docs/architecture/phase1_foundation.md
docs/architecture/phase2_agent_pilot.md
docs/architecture/phase3_docker_engine.md
docs/architecture/final_report_engine_architecture.md (báo cáo này)
```

**Sửa (5):** `agent/agent.py`, `agent/async_agent.py` (delegate → `execution.*`),
`terminal/docker.py` (186 dòng → shim), `workspace/docker_workspace.py`,
2 test file import canonical `kinetic_sdk.docker`.

**Xóa:** không xóa file nào (mọi logic di chuyển đều giữ compat).

## 11. Commit & PR

| Commit | Phase | Nội dung |
| --- | --- | --- |
| `0ce5633` | 0 | Audit read-only |
| `8a08d12` | 1 | Governance foundation + architecture tests |
| `2c4da36` | 2 | Agent pilot (`agent/execution.py`) |
| `12a26ee` | 3/4 | Docker Engine + bẻ C2 |
| `a8b7e85` | Report | Báo cáo (bản này là bản cập nhật) |

**PR:** https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-/pull/168

## 12. Kiểm thử / build / security / limitations / rollback

### Test (đã chạy thực)
| Hạng mục | Trước | Sau |
| --- | --- | --- |
| `pytest -q` | 1829 passed | **1847 passed** (0 regression) |
| `ruff check kinetic_sdk tests` | pass | pass |
| `mypy kinetic_sdk` | 1 error | 1 error (pre-existing) |
| Architecture tests | — | 5/5 pass |

### Build & packaging
- ✅ `pip install -e .` + import đầy đủ; Rust extension `.so` import OK.
- ✅ PR branch đã push lên origin.
- ⚠️ **Chưa kiểm chứng trong sandbox:** build wheel từ đầu (không có Rust
  toolchain); CI sẽ build thật trên 3.10/3.11/3.12 và tự pickup test mới.

### Security impact
- ✅ Không đổi permission defaults, sandbox, network/egress policy, agent
  lifecycle, DB schema, checkpoint/persist format. Docker wrapper di chuyển nguyên vẹn.
- ✅ Governance test chống thêm import chéo nội bộ — giữ security boundary.
- ⚠️ Token người dùng dán trả 401 (không hoạt động) — không ảnh hưởng; nên revoke.

### Known limitations
1. C1, C3 cycle logic chưa bẻ.
2. Chưa consolidate: `files → subagent.filelock`, verify 3 mảnh, checkpoint 2
   nơi, docker còn dùng ở `plugin/docker_loader`.
3. `kinetic_sdk.__version__` (0.2.0) lệch pyproject (0.3.0) — pre-existing.
4. Chưa kiểm chứng wheel from-scratch + integration real-LLM.

### Rollback
- Tách nhánh + một commit/phase → revert từng commit bằng `git revert` hoặc bỏ
  nhánh; `main` không bị đụng. Compat shim + 0 public API change giúp revert an toàn.

### Đề xuất tiếp theo
1. Bẻ **C1** (đưa `tool_is_idempotent` xuống shared `tool/`; `tool/registry`
   tách khỏi `security.policy` bằng Protocol; `security.audit` dùng TYPE_CHECKING).
2. Bẻ **C3** dần (template ADR-0001 + `execution.py`).
3. Di **filelock** khỏi `subagent/` → shared utility.
4. Hợp nhất **verify** (contract + verifier + planning.AnswerVerifier).
5. Regenerate baseline mỗi lần & chạy full suite.

---

**Kết luận (trung thực):** không tuyên bố "toàn repo đã chuyển đổi xong".
Đã hoàn thành vững **Phase 0–2, một phần Phase 3 (Docker Engine) và Phase 4
(bẻ C2)**, với đầy đủ test/verification và phương pháp có thể lặp lại. Các
cycle C1/C3 và consolidation còn lại được liệt kê rõ để làm tiếp.
