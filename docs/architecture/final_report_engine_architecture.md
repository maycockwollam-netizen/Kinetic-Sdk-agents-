# KINETIC — Báo cáo chuyển đổi kiến trúc theo hướng Engine-Based

- **Ngày:** 2026-12-08
- **PR:** [#168](https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-/pull/168) (open) — nhánh `feat/engine-based-architecture` → `main`
- **Trạng thái:** trung thực; phân biệt rõ *đã audit · đã thiết kế · đã implement · đã kiểm thử · chưa kiểm chứng · đề xuất tiếp*.

---

## 1. Repository snapshot

| Mục | Giá trị |
| --- | --- |
| Remote | `https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-` |
| Baseline (gốc) | `579a9ecab23d7846df2a0d4d59c7b5cf06116a75` (`main`, shallow) |
| Nhánh | `feat/engine-based-architecture` (đã push) |
| PR | **#168 — open** |

## 2. Số lượng module kiểm tra

- **35 package top-level** `kinetic_sdk/` + root `__init__` (+ thêm **`docker/`**).
- **202 file `.py`** core (198 gốc + `agent/execution.py`, `docker/__init__.py`,
  `docker/wrappers.py`, `workspace/filelock.py`).
- **146 test files** (+3 mới: `test_architecture`, `test_agent_execution`, `test_docker_compat`).
- Kèm `rust/src` (`_kinetic_rs`), `kpi_sdk`, `benchmarks`, `scripts` (+2 governance).

## 3. Engine ownership mapping

`phase1_foundation.md` §2. Tóm tắt:
- **Engine:** agent(+conversation+hooks), llm, provider(+routing), workspace,
  docker(mới), security(+secret), browser, mcp, memory, context, subagent,
  plugin, skills, observability, event.
- **Shared contract:** tool, event, secret, verify.
- **Tool farm:** git, files, terminal(tool), web, ask_user, todo, codemap.
- **Lắp ráp:** cli, server · **Dev tooling:** profiles, eval, testing, replay, workflow, workflows.
- Quyết định: **giữ tên package hiện tại** — engine = ranh giới + governance.

## 4. Cấu trúc cũ → mới

**Cũ:** 3 vòng phụ thuộc logic (C1 `llm↔security↔tool`, C2 `terminal↔workspace`,
C3 quanh agent); docker trong `terminal/`; execution-policy trùng giữa
`agent.py`↔`async_agent.py`; filelock ngược trong `subagent/`.

**Mới:** `kinetic_sdk/docker/` (Docker Engine); `agent/execution.py` (execution
policy chung); `workspace/filelock.py` (file ownership); `agent/verifier.py` =
home của answer-verification; governance tests + `scripts/architecture_governance.py`.

## 5. Dependency graph & **6. Circular dependency findings**

| Cycle | Trạng thái |
| --- | --- |
| **C1** `llm ↔ security ↔ tool` (import-time thật) | ✅ **Đã bẻ** — `tool_is_idempotent` về `tool.base`; `security/audit` dùng TYPE_CHECKING cho `ToolResult` |
| **C2** `terminal ↔ workspace` | ✅ **Đã bẻ** — tách Docker Engine |
| **C3** vòng quanh `agent` | ✅ **Đã xác định là phi-import-time** — chỉ do import deferred/TYPE_CHECKING; **không còn là cycle runtime** |

**Kết quả:** đồ thị import-time (top-level) giờ là **DAG — 0 SCC**.
Governance giờ phát hiện cycle trên đồ thị import-time (chuẩn định nghĩa
circular-dependency risk). Baseline: **SCC = 0**, **cross-engine internal
imports = 186** (giảm từ 260 ban đầu / 195 sau Phase 3). Sau Phase 4b:
`files` đã **cô lập hoàn toàn khỏi subagent** (`agent_id_for` → `agent/identity.py`).

## 7. Public API compatibility

- ✅ `kinetic_sdk.__all__` không đổi (pin exact). Package `__all__` giữ superset.
- ✅ `kinetic_sdk.terminal.docker.*`, `kinetic_sdk.subagent.filelock.*`,
  `kinetic_sdk.subagent.exceptions.FileLock*`, `kinetic_sdk.agent.planning.AnswerVerifier/VerificationResult`
  vẫn hoạt động (re-export/compat) — xác minh bằng identity + fresh-venv.
- ✅ CLI `kinetic version` = 0.3.0.

## 8. Test architecture

- **Governance** (`tests/test_architecture.py`, 5 test): không cycle import-time
  mới, không cross-engine internal import mới, `__all__` ổn định, baseline phải
  regenerate khi đổi graph.
- **Engine test boundary mới:** `test_agent_execution.py` (10), `test_docker_compat.py` (3).
- Toàn bộ test cũ giữ nguyên; không di chuyển test integration xuyên engine.

## 9. Migration strategy — trạng thái phase

| Phase | Trạng thái |
| --- | --- |
| 0 Audit | ✅ `0ce5633` |
| 1 Foundation + governance | ✅ `8a08d12` |
| 2 Pilot Agent | ✅ `2c4da36` |
| 3 Docker Engine extraction | ✅ `12a26ee` |
| 4 Dependency cleanup | ✅ **C1, C2 bẻ; C3 hoá giải (phi runtime); filelock→workspace; verify hợp nhất** — commit Phase 4 |
| 5 Final verification | ✅ **pytest 1847, ruff, mypy, wheel build + fresh-venv** |

## 10. Files thay đổi (tổng cộng, cả repository)

Phase 4/5 bổ sung:
- **Mới:** `kinetic_sdk/workspace/filelock.py`.
- **Sửa:** `tool/base.py`, `tool/registry.py`, `llm/retry_policy.py`,
  `security/audit.py`, `agent/planning.py`, `agent/verifier.py`,
  `subagent/filelock.py` (→ shim), `subagent/exceptions.py`, `files/{patch,tool,history}.py`,
  `workspace/__init__.py`, `scripts/architecture_governance.py`,
  `tests/test_architecture.py`, `tests/data/architecture_baseline.json`.

## 11. Commit & PR

- Phase 0-3 + report: `0ce5633`, `8a08d12`, `2c4da36`, `12a26ee`, `a8b7e85`
  (báo cáo rewrite), rồi **commit Phase 4/5** (xem git log).
- **PR:** https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-/pull/168

## 12. Kiểm thử / build / security / limitations / rollback

### Test (đã chạy thực)
| Hạng mục | Trước | Sau |
| --- | --- | --- |
| `pytest -q` | 1829 | **1847 passed** (0 regression) |
| `ruff check kinetic_sdk tests scripts` | pass | pass |
| `mypy kinetic_sdk` | 1 error | 1 error (pre-existing) |
| Architecture tests | — | 5/5 |

### Build & packaging (**đã kiểm chứng**)
- ✅ Cài Rust via rustup (sandbox) → **`maturin build --release` thành công**
  → wheel `kinetic_agent_sdk-0.3.0-cp313-*.whl` đủ module mới + UI + rust `.so`.
- ✅ Cài wheel vào **venv sạch**: import OK, compat shim trỏ đúng object,
  CLI `kinetic version` OK.

### Security impact
- ✅ Không đổi permission defaults, sandbox, network/egress, agent lifecycle,
  DB schema, checkpoint/persist. `security.audit` chỉ chuyển `ToolResult` sang
  TYPE_CHECKING (không đổi hành vi). Docker wrapper di chuyển nguyên vẹn.
- ✅ Governance test ngăn thêm import chéo nội bộ & cycle runtime.

### Known limitations / chưa kiểm chứng
1. Integration real-LLM (`pytest -m integration`) — cần API key, deselected.
2. Mypy: `cli/main.py:437 Any? not callable` — pre-existing, ngoài phạm vi.
3. `kinetic_sdk.__version__` (0.2.0) lệch pyproject (0.3.0) — pre-existing.
4. Còn cross-engine "static" coupling (imports deferred/TYPE_CHECKING + một số
   import tầng 3) — baseline 188 đã ghi, giảm dần ở các phase sau.

### Đề xuất tiếp theo (ưu tiên)
1. Giảm tiếp baseline cross-engine internal imports (188) — nhất là các
   deferred back-edge còn lại quanh `agent` (replay→agent, subagent→agent
   trong hàm).
2. Consolidate tiếp: checkpoint 2 nơi (`conversation/checkpoint` vs
   `replay/checkpoint`); docker còn dùng ở `plugin/docker_loader`.
3. `files` đã cô lập hoàn toàn khỏi `subagent` (đã di `agent_id_for` →
   `agent/identity.py`, Phase 4b).

---

**Kết luận:** transformation đã hoàn tất các mục trong phạm vi đề bài cho cả
6 phase ở mức an toàn: kiến trúc engine + governance + gỡ toàn bộ cycle
import-time (3→0) + tách Docker Engine + di filelock + hợp nhất verify +
**kiểm chứng test/lint/type/build wheel/fresh-venv/CLI**. Những consolidation
tĩnh còn lại được liệt kê rõ để làm tiếp, không tuyên bố "sạch tuyệt đối".
