# KINETIC — Engine-Based Architecture Transformation: Final Report

- **Ngày:** 2026-12-08
- **Trạng thái báo cáo:** trung thực, phân biệt rõ *đã audit / đã thiết kế /
  đã implement / đã kiểm thử / chưa kiểm chứng / đề xuất*.
- **Nhóm thực hiện:** OpenHands agent (theo đề bài transformation).

---

## 1. Repository snapshot và commit SHA

| Mục | Giá trị |
| --- | --- |
| Remote | `https://github.com/maycockwollam-netizen/Kinetic-Sdk-agents-` |
| Baseline HEAD | `579a9ecab23d7846df2a0d4d59c7b5cf06116a75` (branch `main`, shallow) |
| Nhánh làm việc | `feat/engine-based-architecture` |
| Commit thay đổi | `0ce5633` (Phase 0) · `8a08d12` (Phase 1) · `2c4da36` (Phase 2) · `12a26ee` (Phase 3/4) |

> ⚠️ **Chưa kiểm chứng (push/PR):** không thể `git push` — `GITHUB_TOKEN`
> (OAuth `ghu_`) bị GitHub từ chối 403 ("Permission denied ... denied to
> maycockwollam-netizen"). Là credit có sẵn trong repo, read-only cho git
> contents. Người dùng cần push bằng credential write-capable (hoặc nhận
> patch/file từ agent) và mở PR nếu muốn.

## 2. Tổng số module được kiểm tra

- **35 package top-level** trong `kinetic_sdk/` (agent, ask_user, browser, cli,
  codemap, context, conversation, eval, event, files, git, hooks, llm, mcp,
  memory, observability, plugin, profiles, provider, replay, routing, secret,
  security, server, skills, subagent, terminal, testing, todo, tool, verify,
  web, workflow, workflows, workspace) + root `__init__.py`.
- **198→201 file `.py`** (sau thêm `agent/execution.py`, `docker/__init__.py`,
  `docker/wrappers.py`).
- Ngoài: `tests/` (143→146 test files), `kpi_sdk/`, `rust/src/lib.rs`
  (`_kinetic_rs`), `benchmarks/`, `examples/`, `scripts/`.

## 3. Engine ownership mapping (đã audit + đã thiết kế)

Theo bảng chi tiết ở `phase0_engine_audit.md` §5 và `phase1_foundation.md` §2.
Tóm tắt: 16 Engine (Agent, Execution[later], LLM, Provider, Workspace, Docker,
Security, Browser, MCP, Memory, Context, Subagent, Plugin, Skills,
Observability, Event) + shared contracts (tool, event, secret, verify) + tool
farm (git/files/terminal-tool/web/ask_user/todo/codemap) + lắp ráp
(cli/server).

**Đã implement Engine mới:** Docker Engine (`kinetic_sdk/docker/`).
**Đã implement nội bộ Engine mới:** `kinetic_sdk/agent/execution.py` (Execution
policy của Agent Engine).

## 4. Cấu trúc cũ

Flat top-level packages; docker runtime nằm trong `terminal/docker.py`;
execution-policy logic trùng lặp trong `agent/agent.py` + `agent/async_agent.py`
→ cycle `terminal ↔ workspace`.

## 5. Cấu trúc mục tiêu

Theo engine map (Phase 1). Nhấn mạnh: **giữ nguyên tên package hiện tại**
(quyết định của người dùng), engine = ranh giới + governance, không đổi tên
đường dẫn. Bổ sung package `docker/` (Docker Engine) và module `agent/execution.py`.

## 6. Dependency graph

Có trong `phase0_engine_audit.md` §3 (edge matrix top-module). **Sau Phase 3/4**:
- SCC (cycle) từ **3 → 2** (đã bẻ `terminal ↔ workspace`).
- Cross-engine internal imports (ngoài shared contracts) baseline từ
  **196** → **195**.

## 7. Circular dependency findings

`phase0_engine_audit.md` §3.1. Ba cycle logic ban đầu:
- **C1 `llm ↔ security ↔ tool`** — CHƯA bẻ (đề xuất Phase sau).
- **C2 `terminal ↔ workspace`** — **ĐÃ BẺ** (Phase 3/4, commit `12a26ee`).
- **C3 vòng quanh `agent`** (`<root>→agent→replay/subagent/context→agent`) —
  CHƯA bẻ (nhờ deferred imports nên không vỡ runtime; đề xuất tách dần).
- Tất cả cycle đều **không phá import-time** (đã xác minh bằng fresh-process
  import), nên đây là coupling logic cần giảm, không phải lỗi đang chặn.

## 8. Public API compatibility (đã kiểm thử)

- `kinetic_sdk.__all__` **không đổi** — được `test_no_new_..._root_all_is_stable`
  (exact match) khóa.
- Package `__all__` đều giữ là superset baseline (không xóa public name).
- `kinetic_sdk.terminal.docker.*` vẫn hoạt động (compat shim → docker), có
  `tests/test_docker_compat.py`.
- CLI `kinetic`/`gow` hoạt động (`kinetic version` = 0.3.0; `python -m
  kinetic_sdk.cli --help` OK).
- **Chưa kiểm chứng:** plugin external, integration real-LLM (cần API key,
  bị deselect mặc định).

## 9–10. Files đã tạo / đã sửa (19 files, +1973 −282)

**Tạo mới:**
- `kinetic_sdk/agent/execution.py`
- `kinetic_sdk/docker/__init__.py`, `kinetic_sdk/docker/wrappers.py`
- `scripts/architecture_governance.py`, `scripts/generate_architecture_baseline.py`
- `tests/test_architecture.py`, `tests/test_agent_execution.py`,
  `tests/test_docker_compat.py`, `tests/data/architecture_baseline.json`
- `docs/architecture/phase0_engine_audit.md`, `phase1_foundation.md`,
  `phase2_agent_pilot.md`, `phase3_docker_engine.md`, `final_report_…md`

**Sửa:**
- `kinetic_sdk/agent/agent.py`, `kinetic_sdk/agent/async_agent.py` (delegate →
  `execution.*`)
- `kinetic_sdk/terminal/docker.py` (giảm 186 dòng → compat shim)
- `kinetic_sdk/workspace/docker_workspace.py` (import `kinetic_sdk.docker`)
- `tests/test_docker_wrapper_hardening.py`, `tests/test_server_eval_docker.py`
  (import canonical `kinetic_sdk.docker`)

**Xóa:** không xóa file nào (tất cả logic di chuyển đều giữ compat).

## 11. Engines đã được tách / thay đổi

- **Docker Engine** (`kinetic_sdk/docker/`) — tách khỏi `terminal/`, bẻ C2.
- **Agent Engine** (nội bộ) — thêm `agent/execution.py`, gỡ trùng lặp
  sync/async cho execution-policy (tiếp nối ADR-0001).
- Governance tests xác lập ranh giới cho **toàn bộ engine** (chống hồi quy).

## 12. Tests / build / security / limitations / rollback

### Tests (đã kiểm thử, chạy thực)
| Hạng mục | Trước | Sau |
| --- | --- | --- |
| `pytest -q` | 1829 passed / 11 skip / 13 deselected | **1847 passed** / 11 skip / 13 deselected |
| `ruff check kinetic_sdk tests` | pass | pass |
| `mypy kinetic_sdk` | 1 error (cli/main.py:437) | 1 error giữ nguyên (pre-existing) |
| Architecture tests | — | 5/5 pass + bắt được violation (đã verify) |

### Build & packaging (chưa kiểm chứng một phần)
- `pip install -e .` + import OK; Rust extension `.so` import OK; editable cài
  phản ánh code mới.
- ⚠️ **Chưa kiểm chứng:** không thể build wheel từ đầu trong sandbox (không có
  Rust toolchain / cargo). CI (`test.yml`) sẽ build thật trên
  3.10/3.11/3.12 — tự pickup các test mới (không cần sửa workflow).

### Security impact
- Không đổi permission defaults, sandbox, agent lifecycle, network policy, DB
  schema, checkpoint/persist format. Docker wrapper di chuyển nguyên vẹn.
- Architecture tests chống thêm import chéo nội bộ (giữ security boundary).
- ⚠️ Không gửi/nhận secret qua mạng; không đổi hành vi SSRF/egress.

### Known limitations
1. Chưa bẻ C1 và C3 cycle logic.
2. Chưa consolidate: `files → subagent.filelock` (phụ thuộc ngược subagent),
   verify 3 mảnh, checkpoint 2 nơi, docker còn dùng ở `plugin/docker_loader`.
3. `kinetic_sdk.__version__` (0.2.0) không khớp pyproject (0.3.0) — pre-existing.
4. Chưa thêm Engine con hiển thị trong `__init__.py` root (không bắt buộc).
5. Chưa kiểm chứng build wheel từ đầu + integration real LLM + push/PR.

### Rollback strategy
Nhánh tách `feat/engine-based-architecture`, mỗi phase một commit → có thể:
`git revert <sha>` (từng commit) hoặc bỏ nhánh (không đụng `main`). Compat
shim + 0 public API change giúp revert an toàn. `main` chưa bị đụng.

### Đề xuất Phase tiếp theo
1. Bẻ **C1** (đưa `tool_is_idempotent` từ `llm/retry_policy` xuống shared
   `tool/`, tách `tool/registry.py` khỏi `security.policy` bằng Protocol,
   `security/audit.py` dùng TYPE_CHECKING thay vì import `tool.base`).
2. Bẻ **C3** dần (template ADR-0001 + `execution.py`): tách thêm khối stateful
   khỏi `Agent`/`AsyncAgent`.
3. Di **filelock** khỏi `subagent/` → shared utility (dùng chung files/ + subagent).
4. Hợp nhất **verify** (contract + verifier + planning.AnswerVerifier).
5. Regenerate baseline mỗi lần & chạy full suite.

---

**Kết luận trung thực:** transformation **KHÔNG** tuyên bố "toàn repo đã
chuyển đổi xong". Đã hoàn thành vững: **Phase 0 audit, Phase 1 governance,
Phase 2 Agent pilot, một phần Phase 3 (Docker Engine) và Phase 4 (bẻ C2)** —
với đầy đủ test/verification và method có thể lặp lại. Các cycle C1/C3 và
consolidation còn lại được liệt kê rõ ràng để làm tiếp.