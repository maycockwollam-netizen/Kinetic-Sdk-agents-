# Phase 3/4 — Docker Engine extraction & C2 cycle break

- **Ngày:** 2026-12-08
- **HEAD:** sau commit Phase 2 pilot (xem log)

Nội dung này vừa là **Phase 3 (Core Engine Extraction — Docker Engine)** vừa là
**Phase 4 (Integration & Dependency Cleanup — bẻ cycle C2)**. Vì hai việc cùng
đúng một thay đổi nên tài liệu gộp.

---

## 1. Vấn đề

Docker runtime logic rải rác và tạo cycle:

- `workspace/docker_workspace.py` import `kinetic_sdk.terminal.docker`
- `terminal/tool.py` import `kinetic_sdk.workspace.base`
- ⇒ **cycle C2 `terminal ↔ workspace`** (một trong 3 cycle logic ghi ở Phase 0).

Ngoài ra Engine map (Phase 1) gán "Docker Engine = container runtime" nhưng
chưa có package riêng.

## 2. Quyết định

- Tạo **`kinetic_sdk/docker/`** — Docker Engine: package độc lập, sở hữu
  container argv builders (`docker_exec_wrapper` / `docker_run_wrapper`) và
  `SandboxWrapperError`.
- `kinetic_sdk/terminal/docker.py` trở thành **compat shim** re-export từ
  `kinetic_sdk.docker` — mọi import cũ vẫn hoạt động (bắt buộc theo Phase 7).
- `workspace/docker_workspace.py` import từ `kinetic_sdk.docker` (public API,
  depth 2 — không tính là cross-engine internal import).
- Các test sử dụng wrapper chuyển sang import `kinetic_sdk.docker`; thêm
  `tests/test_docker_compat.py` chốt tính tương thích.

## 3. Kết quả

| Chỉ số | Trước | Sau |
| --- | --- | --- |
| Số SCC (cycle) trong baseline | 3 | **2** (C2 đã bẻ) |
| Cross-engine internal imports baseline | 196 | 195 |
| Package có `__all__` | 35 | 36 (+docker) |

- `workspace` không còn phụ thuộc `terminal`; `terminal → workspace` chỉ còn 1
  chiều (linear, không phải cycle). `docker` không phụ thuộc engine nào.
- Public import cũ `kinetic_sdk.terminal.docker.*` vẫn parse được (shim test).

## 4. Xác minh

| Hạng mục | Kết quả |
| --- | --- |
| `pytest -q` (full suite) | **1847 passed** (1829 baseline + 5 governance + 10 execution + 3 docker compat), 0 regression |
| `ruff check kinetic_sdk tests scripts` | All checks passed |
| `mypy kinetic_sdk` | 1 lỗi pre-existing (cli/main.py:437), không phát sinh mới |
| Architecture tests | pass (baseline đã regenerate cho 2 SCC / 195 cross) |

## 5. Ghi chú cho Phase 4 tiếp

- Còn 2 cycle logic: **C1 `llm ↔ security ↔ tool`** (qua `tool/registry.py`) và
  **C3 vòng quanh agent**. C1 có thể bẻ bằng cách cho `tool/registry.py` đừng
  import `llm.retry_policy`/`security.policy` (chuyển kiểu gọi hoặc đưa logic
  xuống shared layer); C3 là hệ quả agent ôm nhiều trách nhiệm — cần tách dần
  theo template ADR-0001 + `agent/execution.py`.

Trạng thái: **Đã thiết kế + Đã implement + Đã kiểm thử.**