# 3D-Reconstruction agent workflow

## Scope before reading

- Keep questions and reviews read-only unless edits are requested.
  Before editing, check `git status --short` and relevant local diffs.
  Preserve existing changes. Identify the requested behavior, owner and smallest check.
- Search a named path or symbol with `rg -n -F` in that area. Read matching lines
  and the owning test first. Expand only for a specific caller, contract or
  failure. Reuse findings and summarize logs by first error and counts.
- Skip `build*/`, `.vs/`, `AIAssistant/Cache/`, `AIAssistant/logs/` and
  `AIComputerVision/runs/` even in searches unless the task targets that output.
  Never commit caches, build output, IDE state, logs or secrets. Model weights
  belong in Git LFS only.

## Choose only the applicable route

Paths are repo-relative. Read only matching sections, once. Cross a subsystem
boundary only for a shared contract and verify each affected side separately.
For Python read the common setup plus the selected section.

| Task | Owner and checks |
| --- | --- |
| Instructions or docs only | Stay in docs. Validate references and examples. For this file, architecture or test docs run `cmake "-DSOURCE_DIR=$($PWD.Path)" -P tests/CheckDocs.cmake` from the root in PowerShell. |
| Qt/C++ or CMake | `src/`, `tests/`. Plugins use `src/include/I*.h` and `src/utils/`. See [contracts](Docs/agents/cpp.md) by topic and [build and gates](Docs/agents/cpp-checks.md). |
| Python service | `AIAssistant/` → [service gates](Docs/agents/python.md#aiassistant) (818 mutants, ADR 0032–0069). |
| YOLO training, export or models | `AIComputerVision/` → [cvtrain gates](Docs/agents/python.md#cvtrain). |
| GitHub Actions | `.github/workflows/` → [CI checks](Docs/agents/ci.md). |

## Evidence before edits

For each source change (including tests, scripts and build logic), use
[change-evidence](.agents/skills/change-evidence/SKILL.md) before editing.
Require a measured baseline, a specific reason to change and comparable
after-results per item. Apply the same rule to CI behavior changes.
Keep the diff local. Skip speculative fixes, unrelated formatting and cleanup.

Run the targeted check, then required gates for the affected routes. If a
check fails, isolate the first cause before retrying. When fixing a recurring
defect, add a regression test. Read changing counts from the gate or its output.

Review `git diff --check`, scoped diffs and new files. Report measurements, commands
and any failed or unrun checks. Never infer a pass from missing output.
