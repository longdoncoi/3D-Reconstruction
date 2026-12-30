# Python checks

Use the affected package as the working directory in a dedicated PowerShell
session. Use Python 3.11 with that package's test environment provisioned
by `python -m pip install --require-hashes -r requirements-test.lock`.
Avoid training or full ML installs for static checks.

Start with the reproducer. Run the complete matching block for code changes.
Check each exit code so a later command cannot mask a failure. Both packages
require 100% statement and branch coverage. Add a mutant and its killing test
with each new guard. Keep MIN_MUTANTS in the package's mutation script.
Update affected claims in its tracked `Docs/SCORECARD.md` from measured results.

## AIAssistant

From `AIAssistant/` follow `.github/workflows/Build-Python-ci.yml`.
Use the leak-checking suite runner. Plain discovery misses this gate.
Keep the syntax check scoped to evals and src.

```powershell
python -m ruff check .
python -m compileall -q evals src
python -m mypy src/ai_assistant
$env:PYTHONPATH = 'src'
lint-imports --no-logo
python -m coverage run -m tests.run_suite
python -m coverage report
python scripts/mutation_check.py --jobs 2
```

For path or sandbox changes also check Windows and Linux behavior via
`python -m unittest tests.unit.test_sandbox tests.unit.test_path_utils -v`.
For dependency changes run `python scripts/dependency_audit.py`.

## cvtrain

From `AIComputerVision/` follow `.github/workflows/Build-cvtrain-ci.yml`.

```powershell
python -m ruff check .
python -m mypy
python -m compileall -q cvtrain tests scripts
python -m coverage run -m unittest discover -s tests -v
python -m coverage report
python scripts/mutation_check.py
```

CI runs gates on Linux and Windows. Keep the full Linux mutation sweep and
the Windows `--files cvtrain/fsio.py` recheck. Use the sandbox runner and
keep local data and models out of tests.

For exports keep Git LFS `Models/*.onnx`, `Models/manifest.json` provenance
and filenames in `src/include/AIConstants.h` synchronized. AppConstants.h
only includes them. `src/core/AppManifest.json` is authored and tracked.
Check `AIComputerVision/tests/test_contract.py` for the shared contract.
