# CerebEras: Environment Setup and Requirements

A reproducible Python environment for coding a generative cerebellar model under a set of "Power of 10" style coding rules (adapted from Holzmann's *The Power of Ten*, which targets C, to Python numerical code). This file summarises the rules, the tools that enforce them, and how to rebuild the environment from scratch.

Tested on: Linux, Python 3.13.15, uv, NVIDIA RTX 3050 Laptop GPU (4 GB), driver reporting CUDA 13.4.

## 1. Requirements

**System**
- Linux (commands below use bash; Windows and macOS need small adjustments)
- git
- [uv](https://docs.astral.sh/uv/) (manages Python, the virtual environment and the lockfile)
- Optional, for GPU runs: an NVIDIA GPU with a driver that supports CUDA 13 (check with `nvidia-smi`, "CUDA Version" at top right). No system CUDA toolkit is needed, because the JAX wheels bundle their own runtime.

**Python:** 3.13 (pinned in `.python-version`, `requires-python = ">=3.13"`)

**Runtime dependencies (versions as tested)**

| Package | Version | Role |
|---|---|---|
| jax[cuda13] | 0.12.1 | Numerics, jit, explicit PRNG. Use plain `jax` for CPU only |
| numpy | 2.5.5 | Arrays |
| scipy | 1.18.1 | Solvers, sparse ops |

**Dev dependencies (versions as tested)**

| Package | Version | Role |
|---|---|---|
| ruff | 0.17.8 | Linting, complexity and length limits |
| pyright | 1.1.414 | Strict type checking |
| pytest | 9.2.0 | Tests |
| pytest-timeout | 2.4.0 | Hung tests fail instead of stalling |
| hypothesis | 6.177.1 | Property-based tests |
| jaxtyping | 0.3.11 | Shape and dtype annotations |
| beartype | 0.23.1 | Runtime enforcement of annotations |
| pre-commit | 4.7.0 | Runs checks on every commit |

`uv.lock` is the source of truth for exact versions, including transitive dependencies. Commit it.

**pip-style list (for people not using uv).** This is a convenience copy, so prefer `uv sync`:

```
jax[cuda13]==0.12.1
numpy==2.5.5
scipy==1.18.1
ruff==0.17.8
pyright==1.1.414
pytest==9.2.0
pytest-timeout==2.4.0
hypothesis==6.177.1
jaxtyping==0.3.11
beartype==0.23.1
pre-commit==4.7.0
```

## 2. The rules

| # | Rule | Plain English | Enforced by |
|---|---|---|---|
| 1 | Bounded loops | Every loop has a hard maximum; hitting it raises an error | Custom AST lint (not yet written), `pytest-timeout` as a safety net |
| 2 | Fixed memory in the core loop | Allocate once at init, static shapes inside the step | `jax.jit` on the core step, a memory-flat test |
| 3 | Assertions on the numerics | At least two checks per core function (shape, dtype, finiteness, bounds); raise explicit exceptions, not bare `assert` | `jaxtyping` + `beartype`, tests that checks fire |
| 4 | Smallest scope | No mutable module globals; frozen config; `Final` constants | ruff `PLW0603`, `PLW2901`, pyright |
| 5 | Check results, validate inputs | Check solver status, no bare `except`, wrap important library calls | ruff `E722`, `BLE001`, `S110`, pyright |
| 6 | Zero warnings from day one | Strict type checking and linting; warnings are errors | ruff, pyright strict, `filterwarnings = error`, CI |
| 7 | Explicit randomness and determinism | One seeded source passed explicitly; same seed gives same output within a stated tolerance | Run-twice test, ruff `NPY002` |
| 8 | Every run fully described | Frozen config plus git hash saved with each output | Reproduction test |
| 9 | Biological invariants as tests | Sparsity, firing-rate range, bounded weights, no runaway activity | pytest at toy scale |
| 10 | Short functions | At most 60 statements, complexity at most 10 | ruff `PLR0915`, `C901` |

Status: the tooling for rules 3 to 6 and 10 is configured. Rules 1, 7, 8 and 9 need project code and tests that do not exist yet. Rule 2's enforcement only applies once the core step is jitted. The thresholds (60 statements, complexity 10, two checks per function) are carried over from C practice and are starting points, not validated values for numerical Python.

**Scope:** the rules apply to model code. Libraries are treated as untrusted components, so wrap the calls that matter (solvers, sparse ops, RNG) in your own checked functions.

## 3. Setup from scratch

```bash
# 1. Install uv (Linux/macOS)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create the project and pin Python
uv init --lib cerebellar-model
cd cerebellar-model
uv python pin 3.13
uv run python --version          # expect 3.13.x

# 3. Dependencies
uv add numpy scipy "jax[cuda13]"
uv add --dev ruff pyright pytest hypothesis pytest-timeout jaxtyping beartype pre-commit
```

For an existing uv project, skip `uv init` and start from the pin step. For CPU-only machines, use `uv add jax` instead of `"jax[cuda13]"`.

**4. Append to `pyproject.toml`** (edit in place if these tables already exist, since TOML does not allow duplicate tables):

```toml
[tool.ruff.lint]
select = ["E", "F", "B", "UP", "I", "RUF", "PL", "C90", "BLE", "S", "NPY"]
ignore = ["F722"]                  # jaxtyping shape strings trip F722

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S101", "PLR2004"]   # pytest uses assert and magic numbers

[tool.ruff.lint.pylint]
max-statements = 60                # rule 10

[tool.ruff.lint.mccabe]
max-complexity = 10                # rule 10

[tool.pyright]
typeCheckingMode = "strict"
pythonVersion = "3.13"
include = ["src", "tests"]

[tool.pytest.ini_options]
filterwarnings = ["error"]         # rule 6
timeout = 300                      # rule 1 safety net
testpaths = ["tests"]
```

**5. Smoke test**

```bash
mkdir -p tests
cat > tests/test_smoke.py << 'EOF'
import jax


def test_jax_runs() -> None:
    assert len(jax.devices()) >= 1
EOF
```

**6. Pre-commit**

```bash
cat > .pre-commit-config.yaml << 'EOF'
repos:
  - repo: local
    hooks:
      - id: ruff
        name: ruff
        entry: uv run ruff check
        language: system
        types: [python]
      - id: pyright
        name: pyright
        entry: uv run pyright
        language: system
        types: [python]
        pass_filenames: false
EOF
uv run pre-commit install
```

**7. Gitignore**

```bash
cat > .gitignore << 'EOF'
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.hypothesis/
EOF
```

**8. GPU memory (small cards).** JAX preallocates most GPU memory by default, which is a problem on a 4 GB card and also hides real usage from a memory-flat test:

```bash
echo 'export XLA_PYTHON_CLIENT_PREALLOCATE=false' >> ~/.bashrc
source ~/.bashrc
```

**9. Verify**

```bash
uv run python -c "import jax; print(jax.devices())"   # expect a CudaDevice, not only CPU
uv run ruff check .
uv run pyright
uv run pytest
```

**10. Commit**, including `uv.lock`, `.python-version` and `.pre-commit-config.yaml`.

## 4. Rebuilding from an existing clone

```bash
git clone <repo-url> && cd <repo>
uv sync                          # recreates .venv from uv.lock with the pinned Python
uv run pre-commit install
uv run pytest
```

## 5. Daily commands

```bash
uv run pytest                    # tests
uv run ruff check .              # lint
uv run ruff check --fix .        # lint and auto-fix
uv run pyright                   # strict type check
uv add <pkg>                     # add a dependency
uv add --dev <pkg>               # add a dev dependency
uv sync                          # rebuild the env from the lockfile
```

Always run through `uv run` (or activate `.venv`), otherwise you may hit the system Python. Ruff and pyright also run on every `git commit`; avoid `--no-verify`.

## 6. VSCodium notes

- VSCodium uses the Open VSX registry, so Microsoft's Pylance is unavailable. Use the Ruff extension and **basedpyright** for inline type errors. Treat `uv run pyright` as the source of truth, since the extension may differ slightly.
- Select `.venv/bin/python` as the interpreter.
- Launch the editor from a terminal (`codium .`) so it inherits `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

Suggested `.vscode/settings.json`:

```json
{
  "python.defaultInterpreterPath": ".venv/bin/python",
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["tests"],
  "[python]": {
    "editor.codeActionsOnSave": { "source.fixAll.ruff": "explicit" }
  }
}
```

## 7. Known caveats

- **Disk size:** the CUDA JAX extra pulls in the NVIDIA runtime wheels (cuBLAS, cuDNN and others), which are several GB. For CPU-only development use plain `jax`, and keep the GPU build as an optional extra.
- **Existing code and strict mode:** strict ruff and pyright on code written without them usually produce many findings. Fix them in batches or restrict pyright's `include` while migrating.
- **Build backend pin:** the generated `[build-system]` pins `uv_build` to a version range. If your uv is newer than the range, loosen it.
- **pyright** downloads a Node.js runtime on first run.
- **CI** (for example GitHub Actions) has no GPU, so keep tests runnable on CPU at toy scale.
- **Versions:** the table above reflects what was installed in December 2026. Re-check the `jax[cuda13]` extra name against JAX's install docs if installation fails on a later date.
