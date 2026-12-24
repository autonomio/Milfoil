# Install and upgrade

Use Python 3.11 or later in a fresh virtual environment. The full CI workflow runs on CPython 3.13 and Ubuntu. From a [checkout](https://github.com/autonomio/Milfoil) run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[solvers]'
milfoil --version
python -c 'from milfoil import report; print(report("balance")["prediction"]["outputs"])'
```

On Windows use `.venv\Scripts\Activate.ps1` in PowerShell. The prediction should give a final volume of 16 L and an increase of 4 L. Use `python -m milfoil` if the console script is outside your PATH. Keep the environment available to processes that invoke it.

## Choose a setup

| Install from the checkout | Use it for |
| --- | --- |
| `python -m pip install .` | Python API, CLI, JSON agent, catalogs, exact intervals and basic predictions |
| `python -m pip install '.[solvers]'` | Also install Z3, SciPy, PyMC, SimPy, ArviZ, CoolProp, clingo, pyAgrum, OpenSpiel and AEON for solver plans and model checks |
| `python -m pip install -e '.[solvers,notebook]'` | Develop in place and run the [three research notebooks](research.md) |
| `python -m pip install -e '.[benchmark]'` | Reproduce the pinned Z3 connection benchmark |

A wheel contains the Python modules, catalogs, data tables, notices and two Codex skills. Keep a checkout for the examples, notebooks, benchmarks, import scripts and Lean project. Use `pip install '.[solvers]'` again after updating a non-editable checkout. Reinstall after changing metadata or dependencies even for an editable install. [Code beside a model](plans.md#add-code-to-the-model) needs macOS or Linux.

## Follow the production release

On macOS, with Git, uv, Node.js, npm and Rust installed, run `python3 scripts/sync_local.py --enable` from the checkout. This installs a per-user LaunchAgent that checks the Milfoil repository’s `main` branch every five minutes. It builds in a temporary directory, updates the Milfoil uv tool and refreshes the Codex skill link. New processes use the updated release. Restart an open workbench to load it.

The updater uses the Python, Codex and Claude versions in the [production image](../Dockerfile) and the same [dependency constraints](../constraints.txt). It keeps the provider tools in `~/.local/share/milfoil/runtime`. Your system CLIs, checkout and research libraries stay in place. See `~/.local/share/milfoil/sync.log` for results. Use `--disable` to stop the timer or omit both flags for a single sync.

## External tools

- **Lean.** Use [elan](https://lean-lang.org/install/manual/) with the [pinned 4.12.0 toolchain](../lean/lean-toolchain). Check `lean --version` for standalone certificates. For Mathlib and composition work run `cd lean`, `lake exe cache get` and `lake build`, then return to the repository root.
- **CalculiX.** Put `ccx` on PATH. On Ubuntu the CI package is `calculix-ccx`. Test with `milfoil examples/calculix/pressure.json` and inspect the physical feasibility evidence.
- **Documents and models.** [Composition](research.md) reads PDF text with Poppler's `pdftotext`. Only model-backed operations require a signed-in Codex CLI or an API client. Calculations, catalog lookups and the JSON agent work without credentials.
- **Codex.** Link the [direct skill](agents.md#codex) or opt in to [chat memory](world-model.md). On systems with restricted symbolic links, run the CLI directly if linking is unavailable.

## Upgrade from an earlier checkout

Install Milfoil in a clean environment. The distribution, Python imports, CLI, skill and JSON version prefix now use `milfoil`. Use `.[solvers]` for optional solvers. Existing chat databases retain their storage schema. For older experiments, update the source version to `milfoil/experiment/v1` and rerun. Keep the original runtime for replay of archived receipts. Reinstall pinned texts with `milfoil texts install` if needed.

If a skill still points to an old environment, inspect its link under `$CODEX_HOME/skills` (default `~/.codex/skills`). Move the old link aside before installing again. Installers leave existing local copies untouched.

## Diagnose an installation

Run `python -m pip check`, `python -m milfoil --version` and `milfoil --version` in the same shell. Different versions usually indicate a PATH mismatch. Inspect the solver's `details` for a missing import, native executable, project or input file. A successful process can contain `unavailable` or `skipped` results.

For the repository test suite install the solvers and native tools above. Run `python -m unittest discover -s tests -v` and review any skips. The [CI workflow](../.github/workflows/milfoil.yml) also runs installed commands outside the checkout and replays the reference fixtures.

## Numerical kernels

Source builds with `rustc` available compile the [scalar kernels](../kernelplan/README.md) into the wheel during installation. A build without Rust uses the same operation graphs in Python. Installed wheels need no compiler at runtime. Check the installed backend outside the checkout with `python -c "from formalgen.numerics import BACKEND; print(BACKEND)"`. Running from the source directory uses the local modules, which can shadow an installed wheel.
