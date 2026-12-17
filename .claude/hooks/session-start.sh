#!/bin/bash
# SessionStart hook for Claude Code on the web.
#
# Installs PorosityFE in editable mode with the [all] extras (web +
# dev + docs) so a fresh container can immediately run the project's
# real gate: `python -m pytest tests/`, `ruff check .`, mypy and
# `streamlit run app.py`.
#
# mypy's contract is the CI lint job's `numpy<2` stubs (numpy 2.x stubs
# surface unrelated errors -- see the pinning comment in
# .github/workflows/tests.yml). That pin gets an environment of its own,
# $LINT_ENV below, which only mypy uses:
#
#   ~/.cache/porosity-fe-lint/bin/python -m mypy porosity_fe porosity_fe_analysis.py
set -euo pipefail

# Only run inside the remote (Claude Code on the web) container. Local
# dev environments manage their own venv.
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-$(pwd)}"

# Skip the `pip install --upgrade pip` that CI runs: the web-session
# container uses a Debian-managed pip that can't uninstall itself
# ("Cannot uninstall pip ..., RECORD file not found"). The shipped pip
# is new enough to resolve our deps.
pip install -e ".[all]"

# Lint-env pin: matches .github/workflows/tests.yml so mypy produces the
# same diagnostics here as in CI. It must not go into the environment
# above: SciPy needs NumPy 2 at run time, and with `numpy<2` beside it
# `import porosity_fe` fails (so does every test). The venv sees the
# system packages (mypy, matplotlib's stubs, the editable install) and
# shadows only NumPy.
LINT_ENV="${POROSITY_FE_LINT_ENV:-$HOME/.cache/porosity-fe-lint}"
python3 -m venv --system-site-packages "$LINT_ENV"
"$LINT_ENV/bin/pip" install "numpy<2"
