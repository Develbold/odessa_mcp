# odessa_mcp developer entry points.
#
# INV-05 hard enforcement (INTENT C5): `make verify-inv05` proves the operator
# gate is actually wired -- `git config core.hooksPath` resolves to `.githooks`
# and the operator watchlist exists -- and exits NONZERO when either half is
# missing. A missing hook or watchlist is a hard failure, never a skip.
# `verify` (the default goal) runs it first, and `ship` runs `verify`, so the
# check cannot be bypassed by choosing another target.

SHELL := /bin/sh

.DEFAULT_GOAL := verify

.PHONY: verify ship verify-inv05 test

# Default verification path: the INV-05 enablement proof, then the suite.
verify: verify-inv05 test

# Ship path: nothing lands without the default verification path.
ship: verify

test:
	uv run pytest

# Fail nonzero -- never skip -- when the pre-commit hook is not wired to
# `.githooks` or the operator watchlist is absent or directive-free. Reads only
# the repository it runs in, so a controlled temp repo can prove the mechanism
# in a fresh checkout with no operator state.
verify-inv05:
	@set -eu; \
	repo_root=$$(git rev-parse --show-toplevel 2>/dev/null) || { \
		printf '%s\n' \
			"verify-inv05: FAIL -- no git repository here; the INV-05 gate cannot be proven." \
			"Run this target from inside the checkout." >&2; \
		exit 1; \
	}; \
	cd "$$repo_root"; \
	hooks_path=$$(git config --get core.hooksPath || true); \
	if [ "$$hooks_path" != ".githooks" ]; then \
		printf '%s\n' \
			"verify-inv05: FAIL -- the INV-05 pre-commit hook is not wired." \
			"  git config core.hooksPath is \"$${hooks_path:-<unset>}\"; expected \".githooks\"." \
			"  Fix: git config core.hooksPath .githooks" >&2; \
		exit 1; \
	fi; \
	hook_file="$$repo_root/.githooks/pre-commit"; \
	if [ ! -x "$$hook_file" ]; then \
		printf '%s\n' \
			"verify-inv05: FAIL -- $$hook_file is missing or not executable." \
			"  A wired but unexecutable hook is silently ignored by git; repair the checkout." >&2; \
		exit 1; \
	fi; \
	watchlist=$${PERSONAL_DATA_WATCHLIST:-.odessa_state/personal_data_watchlist.txt}; \
	if [ ! -f "$$watchlist" ]; then \
		printf '%s\n' \
			"verify-inv05: FAIL -- the operator watchlist is absent." \
			"  Expected $$watchlist (or PERSONAL_DATA_WATCHLIST) under $$repo_root." \
			"  The scan fails closed without operator state; supply the watchlist, never skip." >&2; \
		exit 1; \
	fi; \
	if ! grep -q -v -e '^[[:space:]]*$$' -e '^[[:space:]]*#' "$$watchlist"; then \
		printf '%s\n' \
			"verify-inv05: FAIL -- the operator watchlist carries no directives." \
			"  The scan fails closed on an empty watchlist; add at least one uni:/bi: line to $$watchlist." >&2; \
		exit 1; \
	fi; \
	printf '%s\n' \
		"verify-inv05: OK -- pre-commit hook wired to .githooks; operator watchlist present at $$watchlist."
