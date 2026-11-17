# Repo-managed git hooks

Enable once per clone (`core.hooksPath` is local config and is not cloned):

```bash
./.githooks/install.sh        # = git config core.hooksPath .githooks
```

`pre-commit` runs two checks, all standard library only (Python 3.11+):

| Check | Blocks | Configure |
|---|---|---|
| `check-notebook-outputs.py` | cell outputs in staged notebooks that are not whitelisted (`notebooks/*` keep theirs), and in any notebook whose code reads restricted data | `notebook-output-whitelist.txt`, `restricted-patterns.txt` |
| `check-restricted.py` | staged files under `restricted/`, data files, and figures named after restricted data | `restricted-patterns.txt`, `restricted-allowlist.txt` |

- Only staged content is inspected.
- Bypass once, deliberately: `git commit --no-verify`.
