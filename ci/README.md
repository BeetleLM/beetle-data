# CI workflow

`ci.yml` here is the GitHub Actions workflow for this repo (install `-e .[dev]`,
run the toy pipeline, and `pytest -q` on Python 3.10–3.12).

It lives under `ci/` rather than `.github/workflows/` only because the initial
push was made with a token lacking the `workflow` OAuth scope. To activate it:

```bash
gh auth refresh -s workflow          # grant the workflow scope (one-time)
mkdir -p .github/workflows
git mv ci/ci.yml .github/workflows/ci.yml
git commit -m "Enable CI workflow"
git push
```
