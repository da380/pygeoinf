# Contributing

## Development setup

Install the package with its development dependencies, then install the git
hooks:

```bash
poetry install --with dev --all-extras
poetry run pre-commit install
```

On `git commit`, `pre-commit` runs Ruff (linting with `--fix`, then
formatting) and `nbstripout`, and refuses commits made directly on `main`.

The test suite is not a hook. CI runs it on Linux, Windows and macOS on every
pull request to `main` and on `main` itself, but not on pushes to other
branches; run whatever you touched locally before pushing (`poetry run pytest
tests`, say). A pull request to `main` runs the slow set as well (`poetry run
pytest tests -m slow` locally), since it is the last check before a release.
To run CI on a branch before opening a pull request, start the workflow by
hand (`gh workflow run ci.yml --ref <branch>`, or "Run workflow" on the Actions
tab), which also runs both sets.

The checks a pull request to `main` must pass are named in the "checks"
ruleset on `main` (Settings, Rules), which no one can bypass: the lint, `Test`
and `Slow tests` on each platform, and the newest-dependencies test. A check's
name is its job's `name:`. Renaming a job, or adding or removing a platform,
needs the same change to the ruleset, or every pull request waits for a check
that never reports.

CI tests the locked environment. A second workflow, `newest.yml`, runs the
fast suite on Linux with every dependency raised to the newest version the
pins in `pyproject.toml` admit. It runs on the same pull requests and pushes,
and weekly, so that an upstream release that breaks the package shows there
before a fresh `pip install pygeoinf` meets it. When it fails and CI passes,
the cause is upstream: fix or pin, then relock.

The same hooks run in CI (the `Lint (pre-commit)` job reads the very same
`.pre-commit-config.yaml`), so anything that passes locally passes there. To
check the whole repository by hand rather than waiting for a commit:

```bash
poetry run pre-commit run --all-files
```

### Notebooks

The tutorials are the scripts under `tutorials/`; the notebooks under
`tutorials/notebooks/` are generated from them by
`tutorials/make_notebooks.py` and are never edited by hand. After editing a
tutorial, regenerate:

```bash
poetry run python tutorials/make_notebooks.py
```

The test suite checks that the notebooks are current. They are committed as
source, never as a record of a particular run: `nbstripout` removes cell
outputs and execution counts, so that merely opening a notebook does not
dirty the working tree, and committing outputs would add megabytes of
base64 images and make every diff unreadable.

### Ruff versions

`ruff` appears twice: as a dev dependency in `pyproject.toml` and as the `rev`
of the `ruff-pre-commit` hook. The two must be bumped together. If they drift
apart, the hook and `poetry run ruff` disagree about formatting and reformat
the same files back and forth between commits.

## Release Process

A release is the pull request that brings `develop` into `main`, with the new
version number in it, followed by a GitHub release. The commit CI passes is
the commit that is published.

### 1. Set the version in the pull request

On `develop`, before opening the pull request to `main` (or as a last commit
on it), set the new version in `pyproject.toml`:

```toml
[project]
name = "pygeoinf"
version = "X.Y.Z"
```

A patch release (`Z`) fixes or adjusts without adding to the public
interface; a minor release (`Y`) adds to it. Work that is not yet settled
stays out of the top-level namespace and does not by itself call for a minor
release. A pull request to `main` that is not a release, a fix to the README
say, leaves the version alone.

### 2. Let the checks pass, and merge

The pull request runs the whole of CI: the lint, the fast suite and the slow
set on Linux, Windows and macOS, and the newest-dependencies workflow. When
they all pass, merge it into `main` as a merge commit.

### 3. Publish the release on GitHub

Merging does not publish the package. Publishing a GitHub release does, through
`publish.yml`, which builds the package and uploads it to PyPI:

```bash
gh release create vX.Y.Z --target main --title vX.Y.Z --generate-notes
```

or, on GitHub, "Releases", then "Draft a new release": create the tag
`vX.Y.Z` on `main`, title it `vX.Y.Z`, write the notes (the changes, the
additions and the fixes), and publish. The tag must match the version in
`pyproject.toml`: `publish.yml` checks this before it builds anything, and a
mismatch stops the release with nothing uploaded.

### 4. Bring `develop` up to `main`

The merge commit is on `main` alone. The "checks" ruleset requires a pull
request's branch to be up to date with `main`, so fast-forward `develop` to
it before the next commit there:

```bash
git checkout develop
git fetch origin
git merge --ff-only origin/main
git push
```

### The whole release with `gh`

The steps above as commands, from a clean `develop` (with `gh auth login`
done once):

```bash
# 1. Set the version and push it
poetry version X.Y.Z                 # or edit pyproject.toml
git commit -am "Release X.Y.Z"
git push

# 2. Open the pull request and wait for its checks
gh pr create --base main --head develop --title "Release X.Y.Z" --fill
gh pr checks <number> --watch

#    A job that fails without running ("not acquired by Runner", which
#    macOS runners do when GitHub is short of them) needs only a re-run;
#    the run's number is in the check's link
gh run rerun <run-id> --failed

#    Merge as a merge commit. The "main" ruleset asks for a code owner's
#    approval and GitHub does not let an author approve their own pull
#    request; an administrator merges past that with --admin, which the
#    "checks" ruleset does not allow past a failing check
gh pr merge <number> --merge --admin

# 3. Publish, and watch the upload
gh release create vX.Y.Z --target main --title vX.Y.Z --generate-notes
gh run list --workflow publish.yml --limit 1
gh run watch <run-id>
poetry run python -m pip index versions pygeoinf   # PyPI's page can lag

# 4. Bring develop up to main
git checkout develop && git fetch origin
git merge --ff-only origin/main && git push
```
