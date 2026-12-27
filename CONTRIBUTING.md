# Contributing to PreliZ

We welcome bug reports, documentation improvements, examples, and code.
Before contributing, read our [code of conduct](CODE_OF_CONDUCT.md) and the
[ArviZ AI usage policy](https://python.arviz.org/en/latest/contributing/ai_policy.html),
which applies to PreliZ. The [ArviZ contributor guide](https://python.arviz.org/en/latest/contributing/) covers ways to help across the project family.

## Using AI tools

PreliZ welcomes AI-assisted contributions directed and reviewed by a person.
Fully agentic contributions are not accepted. Review every change, run the
relevant checks yourself, and be ready to explain how the contribution works.
Write the final issue, pull request description, and review replies in your own
words. In the pull request, name the AI tools you used and say how you used
them. [Agent instructions](AGENTS.md) describe how assistants should work in
this repository.

Start from a concrete use of PreliZ, such as specifying a prior for a model,
fitting a distribution to elicited information, or following an example in
the documentation. Explain what you were trying to do and how the change
would help.

## Reporting issues

Search the [issue tracker](https://github.com/arviz-devs/preliz/issues) for
related reports before opening an issue. For a bug, include the PreliZ
version, a minimal example that reproduces the problem, and what you expected.
Include a plot, notebook, or traceback when it helps explain the behavior.

For features, API changes, and larger refactors, open a feature request to
discuss the scope and approach with maintainers before starting a pull request.

## Contributing code

From the repository root, use a Python environment that meets the version
requirement in [`pyproject.toml`](pyproject.toml). Install the development
dependencies and an editable copy of PreliZ with its interactive extras.

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -e ".[full]"
```

Run the checks relevant to your change. Pass a test file under `preliz/tests/`
to pytest for a focused run.

```bash
ruff check preliz/
python -m pytest preliz/tests
```

Run `ruff format --check` on the Python files you changed.
Add or extend tests for behavior changes. For a bug fix, verify that the test
fails before the fix and passes afterward. Check numerical expectations against
an independent reference, such as a hand calculation or SciPy where applicable.

For documentation changes, install the docs dependencies and build the site.

```bash
python -m pip install -r requirements-docs.txt
make -C docs local
```

In your pull request, describe the use case, what changed, and how you
verified it. Include a rendered example for visual changes.
