# Agent instructions for PreliZ

Read the [ArviZ AI usage policy](https://python.arviz.org/en/latest/contributing/ai_policy.html) and the [PreliZ contributor guide](CONTRIBUTING.md) before proposing changes. Do
not open issues or pull requests, post comments or mention maintainers on your
own. Report what you find to the person you are working with, who decides what
to submit and writes it up.

Prioritize problems that users see when exploring distributions, eliciting
priors, or checking a model's prior predictions. Correctness, simplicity,
compatibility and reviewer time all count.

## Is this a bug?

- State what the distribution, elicitation method or plot is documented to
  do and who is affected. Check whether the input is supported and whether the
  behavior follows from the documented parameterization or defaults.
- Reproduce it on current `main` through the public PreliZ API. Use a
  distribution with realistic parameters, an elicitation task with plausible
  constraints, or a prior predictive check on a representative model. The
  [gallery examples](docs/examples/gallery/) are a good start.
- Check whether behavior reported against a release still occurs on `main`.
  For a PyMC or Bambi integration, use a small model with the relevant library
  and record its version.
- Look at the figure. Render the affected Matplotlib plot before and after the
  change and describe what you saw. If the problem involves a widget, exercise
  the affected controls in a notebook.
- A failure on inputs built for the purpose needs evidence of user impact.
  Check whether documented calls or typical workflows reach the failing
  case. Small numerical differences matter when they affect the result a user
  relies on, such as a fitted prior or an interval.
- Rank findings by what a user sees. A silently wrong distribution, a fitted
  prior that misses its stated constraints, or a misleading plot matters most.
  A documented call that fails on valid input comes next.
- Search open and closed issues and pull requests first. The problem may already
  be fixed, in progress or declined by a maintainer.
- For numerical discrepancies, compare with a hand calculation or a reference
  such as SciPy. Match parameterization and support first. If the result comes
  from PyTensor Distributions or ArviZ-stats, call that dependency on the same
  inputs to see where the discrepancy starts.
- Respect the layers. Distribution methods live in `preliz/distributions/`,
  elicitation methods in `preliz/unidimensional/` and
  `preliz/multidimensional/`, prior predictive tools in `preliz/predictive/`,
  and model integrations in `preliz/ppls/`. Check how the public caller uses
  a private helper before treating its behavior as a bug.

## Is the fix worth its cost?

- Weigh the benefit to users against the added code, tests and maintenance.
- Fix the cause in the layer where it lives. If a distribution evaluates its
  CDF incorrectly, fix that calculation where it is implemented so fitting
  routines and plots that use it benefit too.
- Changes to a default, to a signature or to the meaning of a distribution
  parameter are design decisions even when the diff is small. Check the
  affected callers and examples, and propose the change in an issue first.
  The same applies to new features and larger refactors.
- Reuse existing distribution methods and shared numerical or plotting helpers
  where they already provide the behavior you need.
- Group related findings into one report. A separate issue or pull request for
  each speculative failure costs more review time than it is worth.

Test a fix with one focused test of the failing call. It should fail without
the fix and sit next to the existing tests for that behavior. For numerical
tests, use an independent expected value. For plotting changes, test the
relevant output and inspect the rendered figure. A rename or a docstring fix
needs no new test. When you report, briefly describe the user impact, the
evidence and the trade-offs.

## Checks

- `ruff check preliz/` runs the style checks. Run `ruff format --check` on
  changed Python files.
- `python -m pytest preliz/tests` runs the test suite. For a focused run, pass
  a test path such as `python -m pytest preliz/tests/test_plots.py`.
- `make -C docs local` builds the documentation. See the
  [PreliZ contributor guide](CONTRIBUTING.md#contributing-code) for setup.
  Check affected API documentation and gallery examples.
