# Contributing to PARQ
We want to make contributing to this project as easy and transparent as
possible.

## Pull Requests
We actively welcome your pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes: run `python -m unittest discover tests` from
   the repository root. CI runs each `tests/test_*.py` file as its own suite
   and seeds `random` and `torch` with 0 before each one (see
   [conda-test.yml](.github/workflows/conda-test.yml)).
5. Make sure your code lints: `ruff check --fix && ruff format .`.
6. If you haven't already, complete the Contributor License Agreement ("CLA").

## Contributor License Agreement ("CLA")
In order to accept your pull request, we need you to submit a CLA. You only need
to do this once to work on any of Meta's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## Issues
We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

Meta has a [bounty program](https://bugbounty.meta.com/) for the safe
disclosure of security bugs. In those cases, please go through the process
outlined on that page and do not file a public issue.

## Coding Style
* 4 spaces for indentation rather than tabs
* 80 character line length

## License
By contributing to PARQ, you agree that your contributions will be licensed
under the LICENSE file in the root directory of this source tree.
