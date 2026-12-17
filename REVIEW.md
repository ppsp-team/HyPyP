# Review instructions

These instructions are for automated code review of pull requests. The rules for working in this repository are in AGENTS.md, included here; a change that breaks one of them is a finding.

@AGENTS.md

## What Important means here

HyPyP computes values that end up in scientific publications, so the most serious defect is a computed value that changes without anyone noticing. Reserve Important for findings of that kind and for anything that weakens the safety net or the security of the repository:

- A change that can alter a numerical result (a formula, a default parameter, a normalisation, a sign convention, an averaging order, a dtype, the handling of NaN, zero or constant inputs) without an independent reference test that would have failed before the change. A test that compares one HyPyP backend with another, or that checks only a shape, is not a reference test.
- A backend (numpy, numba, torch, Metal, CUDA) whose result can differ from the numpy backend on an input where the others agree, including edge cases.
- A function that modifies the arrays or MNE objects its caller passed in, when its docstring does not say so.
- A test that cannot fail: a tolerance wider than the effect it is meant to detect, an assertion on a value the test computed itself, or a test that is skipped on every machine the CI runs.
- In workflows: a secret exposed to code from a pull request, use of `pull_request_target` or `workflow_run` with a checkout of the pull request, an expression pasted into a `run:` script, an action not pinned to a commit SHA, or a permission wider than the job needs.
- Recordings of real participants added to the repository.

Logic errors, crashes on documented inputs, and wrong docstrings about array shapes or units are Important as well. Style, naming and refactoring suggestions are Nit at most.

## Always check

- The pull request description states whether it changes any numerical result, and the diff agrees with it.
- A new or changed code path of an accelerated backend is exercised by a test that runs on a CI machine where that backend is available; say which job that is, or that there is none.
- A tolerance on a single-precision backend is justified by a measured error, not chosen to make the test pass.
- A change to the workflows keeps the guard that fails a job when an expected backend is skipped.

## Do not report

- Formatting and lint issues: ruff runs in the CI.
- The content of `uv.lock` and of `docs/requirements.txt`, which are generated.
- Outputs stored in notebooks.

## Form of the findings

Cite the file and line for every claim about behaviour. For a claim about a numerical result, give the input on which the result is wrong. Report at most five Nits per review.
