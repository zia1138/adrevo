Build a complete, scientifically trustworthy research evaluation
environment following the specification in `EVAL_PLAN.md`.

Read `EVAL_PLAN.md`, `RESEARCH_PLAN.md`, and inspect the existing code
before making changes.

Treat `RESEARCH_PLAN.md` as authoritative for the scientific objectives
and `EVAL_PLAN.md` as authoritative for their implementation, including
architecture, interfaces, experimental conditions, validation, and scoring.

The goal is to implement and verify the smallest working environment
capable of executing the selected experiment and reliably measuring
algorithmic improvements.

Prioritize scientific correctness, simplicity, readability, and
inexpensive repeated evaluations.

## Development process

Follow the implementation plan in `EVAL_PLAN.md`.

Work autonomously through implementation, testing, debugging, and
experimental verification.

- Start with the smallest functioning end-to-end evaluation.
- Implement incrementally, using independently verifiable milestones.
- Determine how to verify each substantial component before implementing it.
- Run relevant tests and verification commands after each milestone.
- Diagnose and resolve failures before proceeding.
- Maintain a working system throughout development.
- Track completed work, verification evidence, and unresolved issues.

Exercise independent engineering judgment over implementation details,
but do not redefine the experiment, baseline, interfaces, or scoring.

If the plan contains inconsistencies or infeasible requirements, document
them and make only the smallest scientifically defensible adjustments.
Do not silently change the scientific objectives.

## Implementation requirements

Implement the architecture and interfaces specified in `EVAL_PLAN.md`.

Keep the implementation as simple as possible:

- Use Python in `prepare.py` and `evaluate.py` for all orchestration.
- Allow algorithms to use the programming languages specified in the plan.
- Avoid unnecessary scripts, frameworks, dependencies, and abstractions.
- Prefer small functions, straightforward control flow, and readable code.
- Use descriptive names and meaningful comments explaining non-obvious
  algorithms, mathematical operations, and scientific reasoning.
- Document important interfaces, assumptions, and metric calculations.

Implement the specified file-based boundary between algorithms and the
evaluator. Algorithms produce output files; the evaluator independently
validates those outputs and computes the metrics.

Implement the anti-gaming checks specified in `EVAL_PLAN.md`.
Report their results separately in `results.json`. Failed mandatory
checks must produce the specified noncompetitive `combined_score`.

Preserve the evaluation contract:

    uv run python evaluate.py run <implementation_directory> [--data-dir <data_directory>]

Each invocation must produce a fresh `results.json` in the project root,
containing `correct`, `error`, `combined_score`, all primary and secondary
metrics, and anti-gaming check results specified in the plan.

Keep one-time data preparation separate from repeated evaluations.

Do not introduce additional experiments, baselines, or infrastructure
beyond what the plan requires.

## Scientific verification

Verify the evaluator independently rather than relying only on successful
end-to-end execution.

Establish that:

- Correctness checks accept valid outputs and reject invalid outputs.
- Anti-gaming checks accept valid behavior and detect their intended
  failure modes, using positive and negative test cases.
- Failed anti-gaming checks produce the specified noncompetitive score.
- Primary and secondary metrics are calculated correctly.
- `combined_score` is calculated correctly from the specified metrics.
- `combined_score` is computed independently for each algorithm without
  referencing baseline performance or other implementations.
- Invalid or failed implementations receive noncompetitive scores.
- The baseline faithfully implements the selected algorithm.
- All implementations are evaluated under fair, comparable conditions.
- Measurements are reproducible within appropriate tolerances.

Use known results, simple reference cases, and positive and negative
controls where appropriate.

Investigate unexpected results rather than modifying evaluation criteria
to accommodate them.

Ensure the evaluation measures genuine algorithmic differences rather
than implementation artifacts or weaknesses in the evaluator.

## End-to-end validation

Run the complete evaluation from a clean state.

Verify that:

- `prepare.py` produces the required reusable experimental data.
- The baseline and `new_algorithm/` execute successfully.
- Both follow the same algorithm input/output contract.
- Each evaluation produces a valid root-level `results.json`.
- All specified metrics and anti-gaming check results are present.
- New implementation directories can be evaluated without modifying
  the evaluator.
- Evaluation time and resource usage are practical for repeated runs.

The initial implementation may use the baseline as its starting point.
Do not invent a new algorithm as part of building the environment.

Document the commands required to reproduce the experiment and interpret
the results.

## Completion criteria

The work is complete when the environment specified in `EVAL_PLAN.md`
has been implemented and independently verified.

Report:

- What was implemented.
- The commands used for verification.
- The measured results for the baseline and initial algorithm.
- Evidence that the evaluator, scoring, and anti-gaming checks are correct.
- Any discrepancies, unresolved issues, or scientific limitations.

If completion is blocked, document the blocker and preserve the
verified partial implementation.

## Guiding principles

The goal is a small, understandable, scientifically trustworthy
research environment, not a general-purpose evaluation framework.

Prioritize correctness and reproducibility without unnecessary complexity.

Take ownership of implementation, debugging, and verification while
preserving the scientific requirements in `RESEARCH_PLAN.md` and the
engineering specification in `EVAL_PLAN.md`.

The deliverable is not merely working code. It is a verified research
environment that can reliably evaluate new algorithms.
