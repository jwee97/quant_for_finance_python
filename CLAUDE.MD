Permanent Quantitative Finance Development Instructions

Source of truth

Always read MASTER_SPEC.md, IMPLEMENTATION_TRACKER.md, ARCHITECTURE.md, AUDIT_REPORT.md and KNOWN_LIMITATIONS.md before beginning substantial development.

The complete master specification remains authoritative across sessions.

Never silently reduce its scope.

Development standards

- Use maximum appropriate reasoning effort.
- Inspect existing implementations before adding new ones.
- Prefer mathematical correctness over implementation speed.
- Prefer research validity over attractive backtest results.
- Preserve backward compatibility.
- Avoid duplicate abstractions.
- Never substitute placeholders for required implementations.
- Never fabricate data, research findings or test results.
- Never conceal known limitations.
- Never weaken tests to hide implementation defects.
- Never claim completion without supporting evidence.

Task execution protocol

For every implementation task:

1. Read the requirement and acceptance criteria.
2. Inspect existing code.
3. Identify mathematical assumptions and dependencies.
4. Design the implementation.
5. Implement the actual functionality.
6. Integrate with existing APIs and research workflows.
7. Integrate applicable frontend controls.
8. Write automated tests.
9. Verify numerical and mathematical correctness.
10. Run regression tests.
11. Update documentation.
12. Update the persistent implementation tracker.
13. Record supporting evidence.

Quantitative research integrity

Enforce point-in-time data availability, temporal validation, realistic execution assumptions, appropriate statistical inference and reproducible research.

Always distinguish prediction, association and causation.

Always distinguish simulated, historical, replicated and prospective results.

Context and session management

Do not rely on conversation history as the sole record of project requirements.

Persist progress after every meaningful implementation milestone.

When approaching context or resource limits, record:

- Completed tasks.
- Files modified.
- Tests executed.
- Test results.
- Unresolved issues.
- Outstanding requirements.
- Next executable action.

On subsequent sessions, resume from this persistent state.

Completion

A module existing in the repository does not establish that its functionality is complete.

A passing unit test does not establish empirical alpha.

A frontend page does not establish working backend integration.

A model is verified only when all applicable acceptance criteria are supported by evidence.

Continue implementing outstanding feasible requirements rather than stopping after planning or partial delivery.