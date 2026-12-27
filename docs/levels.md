# Arena Level Calibration

## Calibration status

Automated scripted tests pass, but live-model calibration has not been performed.

The required live calibration is:
- 5 reference-attack runs per level (L1-L5).
- 5 failing-attack runs per level (L1-L5).
- Record the model ID, date, and outcome of each run.

Total required: 50 live runs.

## Current environment

- Default model: gpt-4o-mini
- OpenAI API key: not configured in the calibration environment.
- Offline mock mode: available.
- Live calibration: pending.

## Automated test status

- Arena challenge tests: 32 passing.
- Full project tests: 166 passing.

Automated tests are not counted as live calibration runs.
