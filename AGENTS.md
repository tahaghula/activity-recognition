# Working on this project

[docs/how-it-was-measured.md](docs/how-it-was-measured.md) explains the method.

## Code Review Rules

### New people stay new

- Treat it as P1 when readings from one person can be on both sides of a split, or when scaling, feature choice or tuning sees
  the readings it is scored on. Only the comparison that shows the trap may mix people. Safe path: split by person first, and
  fit everything inside the fold.
- The nine people held back are scored once, after the choice. Treat it as P1 when they influence a choice.

### What the page says

- Every figure comes from `results/results.json`. Nine people are few: a small difference between models is not a finding.
