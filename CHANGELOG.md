# Changelog

## Unreleased

- CI (`.github/workflows/ci.yml`): `cargo fmt --check`, `cargo clippy
  --all-targets -D warnings`, tests in debug and release on Ubuntu and macOS,
  the differential test at its default 3000 cases in each of those four
  jobs, and `cargo audit` (0 advisories). It runs on pushes to `main`, tags
  and pull requests.
- `cargo fmt --all` applied so the format check passes (formatting only, no
  code changes).

## 0.2.0 - 2026-12-22

Soundness fixes found by a new randomized differential test. Each one could
make an enclosure miss the true value, and the branch-and-bound solver discards
a box whose enclosure is empty or too high.

- Taylor `1/x` on a negative range: the Lagrange remainder bounded
  `|f⁽ᵈ⁺¹⁾|` at `dom.lo`, the endpoint farthest from zero, so it was too small
  (degree 1 over `[-3, -2]` missed `1/x`). It is now enclosed over the whole
  range.
- Taylor unary functions (`exp`, `sin`, `cos`, `ln`, `sqrt`, `1/x`) expanded a
  model with no constant term around `0`, even outside the operand range. For
  `1/x` that gave infinite coefficients, `inf - inf = NaN` and an empty (∅)
  enclosure of a defined function. The centre is now kept inside the range, an
  unbounded operand range falls back to the interval function, and a
  non-finite coefficient widens to `(-inf, +inf)` instead of ∅.
- The Lagrange remainder `|f⁽ᵈ⁺¹⁾| / (d+1)! · |t|^(d+1)` used `f64::powi` and
  two round-to-nearest products with one ulp of widening. It is now computed
  in interval arithmetic.
- Interval overflow: a lower bound that overflowed became `+inf`, so
  `exp(710)`, `MAX + MAX` and `1e200 * 1e200` enclosed as `[+inf, +inf]`, which
  holds no real number. Overflowed lower bounds now become `f64::MAX` and
  overflowed upper bounds `-f64::MAX`.
- `sin`/`cos` of a degenerate interval with `|x| > 2.9e19` overflowed the
  critical-point index (panic in debug builds). Degenerate intervals now skip
  the critical-point search, and the index uses saturating arithmetic.
- `cargo clippy --all-targets -- -D warnings` is clean.
- Tests: 30 -> 39, including `tests/differential.rs` (3000 random expressions
  by default, configurable with `VERIBOUND_DIFF_CASES` and
  `VERIBOUND_DIFF_SEED`). The README had claimed 34.

## 0.1.0 - 2026-11-25

- Initial release: outward-rounded intervals, interval AD, Taylor models,
  branch-and-bound minimizer, interval Newton, `veribound` CLI.
