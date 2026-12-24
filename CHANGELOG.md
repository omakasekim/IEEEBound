# Changelog

## 0.3.0 - 2026-12-24

Soundness fixes. The first four gave wrong "certified" results and have
regression tests; the last two could:

- A pole inside a box counted as monotone: `1/x` written as `x^-1` on `[-1, 1]`
  got the certified minimum 1, although it is unbounded below. Monotonicity is
  now used only where the function is proven to be defined on the whole box.
- The upper end of an enclosure counted as an upper bound on the minimum even
  where the function has no value: `sqrt(x - x - 0.5)`, defined nowhere, got a
  finite minimum, and boxes holding the true minimum could be discarded.
- Interval Newton stepped across poles and lost roots: `x^-1 - 0.5` on
  `[-10, 3]` returned no root instead of 2.
- The derivative of `x^i32::MIN` overflowed: a panic in debug builds, a wrong
  exponent in release builds.
- `exp`, `ln`, `sin` and `cos` were widened by one ulp, which assumes a math
  library more accurate than Rust promises. Now 4 ulps, and the assumption is
  documented. Extrema of `sin`/`cos` are located with a proven error margin.
- The CLI rounded certified bounds to 13 digits for display, which could move
  them past the true minimum, and called unproven candidate boxes "found" roots.

Other fixes:

- Bisection made no progress on unbounded boxes, on `[-f64::MAX, f64::MAX]` and
  on boxes one ulp wide, and ran into the node limit.
- `eval_f64` followed every path through shared sub-expressions (exponential
  time), and deep expressions overflowed the stack. Both are linear scans now.
- JSON output contained `inf`, which is not JSON; infinite bounds are `null`.
- Misspelt flags were ignored and the default was used; they are errors now.
- The library example in the README did not compile; it is a test now.

Added:

- `--expr` for your own functions in `minimize` and `roots`, `--domain` for
  `roots`, `--max-nodes`, `--help` and `--version`; `veribound_expr::parse`.
- `find_roots_1d` proves that an interval holds exactly one root, or marks it as
  a candidate. Touching candidates are merged.
- `Expr::eval_defined`, `Expr::gradient_if_defined`, `Interval::recip_hull`,
  `Interval::bisect`, `MinimizationResult::complete`.
- Exact-arithmetic tests for the interval operations and randomized tests for
  the solver and the root finder.

Changed:

- Tighter enclosures: exact sums and negations are not widened, `u*u` is known to
  be a square, `1/[0, b]` keeps its finite end, and Taylor mode intersects with
  the interval enclosure. Himmelblau in Taylor mode (degree 4, eps 5e-3) takes
  135 nodes instead of 315, Rosenbrock in interval mode 127 instead of 930.

Earlier in this cycle:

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
