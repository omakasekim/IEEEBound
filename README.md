# IEEEBound — Certified Interval-Arithmetic & Taylor-Model Global Optimizer

A self-contained, dependency-free Rust workspace for **certified global
optimization, root-finding, and range enclosure** using **interval arithmetic**
and **Taylor models**. Results are intervals that contain the exact answer:
bounds are rounded outward, and points where an expression has no value
(`sqrt(-1)`, `1/0`) are tracked instead of leaking `NaN`. The one assumption is
stated under [Soundness](#soundness).

## Workspace layout

| Crate | Purpose |
|-------|---------|
| `veribound-interval` | Outward-rounded `Interval` (`[lo, hi]`, `∅`, `(−∞,+∞)`), set ops, elementary functions, `extended_div` (0/1/2 pieces), integer powers, `BoxDomain`. |
| `veribound-expr`     | `RefCell`-arena `Expr` AST, `f64`/interval evaluation, reverse-mode **interval AD** `(value, gradient)`, a check that the expression is defined on the whole box, a text parser, benchmark builders. |
| `veribound-taylor`   | Multivariate `TaylorModel` (interval coefficients), polynomial add/mul/truncation, Taylor series for `exp/sin/cos/ln/sqrt/recip`, `eval_at` and `bound_range`. |
| `veribound-solver`   | Priority-queue branch-and-bound `minimize_global` (lower-bound cutoff + monotonicity pruning), 1-D interval Newton `find_roots_1d`. |
| `veribound-cli`      | `veribound minimize` / `veribound roots` for your own expressions, with JSON or human output. |

## Build & test

```sh
cargo build --release   # build everything
cargo test              # unit, exact-arithmetic and randomized tests
# longer randomized soundness search (default: 3000 random expressions)
VERIBOUND_DIFF_CASES=60000 VERIBOUND_DIFF_SEED=7 cargo test --release --test differential
```

CI runs fmt, clippy (`-D warnings`), the tests in debug and release on Ubuntu
and macOS (including the 3000-case differential test) and `cargo audit` on
every push and pull request.

- `crates/veribound-interval/tests/exact.rs` checks `+ - * /`, `sqrt` and powers
  against exact big-integer arithmetic, on subnormals, `f64::MAX`, signed zeros
  and random bit patterns.
- `crates/veribound-solver/tests/differential.rs` builds random expression trees
  over random boxes and checks that the interval, interval-AD and degree 1-4
  Taylor-model enclosures contain sampled `f64` values, that certified lower
  bounds are never above a sample, and that known roots are found.

## CLI usage (`veribound`)

```sh
# Your own function; --domain gives lo,hi per variable in alphabetical order
veribound minimize --expr 'exp(x) - x + sin(x*y) - y*cos(x)' --domain -1,1,-1,1 --mode taylor
veribound roots --expr 'x^3 - x' --domain -2,2 --eps 1e-12

# Built-in problems
veribound minimize --bench himmelblau --mode taylor --degree 4 --eps 5e-3
veribound minimize --bench rosenbrock --domain -2,2,-2,2 --json
veribound roots --eq cosx --eps 1e-12
```

(From a checkout: `cargo run --release -p veribound-cli -- minimize ...`.)

```text
$ veribound roots --expr 'x^3 - x' --domain -2,2 --eps 1e-12
...
roots      = 3 verified, 0 unverified candidates
```

- Expressions: `+ - * /`, `^` with an integer exponent, `sqrt exp ln sin cos
  abs`, the constants `pi` and `e`; every other name is a variable. `0.1` means
  one tenth, not the nearest `f64`.
- `minimize`: `--bench <himmelblau|rosenbrock|rastrigin|ackley>` or `--expr`,
  `--mode <interval|taylor>`, `--degree <1..=4>`, `--eps`, `--domain`,
  `--max-nodes` (default 1000000), `--json`. Bounds may be `inf`.
- `roots`: `--eq <cubic|cosx|sqrt2>` or `--expr`, `--eps`, `--domain`, `--json`.
  A *verified* interval contains exactly one root. A *candidate* could be
  neither proven nor excluded: a double root, a root on the edge of the domain,
  or a near miss.
- In JSON an infinite bound is `null`, and `"complete":false` says that the node
  limit stopped the search (the bracket is still valid). Unknown flags are
  errors; every error exits with status 1.

## Library usage

```rust
use veribound_expr::parse;
use veribound_interval::{BoxDomain, Interval};
use veribound_solver::{minimize_global, SolverOptions};

let p = parse("(x^2 + y - 11)^2 + (x + y^2 - 7)^2").unwrap();
let domain = BoxDomain::new(vec![Interval::new(-5.0, 5.0), Interval::new(-5.0, 5.0)]);
let res = minimize_global(&p.expr, p.root, &domain, &SolverOptions::default());
assert!(res.best_lower <= 0.0 && 0.0 <= res.best_upper);
assert!(res.bracket_width() < 1e-4);
```

## Soundness

* **Outward rounding** — inexact lower bounds move down with `f64::next_down`,
  upper bounds up with `f64::next_up`; exact sums stay exact. A finite result
  that overflows keeps a finite bound (`exp(710)` encloses as `[f64::MAX, +∞]`,
  never `[+∞, +∞]`).
* **Assumption** — `exp`, `ln`, `sin` and `cos` come from the platform's math
  library, whose accuracy neither IEEE-754 nor Rust specifies. Their bounds are
  widened by 4 ulps (16 machine epsilons for Taylor coefficients) and hold as
  long as the library is at least that accurate.
* **Domain discipline** — `sqrt(x<0) → ∅`, `ln(x≤0) → ∅` (or a `−∞` lower bound
  when the domain is `(0, hi]`), `extended_div` never panics on `0 ∈ divisor`.
  An upper bound, a monotonicity argument or a Newton step is used only on a box
  where the expression is *proven to be defined everywhere*.
* **Taylor models** — `T(x) = P_d(x−x₀) + I_r` with interval coefficients and a
  sound remainder bounding truncation **and** rounding. Remainders are
  `O(width^{d+1})` for smooth functions. The Lagrange remainder is computed in
  interval arithmetic; an operand with an unbounded range falls back to the
  interval function.
* **Branch-and-bound** — boxes are discarded only when *provably* unable to
  contain the global minimum (lower-bound cutoff, or strict-sign monotonicity
  of a partial derivative).

## Benchmarks

`minimize --bench <name>` with the default `eps` of 1e-3 and default domain. The
true minimum is 0 in every case. Counts are deterministic for a given math
library; these are from macOS on arm64.

| Function | Domain | Nodes | Bracket |
|----------|--------|------:|---------|
| Himmelblau | `[-5, 5]²` | 135 | `[0, 8.2e-6]` |
| Rosenbrock | `[-2, 2]²` | 127 | `[-4.9e-324, 2.0e-29]` |
| Rastrigin | `[-5.12, 5.12]²` | 103 | `[-1.1e-14, 1.8e-14]` |
| Ackley | `[-5, 5]²` | 111 | `[-3.2e-14, 2.2e-14]` |

Rastrigin and Ackley are easy here because the first midpoint is the minimum.

**When Taylor models help.** Taylor mode intersects both enclosures, so it never
needs more boxes than interval mode, but each box costs more. On the four
functions above it saves nothing. It pays off where terms cancel, which plain
intervals cannot see: `x^4-4*x^3+6*x^2-4*x+1` on `[0, 3]` takes 1528 nodes and
ends at a bracket 1.4e-2 wide in interval mode, 16 nodes and 1.5e-4 with
`--mode taylor --degree 4`.
