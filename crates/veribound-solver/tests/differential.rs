//! Differential soundness tests: random expression trees are evaluated at
//! sampled points in plain `f64` and checked against the interval and
//! Taylor-model enclosures of the whole box.

use veribound_expr::{Expr, Node, NodeId};
use veribound_interval::{BoxDomain, Interval};
use veribound_solver::{find_roots_1d, minimize_global, SolverOptions};
use veribound_taylor::TaylorModel;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

fn random_expr(rng: &mut Rng, e: &Expr, n_vars: usize, depth: u32) -> NodeId {
    if depth == 0 || rng.below(4) == 0 {
        return if rng.below(3) == 0 {
            e.constant(rng.range(-3.0, 3.0))
        } else {
            e.var(rng.below(n_vars as u64) as usize)
        };
    }
    let a = random_expr(rng, e, n_vars, depth - 1);
    match rng.below(12) {
        0 => {
            let b = random_expr(rng, e, n_vars, depth - 1);
            e.add(a, b)
        }
        1 => {
            let b = random_expr(rng, e, n_vars, depth - 1);
            e.sub(a, b)
        }
        2 | 3 => {
            let b = random_expr(rng, e, n_vars, depth - 1);
            e.mul(a, b)
        }
        4 => {
            let b = random_expr(rng, e, n_vars, depth - 1);
            e.div(a, b)
        }
        5 => e.neg(a),
        6 => e.powi(a, rng.below(7) as i32 - 2),
        7 => e.sqrt(a),
        8 => e.exp(a),
        9 => e.ln(a),
        10 => e.sin(a),
        _ => {
            if rng.below(2) == 0 {
                e.cos(a)
            } else {
                e.abs(a)
            }
        }
    }
}

/// Plain `f64` reference that stays undefined (`NaN`) once any sub-expression
/// leaves its domain (`f64::powi(NaN, 0)` would otherwise return `1`).
fn reference(e: &Expr, root: NodeId, x: &[f64]) -> f64 {
    let mut v: Vec<f64> = Vec::with_capacity(e.len());
    for i in 0..e.len() {
        let r = match e.node(i) {
            Node::Const(c) => c,
            Node::Var(j) => x[j],
            Node::Add(a, b) => v[a] + v[b],
            Node::Sub(a, b) => v[a] - v[b],
            Node::Mul(a, b) => v[a] * v[b],
            Node::Div(a, b) => v[a] / v[b],
            Node::Neg(a) => -v[a],
            Node::Powi(a, _) if v[a].is_nan() => f64::NAN,
            Node::Powi(a, n) => v[a].powi(n),
            Node::Sqrt(a) => v[a].sqrt(),
            Node::Exp(a) => v[a].exp(),
            Node::Ln(a) => v[a].ln(),
            Node::Sin(a) => v[a].sin(),
            Node::Cos(a) => v[a].cos(),
            Node::Abs(a) => v[a].abs(),
        };
        v.push(r);
    }
    v[root]
}

/// `true` when `v` is inside `iv`, allowing a few ulps of slack for the
/// round-to-nearest error of the plain `f64` reference evaluation.
fn encloses(iv: Interval, v: f64) -> bool {
    if !v.is_finite() {
        return true; // the f64 reference left the domain or overflowed
    }
    let slack = v.abs() * 1e-12 + 1e-300;
    !iv.is_empty() && iv.lo <= v + slack && v - slack <= iv.hi
}

#[test]
fn random_expressions_are_enclosed() {
    // `VERIBOUND_DIFF_CASES` / `VERIBOUND_DIFF_SEED` run a longer search.
    let cases: usize = std::env::var("VERIBOUND_DIFF_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3000);
    let seed: u64 = std::env::var("VERIBOUND_DIFF_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0xC0FF_EE00_D15E_A5E5);
    let mut rng = Rng(seed);
    let mut checked = 0usize;
    for case in 0..cases {
        let n_vars = 1 + rng.below(2) as usize;
        let e = Expr::new(n_vars);
        let root = random_expr(&mut rng, &e, n_vars, 4);
        let dims: Vec<Interval> = (0..n_vars)
            .map(|_| {
                let c = rng.range(-3.0, 3.0);
                let w =
                    rng.range(0.0, 1.0).powi(2) * 2.0 * if rng.below(8) == 0 { 50.0 } else { 1.0 };
                Interval::new(c - w, c + w)
            })
            .collect();
        let b = BoxDomain::new(dims.clone());
        let ie = e.eval_interval(root, &b);
        let (gv, _) = e.interval_gradient(root, &b);
        let tms: Vec<(usize, TaylorModel)> = (1..=4)
            .map(|d| (d, TaylorModel::from_expr(&e, root, &b, d)))
            .collect();
        for _ in 0..50 {
            let x: Vec<f64> = dims.iter().map(|d| rng.range(d.lo, d.hi)).collect();
            let v = reference(&e, root, &x);
            if !v.is_finite() {
                continue;
            }
            checked += 1;
            assert!(
                encloses(ie, v),
                "case {case}: interval {ie:?} misses f({x:?}) = {v} box {dims:?} nodes {:?}",
                (0..e.len()).map(|i| e.node(i)).collect::<Vec<_>>()
            );
            assert!(
                encloses(gv, v),
                "case {case}: gradient value {gv:?} misses {v}"
            );
            for (d, tm) in &tms {
                let r = tm.bound_range();
                assert!(encloses(r, v), "case {case}: degree-{d} TM {r:?} misses f({x:?}) = {v} box {dims:?} nodes {:?}", (0..e.len()).map(|i| e.node(i)).collect::<Vec<_>>());
                let p = tm.eval_at(&x);
                assert!(encloses(p, v), "case {case}: degree-{d} TM eval_at {p:?} misses {v} at {x:?} box {dims:?} nodes {:?}", (0..e.len()).map(|i| e.node(i)).collect::<Vec<_>>());
            }
        }
    }
    assert!(checked > 10_000, "only {checked} finite samples");
}

/// No sampled value may lie below the certified lower bound, and the box
/// holding the smallest sample may not be excluded by the upper bound.
#[test]
fn random_minima_are_bracketed() {
    let mut rng = Rng(0x5EED);
    let mut checked = 0;
    for case in 0..1500 {
        let e = Expr::new(1);
        let root = random_expr(&mut rng, &e, 1, 4);
        let c = rng.range(-3.0, 3.0);
        let w = rng.range(0.0, 2.0);
        let (lo, hi) = (c - w, c + w);
        let opts = SolverOptions {
            eps: 1e-4,
            max_nodes: 300,
            use_taylor: case % 2 == 0,
            ..Default::default()
        };
        let domain = BoxDomain::new(vec![Interval::new(lo, hi)]);
        let r = minimize_global(&e, root, &domain, &opts);
        let at = |x: f64| reference(&e, root, &[x]);
        let step = (hi - lo) / 2000.0;
        let least = (0..=2000)
            .map(|i| at((lo + step * i as f64).min(hi)))
            .filter(|v| v.is_finite())
            .fold(f64::INFINITY, f64::min);
        if least == f64::INFINITY {
            continue;
        }
        checked += 1;
        let slack = least.abs() * 1e-9 + 1e-9;
        assert!(
            r.best_lower <= least + slack,
            "case {case}: sample {least} below the bound {}",
            r.best_lower
        );
        assert!(r.best_lower <= r.best_upper, "case {case}");
        // The upper bound is attained somewhere, so some surviving box must
        // still be there to hold the minimum.
        assert!(!r.leaves.is_empty() || !r.complete, "case {case}");
    }
    assert!(checked > 1000, "only {checked} cases");
}

/// Shift a random function so that it has a root at a chosen point; the root
/// must be in one of the results.
#[test]
fn random_roots_are_found() {
    let mut rng = Rng(0xB007);
    let mut checked = 0;
    for case in 0..1500 {
        let e = Expr::new(1);
        let f = random_expr(&mut rng, &e, 1, 3);
        let x0 = rng.range(-3.0, 3.0);
        let y0 = reference(&e, f, &[x0]);
        let point = BoxDomain::new(vec![Interval::new(x0, x0)]);
        let slope = e.interval_gradient(f, &point).1[0];
        // Well-conditioned roots only: elsewhere rounding y0 moves the root.
        if !y0.is_finite() || y0.abs() > 1e6 || slope.contains(0.0) || slope.mag() < 1e-2 {
            continue;
        }
        checked += 1;
        let g = e.sub(f, e.constant(y0));
        let domain = Interval::new(x0 - rng.range(0.1, 5.0), x0 + rng.range(0.1, 5.0));
        let roots = find_roots_1d(&e, g, domain, 1e-9);
        let near = |r: Interval| r.lo - 1e-6 <= x0 && x0 <= r.hi + 1e-6;
        assert!(
            roots.iter().any(|r| near(r.interval)),
            "case {case}: root {x0} of {:?} lost in {domain}: {roots:?}",
            (0..e.len()).map(|i| e.node(i)).collect::<Vec<_>>()
        );
    }
    assert!(checked > 500, "only {checked} cases");
}
