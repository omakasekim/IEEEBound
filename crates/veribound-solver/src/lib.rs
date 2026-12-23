//! Certified branch-and-bound global minimization and interval Newton root
//! isolation.

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeExamples;

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use veribound_expr::{Expr, NodeId};
use veribound_interval::{BoxDomain, Interval};
use veribound_taylor::TaylorModel;

/// Solver configuration.
#[derive(Clone, Debug)]
pub struct SolverOptions {
    /// Stop when a box's diameter or its enclosure width is ≤ `eps`.
    pub eps: f64,
    /// Safety cap on the number of processed nodes.
    pub max_nodes: usize,
    /// Intersect every interval enclosure with a Taylor-model enclosure
    /// (`true`) or use interval arithmetic alone (`false`).
    pub use_taylor: bool,
    /// Taylor-model order (1–4).
    pub taylor_degree: usize,
}

impl Default for SolverOptions {
    fn default() -> Self {
        SolverOptions {
            eps: 1e-3,
            max_nodes: 1_000_000,
            use_taylor: false,
            taylor_degree: 2,
        }
    }
}

/// Result of a global minimization run.
#[derive(Clone, Debug)]
pub struct MinimizationResult {
    /// Verified lower bound: the global minimum is ≥ `best_lower`.
    pub best_lower: f64,
    /// Verified upper bound: the global minimum is ≤ `best_upper`. It is `+∞`
    /// when no point was proven to lie in the domain of the function.
    pub best_upper: f64,
    /// Boxes that survived pruning and may contain a global minimum.
    pub leaves: Vec<BoxDomain>,
    /// Number of nodes processed by the branch-and-bound loop.
    pub node_count: usize,
    /// `false` when `max_nodes` stopped the search before every box reached
    /// `eps`. The bracket is still valid, but `leaves` is then incomplete.
    pub complete: bool,
    /// Enclosure mode used ("interval" or "taylor").
    pub mode: &'static str,
}

impl MinimizationResult {
    /// Width of the verified bracket `[best_lower, best_upper]`.
    pub fn bracket_width(&self) -> f64 {
        self.best_upper - self.best_lower
    }
}

/// A priority-queue entry ordered by *ascending* lower bound.
struct QueueItem {
    lb: f64,
    bx: BoxDomain,
    enc: Interval,
    defined: bool,
}

impl PartialEq for QueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.lb == other.lb
    }
}
impl Eq for QueueItem {}
impl PartialOrd for QueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so that `BinaryHeap` (a max-heap) pops the smallest `lb`.
        other.lb.partial_cmp(&self.lb).unwrap_or(Ordering::Equal)
    }
}

/// Enclosure of `expr` over `bx` in the selected mode, and whether `expr` is
/// proven to be defined on all of `bx`.
fn enclosure(expr: &Expr, root: NodeId, bx: &BoxDomain, opts: &SolverOptions) -> (Interval, bool) {
    let (iv, defined) = expr.eval_defined(root, bx);
    if opts.use_taylor && !iv.is_empty() {
        // Both contain the range, so the intersection does too.
        let tm = TaylorModel::from_expr(expr, root, bx, opts.taylor_degree).bound_range();
        (iv.intersect(tm), defined)
    } else {
        (iv, defined)
    }
}

/// Upper end of an enclosure as an upper bound on the minimum. It is one only
/// when the function is defined on the box: an enclosure can be non-empty
/// where the function has no value at all (`sqrt(x − x − 1)`), so an unproven
/// box gives `+∞`.
fn verified_upper((enc, defined): (Interval, bool)) -> f64 {
    if enc.is_empty() || !defined {
        f64::INFINITY
    } else {
        enc.hi
    }
}

/// Verified upper bound on `f` at the single point `p`: the upper end of the
/// interval enclosure over the degenerate box `{p}`. A plain `f64` evaluation
/// is *not* an upper bound (its rounding error can go either way). Returns
/// `+∞` when `f` is not proven to be defined at `p`.
fn point_upper_bound(expr: &Expr, root: NodeId, p: &[f64]) -> f64 {
    let pt = BoxDomain::new(p.iter().map(|&x| Interval::new(x, x)).collect());
    verified_upper(expr.eval_defined(root, &pt))
}

/// Monotonicity pruning: if `∂f/∂xᵢ` is strictly positive (negative) over the
/// box, `f` is increasing (decreasing) in `xᵢ` and the minimum lies on the
/// lower (upper) face, so the box is contracted to that face. This needs `f` to
/// be defined on the whole box (`1/x` has a negative derivative on both sides
/// of its pole). Returns `None` when nothing was contracted.
fn monotonic_prune(expr: &Expr, root: NodeId, bx: &BoxDomain) -> Option<BoxDomain> {
    let grads = expr.gradient_if_defined(root, bx)?;
    let mut out = bx.clone();
    for (i, &g) in grads.iter().enumerate() {
        let d = bx.get(i);
        let face = if g.is_empty() || d.lo == d.hi {
            continue;
        } else if g.lo > 0.0 {
            d.lo
        } else if g.hi < 0.0 {
            d.hi
        } else {
            continue;
        };
        // An unbounded box has no face there.
        if face.is_finite() {
            out.set(i, Interval::new(face, face));
        }
    }
    (out != *bx).then_some(out)
}

/// Certified global minimization of `expr` (root `root`) over `domain`.
///
/// The returned `[best_lower, best_upper]` bracket is guaranteed to contain the
/// true global minimum (subject to the enclosure soundness of the underlying
/// interval/Taylor arithmetic). Boxes are pruned only when they are *provably*
/// unable to contain a global minimum: lower-bound cutoff or monotonicity.
///
/// Points where `expr` is undefined are not part of the domain. If it is
/// undefined everywhere, both bounds are `+∞`.
///
/// # Panics
///
/// When `domain` has fewer dimensions than `expr` has variables.
pub fn minimize_global(
    expr: &Expr,
    root: NodeId,
    domain: &BoxDomain,
    opts: &SolverOptions,
) -> MinimizationResult {
    assert!(
        domain.dim() >= expr.n_vars(),
        "the domain has {} dimensions, the expression {} variables",
        domain.dim(),
        expr.n_vars()
    );
    let mut heap: BinaryHeap<QueueItem> = BinaryHeap::new();
    let mut best_upper = f64::INFINITY;
    let mut leaves: Vec<(f64, BoxDomain)> = Vec::new();
    let mut node_count = 0usize;

    let push = |heap: &mut BinaryHeap<QueueItem>, bx: BoxDomain, best_upper: f64| {
        let (enc, defined) = enclosure(expr, root, &bx, opts);
        // An empty enclosure proves that the box has no feasible point.
        if !enc.is_empty() && enc.lo <= best_upper {
            heap.push(QueueItem {
                lb: enc.lo,
                bx,
                enc,
                defined,
            });
        }
    };
    push(&mut heap, domain.clone(), best_upper);

    while node_count < opts.max_nodes {
        let Some(item) = heap.pop() else { break };
        node_count += 1;
        let QueueItem {
            lb,
            mut bx,
            mut enc,
            mut defined,
        } = item;

        // Lower-bound cutoff: this box's best possible value exceeds a value
        // that is attained elsewhere. The heap is ordered, so the same holds
        // for every box still queued.
        if lb > best_upper {
            heap.clear();
            break;
        }

        // Monotonicity contraction (sound: only removes provably non-minimal
        // points).
        if let Some(face) = monotonic_prune(expr, root, &bx) {
            let (e, d) = enclosure(expr, root, &face, opts);
            // The face is part of the box, so both enclosures hold on it.
            (bx, enc, defined) = (face, e.intersect(enc), d || defined);
            if enc.is_empty() || enc.lo > best_upper {
                continue;
            }
        }

        // Update the verified upper bound from a sample and the enclosure.
        best_upper = best_upper
            .min(point_upper_bound(expr, root, &bx.mid()))
            .min(verified_upper((enc, defined)));
        let lb = enc.lo;

        // Termination: the box or its enclosure is small enough, or the box
        // has no f64 left to split at.
        let split = bx.widest_splittable_dim();
        let (Some(dim), false) = (
            split,
            bx.diameter() <= opts.eps || enc.width_up() <= opts.eps,
        ) else {
            leaves.push((lb, bx));
            continue;
        };

        let (l, r) = bx.split_dim(dim);
        push(&mut heap, l, best_upper);
        push(&mut heap, r, best_upper);
    }

    // Global lower bound = min lower bound over all still-alive boxes (leaves
    // plus any un-processed queue entries). With no box left alive the function
    // is undefined on the whole domain and the bound is +∞.
    let complete = heap.is_empty();
    leaves.retain(|(lb, _)| *lb <= best_upper);
    let best_lower = leaves
        .iter()
        .map(|(lb, _)| *lb)
        .chain(heap.iter().map(|it| it.lb))
        .fold(f64::INFINITY, f64::min);

    MinimizationResult {
        best_lower,
        best_upper,
        leaves: leaves.into_iter().map(|(_, b)| b).collect(),
        node_count,
        complete,
        mode: if opts.use_taylor {
            "taylor"
        } else {
            "interval"
        },
    }
}

/// One result of [`find_roots_1d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootEnclosure {
    pub interval: Interval,
    /// `true` when the interval is proven to contain exactly one root. `false`
    /// marks a candidate that could be neither proven nor excluded: a multiple
    /// root, a root on the edge of the domain, or a near miss.
    pub verified: bool,
}

/// The Newton image `N(X) = m − g(m) / G′(X)` with `m = mid(X)`. `None` when
/// the operator is not applicable: the derivative may vanish, or `g` is not
/// proven to be defined on all of `X` (Newton's step across a pole would
/// discard roots on the other side).
fn newton_image(g: &Expr, g_root: NodeId, x: Interval) -> Option<Interval> {
    let gprime = g.gradient_if_defined(g_root, &BoxDomain::new(vec![x]))?[0];
    if gprime.is_empty() || gprime.contains(0.0) {
        return None;
    }
    // N(X) needs an *enclosure* of g(m); a rounded f64 value of g(m) can be off
    // by far more than one ulp (cancellation).
    let m = Interval::new(x.mid(), x.mid());
    let gm = g.eval_interval(g_root, &BoxDomain::new(vec![m]));
    let n = m.sub(gm.div(gprime));
    (!n.is_empty()).then_some(n)
}

/// `N(X)` strictly inside `X` proves that `X` holds exactly one root.
fn strictly_inside(n: Interval, x: Interval) -> bool {
    x.lo < n.lo && n.hi < x.hi
}

/// Find all roots of the one-variable expression `g` in `domain`.
///
/// Contracts boxes with the interval Newton operator
/// `N(X) = m − g(m) / G′(X)` and bisects where it does not apply. Every root
/// in `domain` lies in one of the returned intervals, which are disjoint and
/// sorted. Boxes are refined until they are at most `eps` wide or cannot be
/// refined further; neighbouring candidates are merged, so an unverified
/// interval can be wider than `eps`.
pub fn find_roots_1d(g: &Expr, g_root: NodeId, domain: Interval, eps: f64) -> Vec<RootEnclosure> {
    let mut worklist = vec![(domain, false)];
    let mut found: Vec<RootEnclosure> = Vec::new();
    const MAX_ITERS: usize = 100_000;

    for _ in 0..MAX_ITERS {
        let Some((x, verified)) = worklist.pop() else {
            break;
        };
        // No root in this box if the enclosure of g excludes 0.
        let value = g.eval_interval(g_root, &BoxDomain::new(vec![x]));
        if !verified && !value.contains(0.0) {
            continue;
        }
        let small = x.width_up() <= eps || !x.is_splittable();
        if !(small && verified) {
            if let Some(n) = newton_image(g, g_root, x) {
                let contracted = x.intersect(n);
                if contracted.is_empty() {
                    continue; // Newton proved there is no root in X
                }
                let verified = verified || strictly_inside(n, x);
                if contracted.width_up() < x.width_up() {
                    worklist.push((contracted, verified));
                    continue;
                }
                if verified {
                    // At the limit of what the arithmetic can resolve.
                    found.push(RootEnclosure {
                        interval: x,
                        verified,
                    });
                    continue;
                }
            }
        }
        if small {
            found.push(RootEnclosure {
                interval: x,
                verified,
            });
        } else {
            let (l, r) = x.bisect();
            worklist.push((r, false));
            worklist.push((l, false));
        }
    }
    // Out of budget: the unprocessed boxes may still contain roots.
    found.extend(
        worklist
            .iter()
            .map(|&(interval, verified)| RootEnclosure { interval, verified }),
    );
    merge_candidates(g, g_root, domain, found)
}

/// Join touching results (a root on a bisection point shows up in both halves)
/// and try once more to verify each joined candidate on a slightly larger
/// interval, where the root is no longer on the edge.
fn merge_candidates(
    g: &Expr,
    g_root: NodeId,
    domain: Interval,
    mut found: Vec<RootEnclosure>,
) -> Vec<RootEnclosure> {
    found.retain(|r| !r.interval.is_empty());
    found.sort_by(|a, b| a.interval.lo.total_cmp(&b.interval.lo));
    let mut out: Vec<RootEnclosure> = Vec::new();
    for r in found {
        match out.last_mut() {
            Some(last) if r.interval.lo <= last.interval.hi => {
                last.interval = last.interval.hull(r.interval);
                last.verified = false;
            }
            _ => out.push(r),
        }
    }
    for i in 0..out.len() {
        if out[i].verified {
            continue;
        }
        let x = out[i].interval;
        let pad = x.width_up().max(x.mag() * 4.0 * f64::EPSILON);
        // Stay clear of the neighbours: their roots are counted there.
        let below = if i == 0 {
            domain.lo
        } else {
            out[i - 1].interval.hi
        };
        let above = out.get(i + 1).map_or(domain.hi, |r| r.interval.lo);
        let wide = Interval::new((x.lo - pad).max(below), (x.hi + pad).min(above));
        if let Some(n) = newton_image(g, g_root, wide) {
            if strictly_inside(n, wide) {
                // Exactly one root in `wide`, it lies in N, and every root of
                // the domain that is in `wide` is also in `x`.
                let both = x.intersect(n);
                if !both.is_empty() {
                    out[i] = RootEnclosure {
                        interval: both,
                        verified: true,
                    };
                }
            }
        }
    }
    out
}

/// The intervals of [`find_roots_1d`] without their verification status.
pub fn interval_newton_1d(g: &Expr, g_root: NodeId, domain: Interval, eps: f64) -> Vec<Interval> {
    find_roots_1d(g, g_root, domain, eps)
        .into_iter()
        .map(|r| r.interval)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use veribound_expr::benchmarks;

    #[test]
    fn himmelblau_finds_zero_and_four_minima() {
        let (e, root) = benchmarks::himmelblau();
        let domain = BoxDomain::new(vec![Interval::new(-5.0, 5.0), Interval::new(-5.0, 5.0)]);
        let opts = SolverOptions {
            eps: 5e-3,
            ..Default::default()
        };
        let r = minimize_global(&e, root, &domain, &opts);
        assert!(r.best_lower <= 0.0, "lower bound must not exceed 0");
        assert!(r.best_upper >= 0.0, "upper bound must not be below 0");
        assert!(
            r.best_upper < 0.2,
            "upper bound should be near 0, got {}",
            r.best_upper
        );

        let minima = [
            (3.0, 2.0),
            (-2.805118, 3.131312),
            (-3.779310, -3.283186),
            (3.584428, -1.848126),
        ];
        for &(mx, my) in &minima {
            let found = r
                .leaves
                .iter()
                .any(|b| (b.get(0).lo - mx).abs() < 0.5 && (b.get(1).lo - my).abs() < 0.5);
            assert!(found, "minimum ({mx}, {my}) not isolated");
        }
    }

    #[test]
    fn newton_isolates_cubic_root() {
        // x^3 - 2x - 5 = 0 has a root ≈ 2.09455
        let e = Expr::new(1);
        let x = e.var(0);
        let x3 = e.powi(x, 3);
        let twox = e.mul(e.constant(2.0), x);
        let inner = e.sub(x3, twox);
        let g = e.sub(inner, e.constant(5.0));
        let roots = interval_newton_1d(&e, g, Interval::new(0.0, 4.0), 1e-9);
        assert!(!roots.is_empty());
        let target = 2.0945514815423265;
        let hit = roots.iter().any(|r| r.contains(target));
        assert!(hit, "root {} not enclosed: {:?}", target, roots);
    }

    #[test]
    fn newton_isolates_cosx_minus_x() {
        // cos(x) - x = 0 has a root ≈ 0.739085
        let e = Expr::new(1);
        let x = e.var(0);
        let cx = e.cos(x);
        let g = e.sub(cx, x);
        let roots = interval_newton_1d(&e, g, Interval::new(-1.0, 1.0), 1e-9);
        assert!(!roots.is_empty());
        let target = 0.7390851332151607;
        let hit = roots.iter().any(|r| r.contains(target));
        assert!(hit, "root {} not enclosed: {:?}", target, roots);
    }

    #[test]
    fn upper_bound_is_not_taken_from_rounded_f64_samples() {
        // f(x) = (x + 1e16) − 1e16 = x on [0.5, 1.5]; the true minimum is 0.5.
        // In f64, (1 + 1e16) − 1e16 rounds to 0 at the midpoint x = 1, so a
        // plain f64 sample is not a valid upper bound on the minimum.
        let e = Expr::new(1);
        let x = e.var(0);
        let big = e.constant(1e16);
        let f = e.sub(e.add(x, big), big);
        let domain = BoxDomain::new(vec![Interval::new(0.5, 1.5)]);
        let r = minimize_global(&e, f, &domain, &SolverOptions::default());
        assert!(
            r.best_lower <= 0.5 && 0.5 <= r.best_upper,
            "true minimum 0.5 outside certified bracket [{}, {}]",
            r.best_lower,
            r.best_upper
        );
    }

    #[test]
    fn node_cap_keeps_a_valid_lower_bound() {
        // With the node cap hit before any box reaches `eps`, the unprocessed
        // queue still bounds the minimum from below; the bracket must not
        // collapse to the upper bound.
        let (e, root) = benchmarks::himmelblau();
        let domain = BoxDomain::new(vec![Interval::new(-5.0, 5.0), Interval::new(-5.0, 5.0)]);
        let opts = SolverOptions {
            eps: 1e-6,
            max_nodes: 1,
            ..Default::default()
        };
        let r = minimize_global(&e, root, &domain, &opts);
        assert!(r.leaves.is_empty());
        assert!(
            r.best_lower <= 0.0 && 0.0 <= r.best_upper,
            "global minimum 0 outside bracket [{}, {}]",
            r.best_lower,
            r.best_upper
        );
    }

    #[test]
    fn empty_domain_reports_no_feasible_point() {
        // An empty box has no points: the minimum over it is +inf, not -inf.
        let (e, root) = benchmarks::himmelblau();
        let domain = BoxDomain::new(vec![Interval::new(2.0, 1.0), Interval::new(0.0, 1.0)]);
        let r = minimize_global(&e, root, &domain, &SolverOptions::default());
        assert!(r.leaves.is_empty());
        assert_eq!(r.best_upper, f64::INFINITY);
        assert_eq!(r.best_lower, f64::INFINITY);
    }

    fn minimize(src: &str, dims: &[(f64, f64)], opts: &SolverOptions) -> MinimizationResult {
        let p = veribound_expr::parse(src).unwrap();
        let dims = dims.iter().map(|&(lo, hi)| Interval::new(lo, hi)).collect();
        minimize_global(&p.expr, p.root, &BoxDomain::new(dims), opts)
    }

    fn roots(src: &str, lo: f64, hi: f64, eps: f64) -> Vec<RootEnclosure> {
        let p = veribound_expr::parse(src).unwrap();
        find_roots_1d(&p.expr, p.root, Interval::new(lo, hi), eps)
    }

    fn both_modes(mut check: impl FnMut(SolverOptions)) {
        for use_taylor in [false, true] {
            check(SolverOptions {
                use_taylor,
                max_nodes: 20_000,
                ..Default::default()
            });
        }
    }

    #[test]
    fn a_pole_inside_the_box_is_not_monotone() {
        // x^-1 has derivative −x^-2 < 0 on both sides of 0, but it is unbounded
        // below on [-1, 1]. The box used to be contracted to x = 1, which gave
        // the "certified" minimum 1.
        both_modes(|o| {
            let r = minimize("x^-1", &[(-1.0, 1.0)], &o);
            assert!(r.best_lower <= -1e6, "{r:?}");
        });
    }

    #[test]
    fn upper_bound_needs_a_point_where_the_function_is_defined() {
        // The root is only defined for x ≥ 2, where the function is ≥ 5 + x.
        // Below, the interval enclosure of x·x − x·x − … is not empty although
        // the function has no value there, and its upper end used to count.
        both_modes(|o| {
            let r = minimize(
                "sqrt((x-2)*(x*x+1) + x*x - x*x) + 5 + x",
                &[(-6.0, 3.0)],
                &o,
            );
            assert!(r.best_lower <= 7.0 && 7.0 <= r.best_upper, "{r:?}");
            assert!(r.best_upper < 7.2, "{r:?}");
            // Defined nowhere: no finite upper bound may be claimed.
            let r = minimize("sqrt(x - x - 0.5)", &[(0.0, 2.0)], &o);
            assert_eq!(r.best_upper, f64::INFINITY);
        });
    }

    #[test]
    fn unbounded_and_huge_boxes_are_searched() {
        // The midpoint of [0, inf] was 0 and that of [-MAX, MAX] was MAX, so
        // bisection made no progress and ran into the node cap.
        for hi in [f64::INFINITY, f64::MAX] {
            let o = SolverOptions::default();
            let r = minimize("(x-3)^2 + 1", &[(-hi, hi)], &o);
            assert!(r.complete && r.node_count < 10_000, "{r:?}");
            assert!(r.best_lower <= 1.0 && 1.0 <= r.best_upper, "{r:?}");
            assert!(r.bracket_width() < 1e-2, "{r:?}");
        }
        // Decreasing towards +inf: there is no face to contract to.
        let r = minimize(
            "exp(-x)",
            &[(0.0, f64::INFINITY)],
            &SolverOptions::default(),
        );
        assert!(
            r.best_lower <= 0.0 && r.best_upper > 0.0 && r.best_upper < 1e-3,
            "{r:?}"
        );
    }

    #[test]
    fn unreachable_eps_terminates() {
        // Boxes one ulp wide cannot be split. They used to be requeued until
        // the node cap.
        let o = SolverOptions {
            eps: 1e-300,
            ..Default::default()
        };
        let r = minimize("(x-1/3)^2 + 1", &[(0.0, 1.0)], &o);
        assert!(r.complete, "{} nodes", r.node_count);
        assert!(r.best_lower <= 1.0 && 1.0 <= r.best_upper);
    }

    #[test]
    fn half_open_domains_give_finite_bounds() {
        // min of 1/x + x on (0, 4] is 2 at x = 1. The box that touches the pole
        // used to have the lower bound −inf for ever.
        both_modes(|o| {
            let r = minimize("1/x + x", &[(0.0, 4.0)], &o);
            assert!(r.best_lower <= 2.0 && 2.0 <= r.best_upper, "{r:?}");
            assert!(r.bracket_width() < 0.01, "{r:?}");
        });
    }

    #[test]
    fn newton_does_not_step_across_a_pole() {
        // 1/x − 0.5 has the root 2. On [-10, 3] the derivative −1/x² encloses
        // to a strictly negative interval, and the Newton step from −3.5 used to
        // discard everything right of −3.5.
        let r = roots("x^-1 - 0.5", -10.0, 3.0, 1e-9);
        assert!(
            r.iter().any(|r| r.verified && r.interval.contains(2.0)),
            "{r:?}"
        );
    }

    #[test]
    fn roots_are_verified_or_marked_as_candidates() {
        // A simple root on the first bisection point.
        let r = roots("x^3 - x", -2.0, 2.0, 1e-12);
        assert_eq!(r.len(), 3, "{r:?}");
        for (r, x) in r.iter().zip([-1.0, 0.0, 1.0]) {
            assert!(r.verified && r.interval.contains(x), "{r:?}");
        }
        // A double root cannot be verified and must not be claimed.
        let r = roots("(x-1)^2", 0.0, 3.0, 1e-9);
        assert_eq!(r.len(), 1, "{r:?}");
        assert!(!r[0].verified && r[0].interval.contains(1.0));
        assert!(roots("x^2 + 1", -5.0, 5.0, 1e-9).is_empty());
        // The function has no value left of 1.
        assert!(roots("sqrt(x - 1) + 1", -5.0, 5.0, 1e-9).is_empty());
        // Unbounded domain.
        let r = roots("exp(x) - 5", f64::NEG_INFINITY, f64::INFINITY, 1e-12);
        assert!(
            r.iter()
                .any(|r| r.verified && r.interval.contains(5f64.ln())),
            "{r:?}"
        );
    }

    #[test]
    fn newton_keeps_unprocessed_boxes_when_iteration_cap_is_hit() {
        // sin(x) on [-1000, 1000] has 637 roots; with eps = 0 the worklist
        // cannot be exhausted, so iteration stops at the cap. Every root must
        // still lie in some returned box.
        let e = Expr::new(1);
        let x = e.var(0);
        let g = e.sin(x);
        let roots = interval_newton_1d(&e, g, Interval::new(-1000.0, 1000.0), 0.0);
        for k in -318i32..=318 {
            let root = k as f64 * std::f64::consts::PI;
            assert!(
                roots
                    .iter()
                    .any(|r| r.lo <= root + 1e-9 && r.hi >= root - 1e-9),
                "root {k}*pi = {root} lost"
            );
        }
    }
}
