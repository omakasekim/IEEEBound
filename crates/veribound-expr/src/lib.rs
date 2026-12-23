//! Arena-based expression AST with interval evaluation and reverse-mode
//! interval automatic differentiation.
//!
//! Expressions are stored in a flat arena (`Vec<Node>`); every non-leaf node
//! references its children by index, and the builder guarantees a child's
//! index is always lower than its parent's, so trees are naturally in
//! topological order. `NodeId` is simply the arena slot of a sub-expression.
//!
//! The arena is wrapped in a [`RefCell`] so builder methods take `&self` and can
//! therefore be nested freely (e.g. `e.add(e.sqr(x), e.constant(1.0))`).

use std::cell::RefCell;

use veribound_interval::{BoxDomain, Interval};

mod parse;
pub use parse::{parse, ParseError, ParsedExpr};

/// Index of a node inside an [`Expr`] arena.
pub type NodeId = usize;

/// An expression node.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    /// Constant leaf.
    Const(f64),
    /// Variable leaf `x_i`.
    Var(usize),
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Div(NodeId, NodeId),
    Neg(NodeId),
    Powi(NodeId, i32),
    Sqrt(NodeId),
    Exp(NodeId),
    Ln(NodeId),
    Sin(NodeId),
    Cos(NodeId),
    Abs(NodeId),
}

/// An arena of expression nodes.
#[derive(Clone, Debug)]
pub struct Expr {
    nodes: RefCell<Vec<Node>>,
    n_vars: usize,
}

/// Hull of the reciprocal for *derivative* enclosures: where nothing is known
/// (a divisor of exactly zero) the derivative is unbounded, not absent.
#[inline]
fn derivative_recip(x: Interval) -> Interval {
    let r = x.recip_hull();
    if r.is_empty() {
        Interval::ENTIRE
    } else {
        r
    }
}

/// Forward interval pass over the nodes `0..=root` (children precede parents,
/// so one linear scan suffices). The flag of a node says whether the
/// sub-expression is *provably defined* at every point of the box.
fn forward(nodes: &[Node], root: NodeId, b: &BoxDomain) -> Vec<(Interval, bool)> {
    let mut v: Vec<(Interval, bool)> = Vec::with_capacity(root + 1);
    for node in &nodes[..=root] {
        let r = match *node {
            Node::Const(c) => (Interval::point(c), c.is_finite()),
            Node::Var(i) => (b.get(i), !b.get(i).is_empty()),
            Node::Add(l, r) => (v[l].0.add(v[r].0), v[l].1 && v[r].1),
            Node::Sub(l, r) => (v[l].0.sub(v[r].0), v[l].1 && v[r].1),
            // u·u is a square: the general product would forget that both
            // factors are equal and allow negative values.
            Node::Mul(l, r) if l == r => (v[l].0.powi(2), v[l].1),
            Node::Mul(l, r) => (v[l].0.mul(v[r].0), v[l].1 && v[r].1),
            Node::Div(l, r) => (
                v[l].0.mul(v[r].0.recip_hull()),
                v[l].1 && v[r].1 && !v[r].0.contains(0.0),
            ),
            Node::Neg(c) => (v[c].0.neg(), v[c].1),
            Node::Powi(c, p) => (v[c].0.powi(p), v[c].1 && (p >= 0 || !v[c].0.contains(0.0))),
            Node::Sqrt(c) => (v[c].0.sqrt(), v[c].1 && v[c].0.lo >= 0.0),
            Node::Exp(c) => (v[c].0.exp(), v[c].1),
            Node::Ln(c) => (v[c].0.ln(), v[c].1 && v[c].0.lo > 0.0),
            Node::Sin(c) => (v[c].0.sin(), v[c].1),
            Node::Cos(c) => (v[c].0.cos(), v[c].1),
            Node::Abs(c) => (v[c].0.abs(), v[c].1),
        };
        v.push(r);
    }
    v
}

/// Enclosure of `d/dx xᵖ = p·xᵖ⁻¹`.
fn powi_derivative(x: Interval, p: i32) -> Interval {
    if p == 0 {
        return Interval::ZERO;
    }
    let q = match p.checked_sub(1) {
        Some(q) => x.powi(q),
        // `i32::MIN − 1` does not exist: use xᵖ / x.
        None => x.powi(p).mul(derivative_recip(x)),
    };
    if q.is_empty() {
        Interval::ENTIRE
    } else {
        q.mul(Interval::new(p as f64, p as f64))
    }
}

impl Expr {
    /// Create an empty arena for an expression over `n_vars` variables.
    pub fn new(n_vars: usize) -> Self {
        Expr {
            nodes: RefCell::new(Vec::new()),
            n_vars,
        }
    }

    /// Number of free variables.
    #[inline]
    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// Number of nodes in the arena.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.borrow().is_empty()
    }

    /// Inspect a node (cloned).
    #[inline]
    pub fn node(&self, id: NodeId) -> Node {
        self.nodes.borrow()[id].clone()
    }

    #[inline]
    fn push(&self, n: Node) -> NodeId {
        let mut nodes = self.nodes.borrow_mut();
        let len = nodes.len();
        let known = match n {
            Node::Const(_) | Node::Var(_) => true,
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) | Node::Div(a, b) => {
                a < len && b < len
            }
            Node::Neg(a)
            | Node::Powi(a, _)
            | Node::Sqrt(a)
            | Node::Exp(a)
            | Node::Ln(a)
            | Node::Sin(a)
            | Node::Cos(a)
            | Node::Abs(a) => a < len,
        };
        // Every evaluation relies on children being stored before parents.
        assert!(known, "operand is not a node of this expression");
        nodes.push(n);
        nodes.len() - 1
    }

    // ------------------------------------------------------------- builders

    pub fn constant(&self, c: f64) -> NodeId {
        self.push(Node::Const(c))
    }

    pub fn var(&self, i: usize) -> NodeId {
        assert!(i < self.n_vars, "variable index out of range");
        self.push(Node::Var(i))
    }

    pub fn add(&self, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::Add(a, b))
    }

    pub fn sub(&self, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::Sub(a, b))
    }

    pub fn mul(&self, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::Mul(a, b))
    }

    pub fn div(&self, a: NodeId, b: NodeId) -> NodeId {
        self.push(Node::Div(a, b))
    }

    pub fn neg(&self, a: NodeId) -> NodeId {
        self.push(Node::Neg(a))
    }

    pub fn powi(&self, a: NodeId, n: i32) -> NodeId {
        self.push(Node::Powi(a, n))
    }

    pub fn sqrt(&self, a: NodeId) -> NodeId {
        self.push(Node::Sqrt(a))
    }

    pub fn exp(&self, a: NodeId) -> NodeId {
        self.push(Node::Exp(a))
    }

    pub fn ln(&self, a: NodeId) -> NodeId {
        self.push(Node::Ln(a))
    }

    pub fn sin(&self, a: NodeId) -> NodeId {
        self.push(Node::Sin(a))
    }

    pub fn cos(&self, a: NodeId) -> NodeId {
        self.push(Node::Cos(a))
    }

    pub fn abs(&self, a: NodeId) -> NodeId {
        self.push(Node::Abs(a))
    }

    /// `x²`.
    pub fn sqr(&self, a: NodeId) -> NodeId {
        self.mul(a, a)
    }

    // ----------------------------------------------------------- evaluation

    /// Evaluate at a concrete point `x` using `f64` (for sampling, not for
    /// enclosure proofs).
    pub fn eval_f64(&self, node: NodeId, x: &[f64]) -> f64 {
        let nodes = self.nodes.borrow();
        let mut v: Vec<f64> = Vec::with_capacity(node + 1);
        for n in &nodes[..=node] {
            let r = match *n {
                Node::Const(c) => c,
                Node::Var(i) => x[i],
                Node::Add(a, b) => v[a] + v[b],
                Node::Sub(a, b) => v[a] - v[b],
                Node::Mul(a, b) => v[a] * v[b],
                Node::Div(a, b) => v[a] / v[b],
                Node::Neg(a) => -v[a],
                Node::Powi(a, p) => v[a].powi(p),
                Node::Sqrt(a) => v[a].sqrt(),
                Node::Exp(a) => v[a].exp(),
                Node::Ln(a) => v[a].ln(),
                Node::Sin(a) => v[a].sin(),
                Node::Cos(a) => v[a].cos(),
                Node::Abs(a) => v[a].abs(),
            };
            v.push(r);
        }
        v[node]
    }

    /// Sound interval enclosure of the expression over `b`: it contains the
    /// value at every point of `b` *where the expression is defined*. A
    /// non-empty result does not prove that such a point exists; see
    /// [`Expr::eval_defined`].
    pub fn eval_interval(&self, node: NodeId, b: &BoxDomain) -> Interval {
        self.eval_defined(node, b).0
    }

    /// Like [`Expr::eval_interval`], together with a flag that is `true` only
    /// when the expression is proven to be defined on *all* of `b` (no square
    /// root of a possibly negative number, no division by a possible zero, no
    /// logarithm of a possibly non-positive number). Only then is the upper end
    /// of the enclosure an upper bound on the minimum over `b`.
    pub fn eval_defined(&self, node: NodeId, b: &BoxDomain) -> (Interval, bool) {
        let nodes = self.nodes.borrow();
        forward(&nodes, node, b)[node]
    }

    /// Forward interval evaluation together with a sound enclosure of the
    /// gradient (reverse-mode interval AD): returns
    /// `(value_interval, [∂f/∂x₀, …, ∂f/∂xₙ₋₁])`.
    ///
    /// The gradient encloses the derivative wherever `f` is differentiable. To
    /// conclude anything about `f` across the box (monotonicity, an interval
    /// Newton step) `f` must also be defined on all of it, because `1/x` has a
    /// negative derivative everywhere and still is not decreasing on `[-1, 1]`:
    /// use [`Expr::gradient_if_defined`].
    pub fn interval_gradient(&self, node: NodeId, b: &BoxDomain) -> (Interval, Vec<Interval>) {
        let (v, _, g) = self.gradient(node, b);
        (v, g)
    }

    /// The gradient enclosure of [`Expr::interval_gradient`], or `None` when
    /// the expression is not proven to be defined on all of `b`.
    pub fn gradient_if_defined(&self, node: NodeId, b: &BoxDomain) -> Option<Vec<Interval>> {
        let (_, defined, g) = self.gradient(node, b);
        defined.then_some(g)
    }

    fn gradient(&self, node: NodeId, b: &BoxDomain) -> (Interval, bool, Vec<Interval>) {
        let nodes = self.nodes.borrow();
        let fwd = forward(&nodes, node, b);
        let vals: Vec<Interval> = fwd.iter().map(|&(v, _)| v).collect();
        let n = node + 1;
        // Reverse pass: adjoints.
        let mut adj = vec![Interval::ZERO; n];
        adj[node] = Interval::ONE;
        for i in (0..n).rev() {
            let a = adj[i];
            if a.is_empty() || (a.lo == 0.0 && a.hi == 0.0) {
                continue;
            }
            match &nodes[i] {
                Node::Const(_) | Node::Var(_) => {}
                Node::Add(l, r) => {
                    adj[*l] = adj[*l].add(a);
                    adj[*r] = adj[*r].add(a);
                }
                Node::Sub(l, r) => {
                    adj[*l] = adj[*l].add(a);
                    adj[*r] = adj[*r].add(a.neg());
                }
                Node::Mul(l, r) => {
                    adj[*l] = adj[*l].add(a.mul(vals[*r]));
                    adj[*r] = adj[*r].add(a.mul(vals[*l]));
                }
                Node::Div(l, r) => {
                    let dr = derivative_recip(vals[*r]);
                    adj[*l] = adj[*l].add(a.mul(dr));
                    adj[*r] = adj[*r].add(a.mul(vals[*l].neg()).mul(dr).mul(dr));
                }
                Node::Neg(c) => {
                    adj[*c] = adj[*c].add(a.neg());
                }
                Node::Powi(c, p) => {
                    adj[*c] = adj[*c].add(a.mul(powi_derivative(vals[*c], *p)));
                }
                Node::Sqrt(c) => {
                    let d = derivative_recip(vals[*c].sqrt().mul(Interval::new(2.0, 2.0)));
                    adj[*c] = adj[*c].add(a.mul(d));
                }
                Node::Exp(c) => {
                    adj[*c] = adj[*c].add(a.mul(vals[*c].exp()));
                }
                Node::Ln(c) => {
                    adj[*c] = adj[*c].add(a.mul(derivative_recip(vals[*c])));
                }
                Node::Sin(c) => {
                    adj[*c] = adj[*c].add(a.mul(vals[*c].cos()));
                }
                Node::Cos(c) => {
                    adj[*c] = adj[*c].add(a.mul(vals[*c].sin().neg()));
                }
                Node::Abs(c) => {
                    let d = if vals[*c].lo > 0.0 {
                        Interval::ONE
                    } else if vals[*c].hi < 0.0 {
                        Interval::new(-1.0, -1.0)
                    } else {
                        Interval::new(-1.0, 1.0)
                    };
                    adj[*c] = adj[*c].add(a.mul(d));
                }
            }
        }
        // Gather gradient at variable leaves.
        let mut grads = vec![Interval::ZERO; self.n_vars];
        for (i, node) in nodes[..n].iter().enumerate() {
            if let Node::Var(v) = node {
                grads[*v] = grads[*v].add(adj[i]);
            }
        }
        (vals[node], fwd[node].1, grads)
    }
}

/// Ready-made benchmark / test expressions.
pub mod benchmarks {
    use super::*;

    /// Himmelblau's function `(x² + y − 11)² + (x + y² − 7)²`.
    /// Four global minima at value `0`.
    pub fn himmelblau() -> (Expr, NodeId) {
        let e = Expr::new(2);
        let x = e.var(0);
        let y = e.var(1);
        let x2 = e.sqr(x);
        let y2 = e.sqr(y);
        let t1 = e.sqr(e.sub(e.add(x2, y), e.constant(11.0)));
        let t2 = e.sqr(e.sub(e.add(x, y2), e.constant(7.0)));
        let root = e.add(t1, t2);
        (e, root)
    }

    /// Rosenbrock's function `(1 − x)² + 100(y − x²)²`, global minimum `0` at
    /// `(1, 1)`.
    pub fn rosenbrock() -> (Expr, NodeId) {
        let e = Expr::new(2);
        let x = e.var(0);
        let y = e.var(1);
        let a2 = e.sqr(e.sub(e.constant(1.0), x));
        let b2 = e.sqr(e.sub(y, e.sqr(x)));
        let root = e.add(a2, e.mul(e.constant(100.0), b2));
        (e, root)
    }

    /// 2-D Rastrigin `20 + Σ (xᵢ² − 10·cos(2πxᵢ))`, global minimum `0` at the
    /// origin.
    pub fn rastrigin() -> (Expr, NodeId) {
        let e = Expr::new(2);
        let mut acc = e.constant(20.0);
        for i in 0..2 {
            let xi = e.var(i);
            let term = e.sub(
                e.sqr(xi),
                e.mul(
                    e.constant(10.0),
                    e.cos(e.mul(e.constant(2.0 * std::f64::consts::PI), xi)),
                ),
            );
            acc = e.add(acc, term);
        }
        (e, acc)
    }

    /// 2-D Ackley, global minimum `0` at the origin.
    pub fn ackley() -> (Expr, NodeId) {
        let e = Expr::new(2);
        let x = e.var(0);
        let y = e.var(1);
        let r2 = e.mul(e.constant(0.5), e.add(e.sqr(x), e.sqr(y)));
        let t1 = e.mul(
            e.constant(-20.0),
            e.exp(e.mul(e.constant(-0.2), e.sqrt(r2))),
        );
        let cx = e.cos(e.mul(e.constant(2.0 * std::f64::consts::PI), x));
        let cy = e.cos(e.mul(e.constant(2.0 * std::f64::consts::PI), y));
        let t2 = e.exp(e.mul(e.constant(0.5), e.add(cx, cy)));
        let root = e.add(e.sub(t1, t2), e.constant(20.0 + std::f64::consts::E));
        (e, root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_eval_contains_point() {
        let (e, root) = benchmarks::himmelblau();
        let b = BoxDomain::new(vec![Interval::new(-5.0, 5.0), Interval::new(-5.0, 5.0)]);
        let enc = e.eval_interval(root, &b);
        // f(0,0) = (−11)² + (−7)² = 170
        assert!(enc.contains(170.0));
        assert!(enc.contains(0.0) || enc.lo >= 0.0);
    }

    #[test]
    fn gradient_encloses_analytic_value() {
        // f(x, y) = x*y + x^2  →  ∂f/∂x = y + 2x, ∂f/∂y = x
        let e = Expr::new(2);
        let x = e.var(0);
        let y = e.var(1);
        let xy = e.mul(x, y);
        let x2 = e.sqr(x);
        let root = e.add(xy, x2);
        let b = BoxDomain::point(&[2.0, 3.0]);
        let (_v, g) = e.interval_gradient(root, &b);
        assert!(g[0].contains(3.0 + 2.0 * 2.0)); // 7
        assert!(g[1].contains(2.0));
    }

    #[test]
    fn shared_subexpressions_are_evaluated_once() {
        // x^(2^64) by repeated squaring: 65 nodes, but 2^64 paths. The f64
        // evaluation used to follow every path.
        let e = Expr::new(1);
        let mut n = e.var(0);
        for _ in 0..64 {
            n = e.sqr(n);
        }
        assert_eq!(e.eval_f64(n, &[1.0]), 1.0);
        assert!(e.eval_interval(n, &BoxDomain::point(&[1.0])).contains(1.0));
    }

    #[test]
    fn deep_expressions_do_not_overflow_the_stack() {
        let e = Expr::new(1);
        let mut n = e.var(0);
        for _ in 0..1_000_000 {
            n = e.neg(n);
        }
        let b = BoxDomain::new(vec![Interval::new(1.0, 2.0)]);
        assert_eq!(e.eval_f64(n, &[1.5]), 1.5);
        assert_eq!(e.eval_interval(n, &b), Interval::new(1.0, 2.0));
        assert!(e.interval_gradient(n, &b).1[0].contains(1.0));
    }

    #[test]
    #[should_panic(expected = "not a node of this expression")]
    fn foreign_node_ids_are_rejected() {
        let e = Expr::new(1);
        e.add(0, 0);
    }

    #[test]
    fn derivative_of_the_most_negative_power_does_not_overflow() {
        // `p − 1` overflowed: a panic in debug, a wrong exponent in release.
        let e = Expr::new(1);
        let r = e.powi(e.var(0), i32::MIN);
        let (_, g) = e.interval_gradient(r, &BoxDomain::new(vec![Interval::new(1.0, 1.0)]));
        assert!(g[0].contains(i32::MIN as f64), "{:?}", g[0]);
    }

    #[test]
    fn definedness_is_tracked() {
        let e = Expr::new(1);
        let x = e.var(0);
        let on = |id, lo, hi| {
            e.eval_defined(id, &BoxDomain::new(vec![Interval::new(lo, hi)]))
                .1
        };
        let (s, l) = (e.sqrt(x), e.ln(x));
        let (r, q) = (e.powi(x, -1), e.div(e.constant(1.0), x));
        assert!(on(s, 0.0, 4.0) && !on(s, -1.0, 4.0));
        assert!(on(l, 0.5, 4.0) && !on(l, 0.0, 4.0));
        assert!(on(r, 0.5, 4.0) && !on(r, -1.0, 4.0));
        assert!(on(q, -4.0, -0.5) && !on(q, 0.0, 4.0));
        // The square of any sub-expression is known not to be negative.
        assert!(on(e.sqrt(e.sqr(e.sin(x))), -9.0, 9.0));
    }

    #[test]
    fn f64_and_interval_agree_on_point() {
        let (e, root) = benchmarks::rosenbrock();
        let p = [0.5, 0.25];
        let b = BoxDomain::point(&p);
        let iv = e.eval_interval(root, &b);
        let fv = e.eval_f64(root, &p);
        assert!(iv.contains(fv));
    }
}
