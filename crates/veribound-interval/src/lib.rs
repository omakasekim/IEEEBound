//! Certified outward-rounded interval arithmetic.
//!
//! # Representation
//!
//! An [`Interval`] is a closed set `[lo, hi] ⊆ ℝ ∪ {±∞}` stored as two `f64`
//! endpoints. The special values follow the classical convention used by
//! interval libraries (e.g. the "empty = reversed bound" trick):
//!
//! * [`Interval::EMPTY`] is encoded as `lo = +∞, hi = −∞` (i.e. `lo > hi`).
//! * [`Interval::ENTIRE`] is `lo = −∞, hi = +∞` (i.e. `(−∞, +∞)`).
//! * A `NaN` in either endpoint is *contained*: every query treats such a value
//!   as empty, so a `NaN` produced by an out-of-domain operation can never leak
//!   an unsound "result".
//!
//! # Enclosure discipline (outward rounding)
//!
//! Every arithmetic/transcendental operation returns an interval whose machine
//! endpoints are *outside* the true real result:
//!
//! * lower bounds are pushed down with [`f64::next_down`] and upper bounds are
//!   pushed up with [`f64::next_up`] whenever the operation was inexact.
//!   Sums recover their rounding error exactly, so an exact sum stays exact;
//! * negation, and a product with an exact zero, are exact and not widened;
//! * `exp`, `ln`, `sin` and `cos` come from the platform's math library, whose
//!   accuracy Rust does not specify. Their bounds are widened by
//!   [`LIBM_ULPS`] steps, so they hold as long as the library is accurate to
//!   that many units in the last place (every mainstream libm is within 1);
//! * infinite endpoints are never "rounded" further (they are already exact);
//! * out-of-domain inputs (`ln(x)` for `x ≤ 0`, `sqrt(x)` for `x < 0`) are
//!   handled by intersecting with the mathematical domain, returning [`EMPTY`]
//!   when no valid point remains.

use std::fmt;

mod boxdomain;
pub use boxdomain::BoxDomain;

/// A rigorous closed interval `[lo, hi]`.
#[derive(Clone, Copy, PartialEq)]
pub struct Interval {
    /// Lower endpoint. May be `−∞`.
    pub lo: f64,
    /// Upper endpoint. May be `+∞`.
    pub hi: f64,
}

/// The empty interval: `lo > hi` (encoded `[+∞, −∞]`).
pub const EMPTY: Interval = Interval {
    lo: f64::INFINITY,
    hi: f64::NEG_INFINITY,
};

/// The entire real line `(−∞, +∞)`.
pub const ENTIRE: Interval = Interval {
    lo: f64::NEG_INFINITY,
    hi: f64::INFINITY,
};

/// A degenerate zero interval `[0, 0]`.
pub const ZERO: Interval = Interval { lo: 0.0, hi: 0.0 };

/// A degenerate one interval `[1, 1]`.
pub const ONE: Interval = Interval { lo: 1.0, hi: 1.0 };

/// Round `x` down toward `−∞` for use as a lower bound. `−∞` is already an
/// exact endpoint and NaN is left alone so it is contained by
/// [`Interval::is_empty`]. A `+∞` lower bound only arises from a finite result
/// that overflowed (for example `exp(710)` or `MAX + MAX`), so it is lowered to
/// `f64::MAX`: `[+∞, +∞]` would contain no real number at all.
#[inline]
fn round_down(x: f64) -> f64 {
    if x.is_finite() {
        x.next_down()
    } else if x == f64::INFINITY {
        f64::MAX
    } else {
        x
    }
}

/// Round `x` up toward `+∞` for use as an upper bound (`−∞` from a negative
/// overflow is raised to `−f64::MAX`).
#[inline]
fn round_up(x: f64) -> f64 {
    if x.is_finite() {
        x.next_up()
    } else if x == f64::NEG_INFINITY {
        f64::MIN
    } else {
        x
    }
}

/// Steps added on each side of a math-library result (`exp`, `ln`, `sin`,
/// `cos`). IEEE-754 does not require those functions to be correctly rounded.
pub const LIBM_ULPS: u32 = 4;

/// `x` lowered by [`LIBM_ULPS`] steps.
#[inline]
fn libm_down(x: f64) -> f64 {
    (0..LIBM_ULPS).fold(x, |v, _| round_down(v))
}

/// `x` raised by [`LIBM_ULPS`] steps.
#[inline]
fn libm_up(x: f64) -> f64 {
    (0..LIBM_ULPS).fold(x, |v, _| round_up(v))
}

/// Rounding error `(a + b) − fl(a + b)`, exact for finite sums (Knuth's
/// TwoSum; additions never lose bits to underflow).
#[inline]
fn sum_error(a: f64, b: f64, s: f64) -> f64 {
    let bb = s - a;
    (a - (s - bb)) + (b - bb)
}

/// Largest `f64` known to be ≤ the exact sum `a + b`.
#[inline]
fn add_down(a: f64, b: f64) -> f64 {
    let s = a + b;
    // A NaN error (an overflow inside TwoSum) counts as inexact.
    if s.is_finite() && sum_error(a, b, s) >= 0.0 {
        s
    } else {
        round_down(s)
    }
}

/// Smallest `f64` known to be ≥ the exact sum `a + b`.
#[inline]
fn add_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    if s.is_finite() && sum_error(a, b, s) <= 0.0 {
        s
    } else {
        round_up(s)
    }
}

/// Lower bound on the exact product `a·b` of two non-negative values.
/// The result is clamped at `0` (a rounded-down zero would turn negative and
/// break the monotonicity [`pow_down`] relies on) and a finite overflow is
/// clamped at `f64::MAX` (the exact product is finite, so `+∞` is not a valid
/// lower bound).
#[inline]
fn mul_down_nonneg(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let p = a * b;
    if p == f64::INFINITY && a.is_finite() && b.is_finite() {
        f64::MAX
    } else {
        round_down(p).max(0.0)
    }
}

/// Upper bound on the exact product `a·b` of two non-negative values.
#[inline]
fn mul_up_nonneg(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    round_up(a * b)
}

/// Lower bound on `xⁿ` for `x ≥ 0`, `n ≥ 1` (square-and-multiply with every
/// product rounded down).
fn pow_down(x: f64, n: u32) -> f64 {
    let mut result = 1.0;
    let mut base = x;
    let mut e = n;
    loop {
        if e & 1 == 1 {
            result = mul_down_nonneg(result, base);
        }
        e >>= 1;
        if e == 0 {
            return result;
        }
        base = mul_down_nonneg(base, base);
    }
}

/// Upper bound on `xⁿ` for `x ≥ 0`, `n ≥ 1` (square-and-multiply with every
/// product rounded up).
fn pow_up(x: f64, n: u32) -> f64 {
    let mut result = 1.0;
    let mut base = x;
    let mut e = n;
    loop {
        if e & 1 == 1 {
            result = mul_up_nonneg(result, base);
        }
        e >>= 1;
        if e == 0 {
            return result;
        }
        base = mul_up_nonneg(base, base);
    }
}

/// Extended-real multiplication used by interval multiplication. The only NaN
/// hazard in the four-corner product is `0 * ±∞`; for a closed interval the
/// value `0` is itself an endpoint, so the true product set maps a zero corner
/// to `0` while neighbouring non-zero corners supply the ±∞ limits. The sign of
/// a zero corner is irrelevant (`−0.0 == 0.0`).
#[inline]
fn mul_ext(x: f64, y: f64) -> f64 {
    if x == 0.0 || y == 0.0 {
        0.0
    } else {
        x * y
    }
}

// `add`/`sub`/`mul`/`div`/`neg` are the crate's published method API, used by
// every other crate; renaming them to quiet clippy would break callers.
#[allow(clippy::should_implement_trait)]
impl Interval {
    /// The empty interval `[+∞, −∞]`.
    pub const EMPTY: Interval = Interval {
        lo: f64::INFINITY,
        hi: f64::NEG_INFINITY,
    };
    /// The entire real line `(−∞, +∞)`.
    pub const ENTIRE: Interval = Interval {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };
    /// The degenerate zero interval `[0, 0]`.
    pub const ZERO: Interval = Interval { lo: 0.0, hi: 0.0 };
    /// The degenerate one interval `[1, 1]`.
    pub const ONE: Interval = Interval { lo: 1.0, hi: 1.0 };

    /// Build an interval from already-rounded endpoints, normalising `NaN`
    /// (contained → empty) and reversed bounds (`lo > hi` → empty).
    #[inline]
    pub fn new(lo: f64, hi: f64) -> Self {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            EMPTY
        } else {
            Interval { lo, hi }
        }
    }

    /// Build an interval from *exact* (real) endpoints, applying outward
    /// rounding: the returned interval is guaranteed to contain `[lo, hi]`.
    #[inline]
    pub fn from_exact(lo: f64, hi: f64) -> Self {
        Self::new(round_down(lo), round_up(hi))
    }

    /// Degenerate interval `[x, x]` with outward rounding.
    #[inline]
    pub fn point(x: f64) -> Self {
        Self::from_exact(x, x)
    }

    /// `true` iff the interval contains no points.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.lo.is_nan() || self.hi.is_nan() || self.lo > self.hi
    }

    /// `true` iff the interval is the entire real line.
    #[inline]
    pub fn is_entire(self) -> bool {
        self.lo == f64::NEG_INFINITY && self.hi == f64::INFINITY
    }

    /// `true` iff the interval is a single point.
    #[inline]
    pub fn is_point(self) -> bool {
        !self.is_empty() && self.lo == self.hi
    }

    /// `true` iff `x ∈ [lo, hi]`.
    #[inline]
    pub fn contains(self, x: f64) -> bool {
        !self.is_empty() && self.lo <= x && x <= self.hi
    }

    /// `true` iff `other ⊆ self`.
    #[inline]
    pub fn contains_interval(self, other: Interval) -> bool {
        if other.is_empty() {
            return true; // the empty set is a subset of everything
        }
        !self.is_empty() && self.lo <= other.lo && other.hi <= self.hi
    }

    /// Width `hi − lo` (may be `+∞`); `0.0` for the empty interval.
    #[inline]
    pub fn width(self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.hi - self.lo
        }
    }

    /// Width rounded up, for termination criteria that must stay conservative.
    #[inline]
    pub fn width_up(self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            round_up(self.hi - self.lo)
        }
    }

    /// Radius `width / 2`, rounded up.
    #[inline]
    pub fn radius(self) -> f64 {
        round_up(self.width() * 0.5)
    }

    /// Midpoint. For an unbounded interval a finite representative is
    /// returned, strictly inside the interval whenever one exists, so that
    /// repeated bisection makes progress. Returns `NaN` for the empty interval.
    #[inline]
    pub fn mid(self) -> f64 {
        if self.is_empty() {
            return f64::NAN;
        }
        // A point of (lo, +∞): zero, one, then doubling towards f64::MAX.
        fn above(lo: f64) -> f64 {
            if lo < 0.0 {
                0.0
            } else if lo < 1.0 {
                1.0
            } else {
                (lo * 2.0).min(f64::MAX)
            }
        }
        match (self.lo == f64::NEG_INFINITY, self.hi == f64::INFINITY) {
            (true, true) => 0.0,
            (true, false) => -above(-self.hi),
            (false, true) => above(self.lo),
            (false, false) => {
                let w = self.hi - self.lo;
                let m = if w.is_finite() {
                    self.lo + w * 0.5
                } else {
                    // `hi − lo` overflowed, so both halves are huge and exact.
                    self.lo * 0.5 + self.hi * 0.5
                };
                m.clamp(self.lo, self.hi)
            }
        }
    }

    /// `true` when some `f64` lies strictly between the endpoints, so that
    /// [`Interval::bisect`] returns two strictly smaller halves.
    #[inline]
    pub fn is_splittable(self) -> bool {
        let m = self.mid();
        self.lo < m && m < self.hi
    }

    /// Split at the midpoint into `[lo, m]` and `[m, hi]`. The union is always
    /// all of `self`; if `self` is not splittable one half equals `self`.
    #[inline]
    pub fn bisect(self) -> (Interval, Interval) {
        let m = self.mid();
        (Interval::new(self.lo, m), Interval::new(m, self.hi))
    }

    /// Magnitude `max(|lo|, |hi|)` rounded up (0 for empty).
    #[inline]
    pub fn mag(self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            round_up(self.lo.abs().max(self.hi.abs()))
        }
    }

    // ---------------------------------------------------------------- set ops

    /// Convex hull of two intervals.
    #[inline]
    pub fn hull(self, other: Interval) -> Interval {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Interval::new(self.lo.min(other.lo), self.hi.max(other.hi))
    }

    /// Intersection `self ∩ other` (empty when disjoint).
    #[inline]
    pub fn intersect(self, other: Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return EMPTY;
        }
        Interval::new(self.lo.max(other.lo), self.hi.min(other.hi))
    }

    /// Additive negation `−[lo, hi] = [−hi, −lo]` (exact).
    #[inline]
    pub fn neg(self) -> Interval {
        if self.is_empty() {
            return EMPTY;
        }
        Interval::new(-self.hi, -self.lo)
    }

    // ------------------------------------------------------------- arithmetic

    /// `self + other`.
    #[inline]
    pub fn add(self, other: Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return EMPTY;
        }
        Interval::new(add_down(self.lo, other.lo), add_up(self.hi, other.hi))
    }

    /// `self − other`.
    #[inline]
    pub fn sub(self, other: Interval) -> Interval {
        self.add(other.neg())
    }

    /// `self · other` via the four-corner product.
    #[inline]
    pub fn mul(self, other: Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return EMPTY;
        }
        if self == ZERO || other == ZERO {
            return ZERO;
        }
        let c1 = mul_ext(self.lo, other.lo);
        let c2 = mul_ext(self.lo, other.hi);
        let c3 = mul_ext(self.hi, other.lo);
        let c4 = mul_ext(self.hi, other.hi);
        let lo = c1.min(c2).min(c3).min(c4);
        let hi = c1.max(c2).max(c3).max(c4);
        Interval::new(round_down(lo), round_up(hi))
    }

    /// Reciprocal `1 / [lo, hi]` for an interval that excludes `0`. Returns
    /// [`EMPTY`] when `0 ∈ self` (use [`Interval::extended_div`] to split).
    #[inline]
    pub fn recip(self) -> Interval {
        if self.is_empty() {
            return EMPTY;
        }
        if self.lo > 0.0 {
            // decreasing on the positive branch
            Interval::new(round_down(1.0 / self.hi), round_up(1.0 / self.lo))
        } else if self.hi < 0.0 {
            Interval::new(round_down(1.0 / self.hi), round_up(1.0 / self.lo))
        } else {
            EMPTY // 0 ∈ [lo, hi]
        }
    }

    /// Convex hull of `{1/x : x ∈ self, x ≠ 0}`: `[1/hi, +∞]` when only the
    /// lower endpoint is zero, the whole line when `0` is interior, and
    /// [`EMPTY`] only for the empty interval and `[0, 0]`.
    #[inline]
    pub fn recip_hull(self) -> Interval {
        if self.is_empty() || self == ZERO {
            EMPTY
        } else if self.lo == 0.0 {
            Interval::new(round_down(1.0 / self.hi).max(0.0), f64::INFINITY)
        } else if self.hi == 0.0 {
            Interval::new(f64::NEG_INFINITY, round_up(1.0 / self.lo).min(0.0))
        } else if self.lo < 0.0 && self.hi > 0.0 {
            ENTIRE
        } else {
            self.recip()
        }
    }

    /// `self / other` where `other` excludes `0`. Returns [`EMPTY`] when
    /// `0 ∈ other` (division is genuinely unbounded; use [`extended_div`]).
    #[inline]
    pub fn div(self, other: Interval) -> Interval {
        let r = other.recip();
        if r.is_empty() {
            EMPTY
        } else {
            self.mul(r)
        }
    }

    /// Set-valued division `self / other`, returning `0`, `1`, or `2` intervals
    /// exactly when the divisor straddles zero. Never panics.
    pub fn extended_div(self, other: Interval) -> Vec<Interval> {
        if self.is_empty() || other.is_empty() {
            return Vec::new();
        }
        if other.lo > 0.0 || other.hi < 0.0 {
            // 0 ∉ divisor: ordinary division.
            let r = other.recip();
            return if r.is_empty() {
                Vec::new()
            } else {
                vec![self.mul(r)]
            };
        }
        if other.lo == 0.0 && other.hi == 0.0 {
            // Division by the exact zero set → no finite results.
            return Vec::new();
        }
        // 0 ∈ divisor. Break the punctured domain into (−∞,0) and (0,+∞).
        let mut out = Vec::new();
        if other.lo < 0.0 {
            // piece on (−∞, 0):  1/x ∈ (−∞, 1/other.lo]
            let p = Interval::new(f64::NEG_INFINITY, round_up(1.0 / other.lo));
            out.push(self.mul(p));
        }
        if other.hi > 0.0 {
            // piece on (0, +∞):  1/x ∈ [1/other.hi, +∞)
            let p = Interval::new(round_down(1.0 / other.hi), f64::INFINITY);
            out.push(self.mul(p));
        }
        // Collapse duplicate degenerate pieces (e.g. 0 / [−1,1] = {0}).
        out.dedup();
        out
    }

    /// Integer power `selfⁿ`.
    ///
    /// Endpoint powers are computed by [`pow_down`] / [`pow_up`], which round
    /// every intermediate product in the safe direction. (`f64::powi` performs
    /// several round-to-nearest multiplications, so its error can exceed the
    /// single ulp that one `next_down`/`next_up` step covers, e.g. `13¹⁷`.)
    pub fn powi(self, n: i32) -> Interval {
        if self.is_empty() {
            return EMPTY;
        }
        if n == 0 {
            return ONE;
        }
        if n > 0 {
            let nu = n as u32;
            if nu % 2 == 1 {
                // odd power: monotone increasing, xⁿ = −|x|ⁿ for x < 0
                let lo = if self.lo < 0.0 {
                    -pow_up(-self.lo, nu)
                } else {
                    pow_down(self.lo, nu)
                };
                let hi = if self.hi < 0.0 {
                    -pow_down(-self.hi, nu)
                } else {
                    pow_up(self.hi, nu)
                };
                return Interval::new(lo, hi);
            }
            // even power: xⁿ ≥ 0, min 0 if 0 ∈ [lo,hi], else min(|lo|,|hi|)ⁿ
            let m = self.lo.abs().min(self.hi.abs());
            let mm = self.lo.abs().max(self.hi.abs());
            let lower = if self.lo <= 0.0 && 0.0 <= self.hi {
                0.0
            } else {
                pow_down(m, nu)
            };
            Interval::new(lower, pow_up(mm, nu))
        } else {
            // negative power: xⁿ = 1 / xᵐ with m = −n. Use set-valued division
            // and take the hull so a base straddling 0 yields the correct
            // (possibly unbounded) enclosure instead of an unsound ∅.
            if n == i32::MIN {
                // `−i32::MIN` overflows; use xⁿ = (x^(n/2))² instead.
                return self.powi(n / 2).powi(2);
            }
            let pm = self.powi(-n);
            let pieces = ONE.extended_div(pm);
            let mut acc = EMPTY;
            for p in pieces {
                acc = acc.hull(p);
            }
            acc
        }
    }

    /// Square root, domain `[0, +∞)`.
    #[inline]
    pub fn sqrt(self) -> Interval {
        if self.is_empty() || self.hi < 0.0 {
            return EMPTY;
        }
        let lo_in = self.lo.max(0.0);
        // √0 = 0 exactly, and a square root is never negative.
        let hi = if self.hi == 0.0 {
            0.0
        } else {
            round_up(self.hi.sqrt())
        };
        Interval::new(round_down(lo_in.sqrt()).max(0.0), hi)
    }

    /// `exp([lo, hi])` (monotone increasing).
    #[inline]
    pub fn exp(self) -> Interval {
        if self.is_empty() {
            return EMPTY;
        }
        Interval::new(libm_down(self.lo.exp()).max(0.0), libm_up(self.hi.exp()))
    }

    /// Natural logarithm, domain `(0, +∞)`. If the lower endpoint is ≤ 0 the
    /// result's lower bound is `−∞` (since `ln(x) → −∞` as `x → 0⁺`).
    #[inline]
    pub fn ln(self) -> Interval {
        if self.is_empty() || self.hi <= 0.0 {
            return EMPTY;
        }
        let lo_in = self.lo.max(0.0);
        Interval::new(libm_down(lo_in.ln()), libm_up(self.hi.ln()))
    }

    /// `sin([lo, hi])`, sound over any width.
    pub fn sin(self) -> Interval {
        if self.is_empty() {
            return EMPTY;
        }
        // A full period covers the whole codomain.
        if round_up(self.hi - self.lo) >= TAU_LO {
            return Interval::new(-1.0, 1.0);
        }
        if self.lo < self.hi && self.mag() > TRIG_LIMIT {
            return Interval::new(-1.0, 1.0);
        }
        let mut lo = libm_down(self.lo.sin().min(self.hi.sin())).max(-1.0);
        let mut hi = libm_up(self.lo.sin().max(self.hi.sin())).min(1.0);
        // Extrema of sin occur at π/2 + kπ (k even → +1, k odd → −1).
        for k in critical_ks(self.lo, self.hi, FRAC_PI_2) {
            if k & 1 == 0 {
                hi = 1.0;
            } else {
                lo = -1.0;
            }
        }
        Interval::new(lo, hi)
    }

    /// `cos([lo, hi])`, sound over any width.
    pub fn cos(self) -> Interval {
        if self.is_empty() {
            return EMPTY;
        }
        if round_up(self.hi - self.lo) >= TAU_LO {
            return Interval::new(-1.0, 1.0);
        }
        if self.lo < self.hi && self.mag() > TRIG_LIMIT {
            return Interval::new(-1.0, 1.0);
        }
        let mut lo = libm_down(self.lo.cos().min(self.hi.cos())).max(-1.0);
        let mut hi = libm_up(self.lo.cos().max(self.hi.cos())).min(1.0);
        // Extrema of cos occur at kπ (k even → +1, k odd → −1).
        for k in critical_ks(self.lo, self.hi, 0.0) {
            if k & 1 == 0 {
                hi = 1.0;
            } else {
                lo = -1.0;
            }
        }
        Interval::new(lo, hi)
    }

    /// `|self|`.
    #[inline]
    pub fn abs(self) -> Interval {
        if self.is_empty() {
            return EMPTY;
        }
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.neg()
        } else {
            Interval::new(0.0, round_up(self.lo.abs().max(self.hi.abs())))
        }
    }

    /// Scalar `k · self`.
    #[inline]
    pub fn scale(self, k: f64) -> Interval {
        self.mul(Interval::point(k))
    }
}

// -------------------------------------------------------------------- helpers

/// Lower bound on `2π` used only as an early-exit optimisation: since the range
/// of sin/cos is always a subset of `[−1, 1]`, returning `[−1, 1]` is *always*
/// sound regardless of width, so the exact value here is immaterial.
const TAU_LO: f64 = 2.0 * std::f64::consts::PI;
/// Largest magnitude for which critical points are located. Beyond it the
/// rounding error of `k·π` approaches a period, so a non-degenerate interval
/// gets the full codomain `[−1, 1]` instead.
const TRIG_LIMIT: f64 = 1e12;
/// `π/2` as a plain f64 constant for critical-point indexing.
const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;

/// Return every integer `k` such that the *critical point* `p + kπ` may lie
/// inside `[lo, hi]`. The caller only invokes this once the interval is known
/// to span strictly less than `2π` and to stay within [`TRIG_LIMIT`], so at
/// most three critical points can lie inside; `n0 = floor((lo − p)/π)` anchors
/// the search and only a constant-size window is examined.
///
/// Inclusion of `±1` (the extremal values of sin/cos) is the *sound* direction:
/// at worst the enclosure is a little looser near an exact critical point,
/// never too tight.
fn critical_ks(lo: f64, hi: f64, p: f64) -> Vec<i64> {
    // A degenerate interval holds a critical point only if a float equals
    // p + kπ exactly, which never happens except at 0 = 0·π (π is irrational),
    // where cos(0) is widened to 1 anyway.
    if lo == hi {
        return Vec::new();
    }
    let pi = std::f64::consts::PI;
    let n0 = ((lo - p) / pi).floor() as i64;
    let mut out = Vec::new();
    for k in n0 - 1..=n0 + 3 {
        // Enclosure of the true irrational critical point p + kπ. The error
        // has four parts: π itself, p itself, the product and the sum. Each is
        // at most ε/2 relative to |p| + |kπ|, so 4ε covers them with room to
        // spare (one ulp of the result is less than the sum of the four).
        let kp = (k as f64) * pi;
        let c = p + kp;
        let err = 4.0 * f64::EPSILON * (p.abs() + kp.abs());
        if c - err <= hi && c + err >= lo {
            out.push(k);
        }
    }
    out
}

impl fmt::Debug for Interval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            write!(f, "∅")
        } else {
            write!(f, "[{}, {}]", self.lo, self.hi)
        }
    }
}

impl fmt::Display for Interval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            write!(f, "empty")
        } else if self.is_entire() {
            write!(f, "(-inf, +inf)")
        } else {
            write!(f, "[{:.17e}, {:.17e}]", self.lo, self.hi)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_entire() {
        assert!(EMPTY.is_empty());
        assert!(!ENTIRE.is_empty());
        assert!(ENTIRE.is_entire());
        assert!(!Interval::new(0.0, 0.0).is_empty());
        // NaN is contained.
        assert!(Interval::new(f64::NAN, 0.0).is_empty());
        assert!(Interval::new(0.0, f64::NAN).is_empty());
    }

    #[test]
    fn outward_rounding_add_sub() {
        // 0.1 is not exactly representable; outward rounding must widen.
        let a = Interval::point(0.1);
        let b = Interval::point(0.2);
        let s = a.add(b);
        assert!(s.lo <= 0.1 + 0.2 && s.hi >= 0.1 + 0.2);
        assert!(s.contains(0.1 + 0.2));
    }

    #[test]
    fn mul_division_edge_cases() {
        // Exact zero times Entire → a tiny interval containing 0 (outward
        // rounding widens the degenerate result).
        assert!(Interval::ZERO.mul(ENTIRE).contains(0.0));
        // Entire * Entire == Entire
        assert!(ENTIRE.mul(ENTIRE).is_entire());
        // sign cases
        let p = Interval::new(1.0, 2.0);
        let n = Interval::new(-2.0, -1.0);
        let z = Interval::new(-1.0, 1.0);
        assert!(p.mul(n).contains_interval(Interval::new(-4.0, -1.0)));
        assert!(z.mul(z).contains_interval(Interval::new(-1.0, 1.0)));
    }

    #[test]
    fn extended_division_straddling_zero() {
        let num = Interval::point(1.0);
        let den = Interval::new(-2.0, 3.0);
        let pieces = num.extended_div(den);
        assert_eq!(pieces.len(), 2);
        // 1/[-2,0) = (-inf,-0.5], 1/(0,3] = [1/3,+inf)
        assert!(pieces[0].lo == f64::NEG_INFINITY);
        assert!(pieces[0].contains(-0.5));
        assert!(pieces[0].contains(-1.0));
        assert!(pieces[1].hi == f64::INFINITY);
        assert!(pieces[1].contains(1.0 / 3.0));
        assert!(pieces[1].contains(1.0));

        // 0 / [-2,3] == {0}
        let z = Interval::ZERO.extended_div(den);
        assert_eq!(z.len(), 1);
        assert!(z[0].contains(0.0));

        // division by exact zero → empty
        assert!(num.extended_div(Interval::ZERO).is_empty());
    }

    #[test]
    fn transcendentals_domain_clamping() {
        assert!(Interval::new(-1.0, 4.0).sqrt().contains(2.0));
        assert!(!Interval::new(-1.0, 4.0).sqrt().contains(-1.0));
        assert!(Interval::new(-3.0, -1.0).sqrt().is_empty());

        // ln over (0, 1] has lower bound -inf
        let l = Interval::new(0.0, 1.0).ln();
        assert!(l.lo == f64::NEG_INFINITY);
        assert!(l.contains(0.0_f64.ln()));
        assert!(Interval::new(-2.0, 0.0).ln().is_empty());
    }

    #[test]
    fn sin_cos_soundness() {
        // Full period.
        assert_eq!(Interval::new(0.0, TAU_LO).sin(), Interval::new(-1.0, 1.0));
        // Contains a max at π/2.
        let s = Interval::new(0.0, 2.0).sin();
        assert!(s.contains(1.0));
        assert!(s.hi >= 1.0);
        // cos contains 1 at 0.
        let c = Interval::new(-1.0, 1.0).cos();
        assert!(c.contains(1.0));
    }

    #[test]
    fn powi_even_odd() {
        let a = Interval::new(-2.0, 3.0);
        assert!(a.powi(2).contains_interval(Interval::new(0.0, 9.0)));
        let b = Interval::new(-2.0, -1.0);
        assert!(b.powi(2).contains_interval(Interval::new(1.0, 4.0)));
        // odd power is monotone
        let c = Interval::new(-2.0, 3.0);
        assert!(c.powi(3).contains_interval(Interval::new(-8.0, 27.0)));
    }

    /// Compare an f64 endpoint against an exact integer (`exact < 2^128`).
    fn le_exact(x: f64, exact: u128) -> bool {
        x < 0.0 || x.floor() as u128 <= exact
    }
    fn ge_exact(x: f64, exact: u128) -> bool {
        x.is_infinite() || x.ceil() as u128 >= exact
    }

    #[test]
    fn powi_encloses_exact_integer_powers() {
        // f64::powi(13, 17) is off by more than one ulp, so a single
        // next_down/next_up widening is not an enclosure. Check every power
        // b^n < 2^128 of small integer bases against exact u128 arithmetic.
        for b in 2u128..=64 {
            let mut exact: u128 = 1;
            for n in 1..=127i32 {
                exact = match exact.checked_mul(b) {
                    Some(v) => v,
                    None => break,
                };
                let r = Interval::new(b as f64, b as f64).powi(n);
                assert!(
                    le_exact(r.lo, exact) && ge_exact(r.hi, exact),
                    "{b}^{n} = {exact} not enclosed by {r:?}"
                );
                // Odd powers of a negative base: (−b)ⁿ = −bⁿ.
                if n % 2 == 1 {
                    let neg = Interval::new(-(b as f64), -(b as f64)).powi(n);
                    assert!(
                        le_exact(-neg.hi, exact) && ge_exact(-neg.lo, exact),
                        "(-{b})^{n} = -{exact} not enclosed by {neg:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn powi_handles_extreme_exponents() {
        // −i32::MIN overflows; this must not panic and must stay sound.
        let r = Interval::new(0.5, 2.0).powi(i32::MIN);
        assert!(r.contains(0.0) || r.lo <= 0.0);
        assert_eq!(r.hi, f64::INFINITY);
        assert!(Interval::new(1.0, 1.0).powi(i32::MIN).contains(1.0));
        // Large positive power that overflows f64 keeps a finite lower bound
        // only when the exact value is finite.
        let big = Interval::new(10.0, 10.0).powi(400);
        assert!(big.lo <= f64::MAX && big.hi == f64::INFINITY);
        // Underflow keeps a non-negative lower bound for even powers.
        let tiny = Interval::new(-1e-200, 1e-200).powi(4);
        assert!(tiny.lo <= 0.0 && tiny.hi >= 0.0);
    }

    #[test]
    fn overflowing_bounds_stay_finite_and_sound() {
        // exp(710) ≈ 2.2e308 overflows f64 but is a real number: the
        // enclosure must not be [+inf, +inf].
        let e = Interval::point(710.0).exp();
        assert!(!e.is_empty() && e.lo <= f64::MAX && e.hi == f64::INFINITY);
        let m = Interval::point(f64::MAX);
        let s = m.add(m);
        assert!(s.lo <= f64::MAX && s.hi == f64::INFINITY, "{s:?}");
        let p = Interval::point(1e200).mul(Interval::point(1e200));
        assert!(p.lo <= f64::MAX && p.hi == f64::INFINITY, "{p:?}");
        let n = Interval::point(-1e200).mul(Interval::point(1e200));
        assert!(n.lo == f64::NEG_INFINITY && n.hi >= f64::MIN, "{n:?}");
        let r = Interval::new(5e-324, 1.0).recip();
        assert!(r.lo <= 1.0 && r.hi == f64::INFINITY, "{r:?}");
    }

    #[test]
    fn sin_cos_huge_arguments_do_not_overflow() {
        // floor(x / π) saturates at i64::MAX/MIN; the ±3 search window must
        // not overflow (a debug-build panic before).
        for x in [1e300, -1e300, f64::MAX, f64::MIN, 3e19, -3e19] {
            let s = Interval::new(x, x).sin();
            let c = Interval::new(x, x).cos();
            assert!(
                s.contains(x.sin()) && c.contains(x.cos()),
                "{x}: {s:?} {c:?}"
            );
        }
    }

    #[test]
    fn hull_intersect() {
        let a = Interval::new(0.0, 1.0);
        let b = Interval::new(0.5, 2.0);
        assert_eq!(a.hull(b), Interval::new(0.0, 2.0));
        assert_eq!(a.intersect(b), Interval::new(0.5, 1.0));
        assert!(a.intersect(Interval::new(2.0, 3.0)).is_empty());
        assert_eq!(a.hull(EMPTY), a);
    }
}
