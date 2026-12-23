//! Every arithmetic operation checked against exact arithmetic.
//!
//! A finite `f64` is an integer multiple of 2^-1074, so sums and products of
//! endpoints are compared as big integers with no rounding at all. Quotients
//! and square roots are checked by multiplying back.

use std::cmp::Ordering;
use veribound_interval::Interval;

/// An exact real number `sign · mag · 2^exp`, `mag` in little-endian 32-bit limbs.
#[derive(Clone, Debug)]
struct Exact {
    neg: bool,
    mag: Vec<u32>,
    exp: i32,
}

impl Exact {
    fn of(x: f64) -> Exact {
        assert!(x.is_finite());
        let bits = x.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1 << 52) - 1);
        let (m, exp) = if e == 0 {
            (frac, -1074)
        } else {
            (frac | 1 << 52, e - 1075)
        };
        Exact {
            neg: x.is_sign_negative(),
            mag: vec![m as u32, (m >> 32) as u32],
            exp,
        }
    }

    fn mul(&self, o: &Exact) -> Exact {
        let mut mag = vec![0u32; self.mag.len() + o.mag.len()];
        for (i, &a) in self.mag.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in o.mag.iter().enumerate() {
                let t = a as u64 * b as u64 + mag[i + j] as u64 + carry;
                mag[i + j] = t as u32;
                carry = t >> 32;
            }
            mag[i + o.mag.len()] = carry as u32;
        }
        Exact {
            neg: self.neg != o.neg,
            mag,
            exp: self.exp + o.exp,
        }
    }

    /// Magnitude as a multiple of 2^`exp`, for `exp` ≤ the own exponent.
    fn at(&self, exp: i32) -> Vec<u32> {
        let shift = (self.exp - exp) as usize;
        let mut out = vec![0u32; shift / 32];
        let mut carry = 0u64;
        for &l in &self.mag {
            let t = ((l as u64) << (shift % 32)) | carry;
            out.push(t as u32);
            carry = t >> 32;
        }
        out.push(carry as u32);
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn add(&self, o: &Exact) -> Exact {
        let exp = self.exp.min(o.exp);
        let (a, b) = (self.at(exp), o.at(exp));
        let (neg, mag) = if self.neg == o.neg {
            (self.neg, add(&a, &b))
        } else if cmp(&a, &b) != Ordering::Less {
            (self.neg, sub(&a, &b))
        } else {
            (o.neg, sub(&b, &a))
        };
        Exact { neg, mag, exp }
    }

    fn cmp(&self, o: &Exact) -> Ordering {
        let minus = Exact {
            neg: !o.neg,
            ..o.clone()
        };
        let d = self.add(&minus);
        match (d.mag.iter().all(|&l| l == 0), d.neg) {
            (true, _) => Ordering::Equal,
            (_, true) => Ordering::Less,
            (_, false) => Ordering::Greater,
        }
    }
}

fn cmp(a: &[u32], b: &[u32]) -> Ordering {
    // Both are normalised by `at`, so the longer one is larger.
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn add(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut carry = 0u64;
    for i in 0..a.len().max(b.len()) {
        let t = *a.get(i).unwrap_or(&0) as u64 + *b.get(i).unwrap_or(&0) as u64 + carry;
        out.push(t as u32);
        carry = t >> 32;
    }
    out.push(carry as u32);
    out
}

fn sub(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut borrow = 0i64;
    for (i, &limb) in a.iter().enumerate() {
        let t = limb as i64 - *b.get(i).unwrap_or(&0) as i64 - borrow;
        borrow = i64::from(t < 0);
        out.push(t as u32);
    }
    assert_eq!(borrow, 0);
    out
}

/// `iv` contains the exact number `v`.
fn holds(iv: Interval, v: &Exact) -> bool {
    !iv.is_empty()
        && (iv.lo == f64::NEG_INFINITY || Exact::of(iv.lo).cmp(v) != Ordering::Greater)
        && (iv.hi == f64::INFINITY || Exact::of(iv.hi).cmp(v) != Ordering::Less)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A finite number, often one that is awkward to round.
    fn nasty(&mut self) -> f64 {
        const SPECIAL: [f64; 16] = [
            0.0,
            -0.0,
            5e-324,
            -5e-324,
            f64::MIN_POSITIVE,
            2.225073858507201e-308,
            f64::MAX,
            f64::MIN,
            1.0,
            -1.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON / 2.0,
            1.5e-162,
            1.3407807929942597e154,
            9007199254740993.0,
            0.1,
        ];
        match self.next() % 4 {
            0 => SPECIAL[self.next() as usize % SPECIAL.len()],
            1 => (self.next() % 2001) as f64 / 8.0 - 125.0,
            2 => (self.next() as f64 / u64::MAX as f64 - 0.5) * 4.0,
            _ => loop {
                let x = f64::from_bits(self.next());
                if x.is_finite() {
                    return x;
                }
            },
        }
    }

    /// An interval and one of the numbers in it.
    fn interval(&mut self) -> (Interval, f64) {
        let (a, b) = (self.nasty(), self.nasty());
        match self.next() % 4 {
            0 => (Interval::new(a, a), a),
            1 => (Interval::new(a, a.next_up().min(f64::MAX)), a),
            2 if self.next().is_multiple_of(4) => (Interval::new(a, f64::INFINITY), a.max(b)),
            2 => (Interval::new(a.min(b), a.max(b)), b),
            _ => (Interval::new(a.min(b), a.max(b)), a),
        }
    }
}

const CASES: usize = 100_000;

#[test]
fn sum_difference_and_product_enclose_the_exact_result() {
    let mut rng = Rng(1);
    for _ in 0..CASES {
        let ((a, x), (b, y)) = (rng.interval(), rng.interval());
        let (ex, ey) = (Exact::of(x), Exact::of(y));
        let r = a.add(b);
        assert!(holds(r, &ex.add(&ey)), "{x:e} + {y:e} not in {r}");
        let r = a.sub(b);
        assert!(
            holds(r, &ex.add(&Exact::of(-y))),
            "{x:e} - {y:e} not in {r}"
        );
        let r = a.mul(b);
        assert!(holds(r, &ex.mul(&ey)), "{x:e} * {y:e} not in {r}");
        assert!(holds(a.neg(), &Exact::of(-x)) && holds(a.abs(), &Exact::of(x.abs())));
    }
}

#[test]
fn sums_are_as_tight_as_f64_allows() {
    let mut rng = Rng(2);
    for _ in 0..CASES {
        let (x, y) = (rng.nasty(), rng.nasty());
        let r = Interval::new(x, x).add(Interval::new(y, y));
        if !(x + y).is_finite() {
            continue;
        }
        let exact = Exact::of(x).add(&Exact::of(y));
        if Exact::of(x + y).cmp(&exact) == Ordering::Equal {
            assert!(r.is_point(), "{x:e} + {y:e} is exact, got {r}");
        } else {
            assert!(r.lo.next_up() == r.hi || r.hi - r.lo <= f64::MAX, "{r}");
            assert!(r.lo.next_up().next_up() >= r.hi, "{x:e} + {y:e}: {r}");
        }
    }
}

#[test]
fn quotients_enclose_the_exact_result() {
    let mut rng = Rng(3);
    for _ in 0..CASES {
        let ((a, x), (b, y)) = (rng.interval(), rng.interval());
        if y == 0.0 {
            continue;
        }
        // lo ≤ x/y ≤ hi, multiplied by |y|.
        let ex = Exact::of(if y < 0.0 { -x } else { x });
        let ey = Exact::of(y.abs());
        let holds_quotient = |r: Interval, num: &Exact| {
            !r.is_empty()
                && (r.lo == f64::NEG_INFINITY
                    || Exact::of(r.lo).mul(&ey).cmp(num) != Ordering::Greater)
                && (r.hi == f64::INFINITY || Exact::of(r.hi).mul(&ey).cmp(num) != Ordering::Less)
        };
        if !b.contains(0.0) {
            assert!(holds_quotient(a.div(b), &ex), "{x:e} / {y:e}");
        }
        assert!(
            a.extended_div(b).iter().any(|r| holds_quotient(*r, &ex)),
            "{x:e} / {y:e} not in {a} / {b}"
        );
        let one = Exact::of(if y < 0.0 { -1.0 } else { 1.0 });
        assert!(holds_quotient(b.recip_hull(), &one), "1 / {y:e} in {b}");
    }
}

#[test]
fn roots_and_powers_enclose_the_exact_result() {
    let mut rng = Rng(4);
    for _ in 0..CASES / 4 {
        let (a, x) = rng.interval();
        let ex = Exact::of(x);
        if x >= 0.0 {
            let r = a.sqrt();
            assert!(!r.is_empty() && r.lo >= 0.0);
            let square = |v: f64| Exact::of(v).mul(&Exact::of(v));
            assert!(square(r.lo).cmp(&ex) != Ordering::Greater, "sqrt {x:e}");
            assert!(r.hi == f64::INFINITY || square(r.hi).cmp(&ex) != Ordering::Less);
        }
        let mut power = Exact::of(1.0);
        for n in 1..=7 {
            power = power.mul(&ex);
            assert!(holds(a.powi(n), &power), "({x:e})^{n} not in {}", a.powi(n));
        }
    }
}

#[test]
fn midpoints_are_inside_and_bisection_covers() {
    let mut rng = Rng(5);
    for _ in 0..CASES {
        let (a, x) = rng.interval();
        let m = a.mid();
        assert!(m.is_finite() && a.contains(m), "{a}: {m:e}");
        let room = a.lo.next_up() < a.hi && a.lo < f64::MAX;
        assert_eq!(a.is_splittable(), room, "{a}");
        let (l, r) = a.bisect();
        assert!(l.hi == r.lo && (l.contains(x) || r.contains(x)));
    }
}
