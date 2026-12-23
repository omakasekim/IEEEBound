//! Text syntax for expressions, for example `(x^2 + y - 11)^2 + exp(-x)`.
//!
//! ```text
//! sum     = product { ("+" | "-") product }
//! product = signed  { ("*" | "/") signed }
//! signed  = ("-" | "+") signed | power
//! power   = atom [ "^" integer ]          -x^2 means -(x^2)
//! atom    = number | "pi" | "e" | variable | function "(" sum ")" | "(" sum ")"
//! ```
//!
//! Functions: `sqrt exp ln sin cos abs`. A literal such as `0.1` stands for the
//! decimal number, not for the nearest `f64`: constants are widened by one ulp
//! on each side during interval evaluation, which covers the conversion error.

use std::fmt;

use crate::{Expr, NodeId};

/// Deepest allowed nesting of parentheses and signs. The parser is recursive,
/// so hostile input must hit this limit before it exhausts the stack.
const MAX_DEPTH: usize = 200;

/// A parsed expression with the names of its variables.
#[derive(Clone, Debug)]
pub struct ParsedExpr {
    pub expr: Expr,
    pub root: NodeId,
    /// `vars[i]` is the name of variable `i`. Names are sorted, numeric
    /// suffixes by value: `x, y, z` and `x1, x2, x10`.
    pub vars: Vec<String>,
}

/// Why a text is not a valid expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// Byte offset into the input.
    pub at: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (at byte {})", self.message, self.at)
    }
}

impl std::error::Error for ParseError {}

#[derive(Clone, Debug, PartialEq)]
enum Token<'a> {
    Number(&'a str),
    Name(&'a str),
    Symbol(char),
    End,
}

fn error<T>(at: usize, message: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError {
        at,
        message: message.into(),
    })
}

fn tokenize(src: &str) -> Result<Vec<(usize, Token<'_>)>, ParseError> {
    let b = src.as_bytes();
    let digits = |mut i: usize| {
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        i
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let start = i;
        match b[i] {
            c if c.is_ascii_whitespace() => i += 1,
            b'0'..=b'9' | b'.' => {
                i = digits(i);
                if i < b.len() && b[i] == b'.' {
                    i = digits(i + 1);
                }
                if i - start == 1 && b[start] == b'.' {
                    return error(start, "a number needs at least one digit");
                }
                if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                    let sign = usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')));
                    let end = digits(i + 1 + sign);
                    if end > i + 1 + sign {
                        i = end;
                    }
                }
                out.push((start, Token::Number(&src[start..i])));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push((start, Token::Name(&src[start..i])));
            }
            c @ (b'+' | b'-' | b'*' | b'/' | b'^' | b'(' | b')') => {
                i += 1;
                out.push((start, Token::Symbol(c as char)));
            }
            _ => {
                let c = src[start..].chars().next().unwrap_or('?');
                return error(start, format!("unexpected character {c:?}"));
            }
        }
    }
    out.push((src.len(), Token::End));
    Ok(out)
}

fn is_function(name: &str) -> bool {
    matches!(name, "sqrt" | "exp" | "ln" | "sin" | "cos" | "abs")
}

fn constant(name: &str) -> Option<f64> {
    match name {
        "pi" => Some(std::f64::consts::PI),
        "e" => Some(std::f64::consts::E),
        _ => None,
    }
}

/// Sort key that orders `x2` before `x10`.
fn natural_key(name: &str) -> (&str, usize, &str) {
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
    let number = name[stem.len()..].trim_start_matches('0');
    (stem, number.len(), number)
}

struct Parser<'a> {
    tokens: Vec<(usize, Token<'a>)>,
    pos: usize,
    depth: usize,
    expr: Expr,
    vars: Vec<&'a str>,
}

impl<'a> Parser<'a> {
    fn at(&self) -> usize {
        self.tokens[self.pos].0
    }

    /// Consume the symbol `c` if it is next.
    fn take(&mut self, c: char) -> bool {
        let hit = self.tokens[self.pos].1 == Token::Symbol(c);
        self.pos += usize::from(hit);
        hit
    }

    fn close(&mut self) -> Result<(), ParseError> {
        if self.take(')') {
            Ok(())
        } else {
            self.unexpected("expected ')'")
        }
    }

    fn unexpected<T>(&self, wanted: &str) -> Result<T, ParseError> {
        let found = match &self.tokens[self.pos].1 {
            Token::Number(s) | Token::Name(s) => format!("'{s}'"),
            Token::Symbol(c) => format!("'{c}'"),
            Token::End => "the end".to_string(),
        };
        error(self.at(), format!("{wanted}, found {found}"))
    }

    fn sum(&mut self) -> Result<NodeId, ParseError> {
        let mut l = self.product()?;
        loop {
            if self.take('+') {
                let r = self.product()?;
                l = self.expr.add(l, r);
            } else if self.take('-') {
                let r = self.product()?;
                l = self.expr.sub(l, r);
            } else {
                return Ok(l);
            }
        }
    }

    fn product(&mut self) -> Result<NodeId, ParseError> {
        let mut l = self.signed()?;
        loop {
            if self.take('*') {
                let r = self.signed()?;
                l = self.expr.mul(l, r);
            } else if self.take('/') {
                let r = self.signed()?;
                l = self.expr.div(l, r);
            } else {
                return Ok(l);
            }
        }
    }

    /// Every recursive path passes through here, so this is where depth counts.
    fn signed(&mut self) -> Result<NodeId, ParseError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return error(self.at(), format!("nested deeper than {MAX_DEPTH} levels"));
        }
        let r = if self.take('-') {
            self.signed().map(|a| self.expr.neg(a))
        } else if self.take('+') {
            self.signed()
        } else {
            self.power()
        };
        self.depth -= 1;
        r
    }

    fn power(&mut self) -> Result<NodeId, ParseError> {
        let base = self.atom()?;
        if !self.take('^') {
            return Ok(base);
        }
        let n = self.exponent()?;
        if self.tokens[self.pos].1 == Token::Symbol('^') {
            return error(self.at(), "chained '^' is ambiguous, add parentheses");
        }
        Ok(self.expr.powi(base, n))
    }

    /// `3`, `-3`, `(3)` or `(-3)`.
    fn exponent(&mut self) -> Result<i32, ParseError> {
        let at = self.at();
        let paren = self.take('(');
        let sign = if self.take('-') { "-" } else { "" };
        let n = match self.tokens[self.pos].1 {
            Token::Number(s) => format!("{sign}{s}").parse::<i32>().ok(),
            _ => None,
        };
        let Some(n) = n else {
            return error(
                at,
                "the exponent must be an integer that fits 32 bits; \
                 write a^b as exp(b*ln(a))",
            );
        };
        self.pos += 1;
        if paren {
            self.close()?;
        }
        Ok(n)
    }

    fn atom(&mut self) -> Result<NodeId, ParseError> {
        let at = self.at();
        match self.tokens[self.pos].1 {
            Token::Number(s) => {
                self.pos += 1;
                match s.parse::<f64>() {
                    Ok(v) if v.is_finite() => Ok(self.expr.constant(v)),
                    _ => error(at, format!("number '{s}' does not fit an f64")),
                }
            }
            Token::Name(name) => {
                self.pos += 1;
                if is_function(name) {
                    if !self.take('(') {
                        return self.unexpected(&format!("expected '(' after '{name}'"));
                    }
                    let a = self.sum()?;
                    self.close()?;
                    return Ok(match name {
                        "sqrt" => self.expr.sqrt(a),
                        "exp" => self.expr.exp(a),
                        "ln" => self.expr.ln(a),
                        "sin" => self.expr.sin(a),
                        "cos" => self.expr.cos(a),
                        _ => self.expr.abs(a),
                    });
                }
                if let Some(c) = constant(name) {
                    return Ok(self.expr.constant(c));
                }
                match self.vars.iter().position(|v| *v == name) {
                    Some(i) => Ok(self.expr.var(i)),
                    None => error(at, format!("unknown name '{name}'")),
                }
            }
            Token::Symbol('(') => {
                self.pos += 1;
                let a = self.sum()?;
                self.close()?;
                Ok(a)
            }
            _ => self.unexpected("expected a number, a name or '('"),
        }
    }
}

/// Parse an expression. Every name that is neither a function nor a constant
/// (`pi`, `e`) is a variable.
pub fn parse(src: &str) -> Result<ParsedExpr, ParseError> {
    let tokens = tokenize(src)?;
    let mut vars: Vec<&str> = Vec::new();
    for (i, (at, t)) in tokens.iter().enumerate() {
        let Token::Name(name) = *t else { continue };
        if is_function(name) || constant(name).is_some() {
            continue;
        }
        if tokens[i + 1].1 == Token::Symbol('(') {
            return error(*at, format!("unknown function '{name}'"));
        }
        vars.push(name);
    }
    vars.sort_unstable_by(|a, b| natural_key(a).cmp(&natural_key(b)).then(a.cmp(b)));
    vars.dedup();
    let mut p = Parser {
        tokens,
        pos: 0,
        depth: 0,
        expr: Expr::new(vars.len()),
        vars,
    };
    let root = p.sum()?;
    if p.tokens[p.pos].1 != Token::End {
        return p.unexpected("expected an operator");
    }
    Ok(ParsedExpr {
        expr: p.expr,
        root,
        vars: p.vars.iter().map(|v| v.to_string()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(src: &str, x: &[f64]) -> f64 {
        let p = parse(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        p.expr.eval_f64(p.root, x)
    }

    #[test]
    fn precedence_and_signs() {
        assert_eq!(value("1 + 2*3 - 4/2", &[]), 5.0);
        assert_eq!(value("8/4/2 - 1 - 1", &[]), -1.0);
        assert_eq!(value("-x^2", &[3.0]), -9.0);
        assert_eq!(value("(-x)^2", &[3.0]), 9.0);
        assert_eq!(value("2*-x", &[3.0]), -6.0);
        assert_eq!(value("x^-2 + x^(-1)", &[2.0]), 0.75);
        assert_eq!(value("1.5e1 + .5 + 2.", &[]), 17.5);
        // An `e` that does not start an exponent is the constant.
        assert_eq!(value("2*e", &[]), 2.0 * std::f64::consts::E);
        assert_eq!(
            value("sqrt(4) + abs(-1) + ln(exp(1)) + cos(0) + sin(0)", &[]),
            5.0
        );
    }

    #[test]
    fn variables_are_sorted_naturally() {
        let p = parse("x10 - y + x2*x1 + x2").unwrap();
        assert_eq!(p.vars, ["x1", "x2", "x10", "y"]);
        assert_eq!(p.expr.eval_f64(p.root, &[2.0, 3.0, 100.0, 7.0]), 102.0);
    }

    #[test]
    fn bad_input_is_rejected_with_a_position() {
        for (src, at) in [
            ("", 0),
            ("1 +", 3),
            ("2x", 1),
            ("(1", 2),
            ("1)", 1),
            (".", 0),
            ("1e999", 0),
            ("x^0.5", 2),
            ("x^y", 2),
            ("x^2^3", 3),
            ("x^99999999999", 2),
            ("tan(x)", 0),
            ("sin x", 4),
            ("x + \u{3c0}", 4),
            ("1..2", 2),
        ] {
            let e = parse(src).expect_err(src);
            assert_eq!(e.at, at, "{src}: {e}");
        }
    }

    #[test]
    fn hostile_nesting_is_an_error_and_length_is_not() {
        for open in ["(", "-", "sin("] {
            assert!(parse(&open.repeat(1_000_000)).is_err());
        }
        let long = vec!["x"; 200_000].join("+");
        assert_eq!(value(&long, &[1.0]), 200_000.0);
    }

    #[test]
    fn literals_mean_the_decimal_number() {
        // 0.1 as an f64 is slightly more than 1/10, so the enclosure has to
        // reach below it.
        let p = parse("0.1").unwrap();
        let iv = p.expr.eval_interval(p.root, &crate::BoxDomain::new(vec![]));
        assert!(iv.lo < 0.1 && iv.hi >= 0.1);
    }
}
