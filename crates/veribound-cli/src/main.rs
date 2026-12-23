//! `veribound` — command-line interface for IEEEBound. See [`USAGE`].

use std::env;
use std::process::ExitCode;

use veribound_expr::{benchmarks, parse, Expr, NodeId};
use veribound_interval::{BoxDomain, Interval};
use veribound_solver::{find_roots_1d, minimize_global, SolverOptions};

const USAGE: &str = "\
usage:
  veribound minimize (--expr <text> --domain <lo,hi,...> | --bench <name>)
                     [--mode <interval|taylor>] [--degree <1..=4>]
                     [--eps <width>] [--max-nodes <count>] [--json]
  veribound roots    (--expr <text> --domain <lo,hi> | --eq <name>)
                     [--eps <width>] [--json]
  veribound --help | --version

  --expr    an expression such as 'x^2 + 3*sin(y)': + - * / ^ (integer
            exponents), sqrt exp ln sin cos abs, pi, e; every other name is a
            variable
  --domain  lo,hi for each variable, in alphabetical order (x2 before x10)
  --bench   himmelblau, rosenbrock, rastrigin or ackley
  --eq      cubic (x^3 - 2x - 5), cosx (cos x - x) or sqrt2 (x^2 - 2)
";

#[derive(Clone, Copy, PartialEq)]
enum Bench {
    Himmelblau,
    Rosenbrock,
    Rastrigin,
    Ackley,
}

impl Bench {
    fn parse(s: &str) -> Option<Bench> {
        match s {
            "himmelblau" => Some(Bench::Himmelblau),
            "rosenbrock" => Some(Bench::Rosenbrock),
            "rastrigin" => Some(Bench::Rastrigin),
            "ackley" => Some(Bench::Ackley),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Bench::Himmelblau => "himmelblau",
            Bench::Rosenbrock => "rosenbrock",
            Bench::Rastrigin => "rastrigin",
            Bench::Ackley => "ackley",
        }
    }
    fn build(self) -> (Expr, NodeId) {
        match self {
            Bench::Himmelblau => benchmarks::himmelblau(),
            Bench::Rosenbrock => benchmarks::rosenbrock(),
            Bench::Rastrigin => benchmarks::rastrigin(),
            Bench::Ackley => benchmarks::ackley(),
        }
    }
    fn default_domain(self) -> BoxDomain {
        match self {
            Bench::Himmelblau => {
                BoxDomain::new(vec![Interval::new(-5.0, 5.0), Interval::new(-5.0, 5.0)])
            }
            Bench::Rosenbrock => {
                BoxDomain::new(vec![Interval::new(-2.0, 2.0), Interval::new(-2.0, 2.0)])
            }
            Bench::Rastrigin => {
                BoxDomain::new(vec![Interval::new(-5.12, 5.12), Interval::new(-5.12, 5.12)])
            }
            Bench::Ackley => {
                BoxDomain::new(vec![Interval::new(-5.0, 5.0), Interval::new(-5.0, 5.0)])
            }
        }
    }
}

/// Built-in equations: text and default search interval.
fn equation(name: &str) -> Option<(&'static str, Interval)> {
    match name {
        "cubic" => Some(("x^3 - 2*x - 5", Interval::new(0.0, 4.0))),
        "cosx" => Some(("cos(x) - x", Interval::new(-2.0, 2.0))),
        "sqrt2" => Some(("x^2 - 2", Interval::new(0.0, 2.0))),
        _ => None,
    }
}

/// The parsed command line of one subcommand.
struct Flags<'a> {
    json: bool,
    values: Vec<(&'a str, &'a str)>,
}

impl<'a> Flags<'a> {
    /// Accept only the flags in `known` (each takes a value) and `--json`. A
    /// misspelt flag must not silently leave the default in force.
    fn parse(args: &'a [String], known: &[&str]) -> Result<Flags<'a>, String> {
        let mut flags = Flags {
            json: false,
            values: Vec::new(),
        };
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            if flag == "--json" {
                flags.json = true;
            } else if !known.contains(&flag.as_str()) {
                return Err(format!("unknown argument '{flag}'"));
            } else if flags.get(flag).is_some() {
                return Err(format!("{flag} is given twice"));
            } else {
                let value = it.next().ok_or(format!("{flag} needs a value"))?;
                flags.values.push((flag, value));
            }
        }
        Ok(flags)
    }

    fn get(&self, flag: &str) -> Option<&'a str> {
        self.values
            .iter()
            .find(|(f, _)| *f == flag)
            .map(|&(_, v)| v)
    }
}

/// JSON has no infinity: an unbounded value becomes `null`. 17 decimals are
/// enough to read back exactly the same `f64`.
fn json_number(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.17e}")
    } else {
        "null".to_string()
    }
}

fn json_interval(x: Interval) -> String {
    format!("[{},{}]", json_number(x.lo), json_number(x.hi))
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Parse `lo0,hi0,lo1,hi1,...` into a box with exactly `n_vars` dimensions.
/// Every token must be a number (no NaN) and every pair must satisfy
/// `lo ≤ hi`; anything else is rejected instead of being silently dropped.
fn parse_domain(s: &str, n_vars: usize) -> Result<BoxDomain, String> {
    let mut vals = Vec::new();
    for tok in s.split(',') {
        let v: f64 = tok
            .trim()
            .parse()
            .map_err(|_| format!("bad --domain value '{}'", tok.trim()))?;
        if v.is_nan() {
            return Err("--domain values must not be NaN".into());
        }
        // "1e999" parses as infinity; only an explicit "inf" may mean that.
        if v.is_infinite() && tok.contains(|c: char| c.is_ascii_digit()) {
            return Err(format!("--domain value '{}' does not fit f64", tok.trim()));
        }
        vals.push(v);
    }
    if vals.len() != 2 * n_vars {
        return Err(format!(
            "--domain needs {} values (lo,hi for each of {} variables), got {}",
            2 * n_vars,
            n_vars,
            vals.len()
        ));
    }
    let mut dims = Vec::with_capacity(n_vars);
    for (i, c) in vals.chunks(2).enumerate() {
        if c[0] > c[1] {
            return Err(format!(
                "--domain dimension {i}: lower bound {} > upper bound {}",
                c[0], c[1]
            ));
        }
        if c[0] == c[1] && c[0].is_infinite() {
            return Err(format!("--domain dimension {i} contains no real number"));
        }
        dims.push(Interval::new(c[0], c[1]));
    }
    Ok(BoxDomain::new(dims))
}

/// Parse an optional `--eps` value; it must be a positive, finite number.
fn parse_eps(flags: &Flags, default: f64) -> Result<f64, String> {
    match flags.get("--eps") {
        None => Ok(default),
        Some(s) => match s.parse::<f64>() {
            Ok(v) if v > 0.0 && v.is_finite() => Ok(v),
            _ => Err(format!("--eps must be a positive number, got '{s}'")),
        },
    }
}

/// `name = value` for every variable of a leaf box.
fn describe(vars: &[String], b: &BoxDomain) -> String {
    let parts: Vec<String> = vars
        .iter()
        .zip(b.iter())
        .map(|(v, iv)| format!("{v} in {iv}"))
        .collect();
    parts.join(", ")
}

fn cmd_minimize(args: &[String]) -> Result<String, String> {
    let flags = Flags::parse(
        args,
        &[
            "--bench",
            "--expr",
            "--mode",
            "--degree",
            "--eps",
            "--domain",
            "--max-nodes",
        ],
    )?;
    let eps = parse_eps(&flags, 1e-3)?;
    let use_taylor = match flags.get("--mode") {
        Some("taylor") => true,
        Some("interval") | None => false,
        _ => return Err("--mode must be interval or taylor".into()),
    };
    let degree: usize = match flags.get("--degree") {
        None => 2,
        Some(s) => match s.parse::<usize>() {
            Ok(d) if (1..=4).contains(&d) => d,
            _ => return Err(format!("--degree must be an integer in 1..=4, got '{s}'")),
        },
    };
    let max_nodes = match flags.get("--max-nodes") {
        None => SolverOptions::default().max_nodes,
        Some(s) => match s.parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => return Err(format!("--max-nodes must be a positive integer, got '{s}'")),
        },
    };
    let (label, name, expr, root, vars, default) = match (flags.get("--bench"), flags.get("--expr"))
    {
        (Some(s), None) => {
            let bench = Bench::parse(s).ok_or(format!("unknown --bench '{s}'"))?;
            let (expr, root) = bench.build();
            let vars = vec!["x".to_string(), "y".to_string()];
            let domain = bench.default_domain();
            ("bench", bench.name(), expr, root, vars, Some(domain))
        }
        (None, Some(s)) => {
            let p = parse(s).map_err(|e| format!("--expr: {e}"))?;
            ("expr", s, p.expr, p.root, p.vars, None)
        }
        _ => return Err("give either --bench or --expr".into()),
    };
    let domain = match (flags.get("--domain"), default) {
        (Some(s), _) => parse_domain(s, expr.n_vars())?,
        (None, Some(d)) => d,
        (None, None) if vars.is_empty() => BoxDomain::new(Vec::new()),
        (None, None) => return Err("--expr needs a --domain".into()),
    };
    let opts = SolverOptions {
        eps,
        max_nodes,
        use_taylor,
        taylor_degree: degree,
    };
    let r = minimize_global(&expr, root, &domain, &opts);

    if flags.json {
        return Ok(format!(
            "{{\"{label}\":{},\"mode\":\"{}\",\"degree\":{degree},\"eps\":{eps},\"best_lower\":{},\"best_upper\":{},\"node_count\":{},\"complete\":{},\"leaves\":{}}}\n",
            json_string(name),
            r.mode,
            json_number(r.best_lower),
            json_number(r.best_upper),
            r.node_count,
            r.complete,
            r.leaves.len()
        ));
    }
    let mode = if use_taylor {
        format!("taylor (order {degree})")
    } else {
        "interval".to_string()
    };
    let mut out = format!(
        "{label:<10} = {name}\nmode       = {mode}\neps        = {eps}\n\
         domain     = {}\nnode count = {}\nleaves     = {}\n",
        describe(&vars, &domain),
        r.node_count,
        r.leaves.len()
    );
    if r.best_lower == f64::INFINITY {
        out.push_str("minimum    : the expression is undefined on the whole domain\n");
        return Ok(out);
    }
    // All digits: rounding a certified bound for display could move it to the
    // wrong side of the minimum.
    out.push_str(&format!(
        "minimum in [{:.17e}, {:.17e}]\nbracket width = {:.3e}\n",
        r.best_lower,
        r.best_upper,
        r.bracket_width()
    ));
    if r.best_upper == f64::INFINITY {
        out.push_str("note: no point was proven to be in the domain of the expression\n");
    }
    if !r.complete {
        out.push_str(&format!(
            "note: stopped after {max_nodes} nodes; the bracket holds, the leaves are incomplete\n"
        ));
    }
    for (i, b) in r.leaves.iter().take(8).enumerate() {
        out.push_str(&format!("  leaf {i}: {}\n", describe(&vars, b)));
    }
    if r.leaves.len() > 8 {
        out.push_str(&format!("  ... and {} more\n", r.leaves.len() - 8));
    }
    Ok(out)
}

fn cmd_roots(args: &[String]) -> Result<String, String> {
    let flags = Flags::parse(args, &["--eq", "--expr", "--eps", "--domain"])?;
    let eps = parse_eps(&flags, 1e-9)?;
    let (label, name, text, default) = match (flags.get("--eq"), flags.get("--expr")) {
        (Some(s), None) => {
            let (text, domain) = equation(s).ok_or(format!("unknown equation '{s}'"))?;
            ("eq", s, text, Some(domain))
        }
        (None, Some(s)) => ("expr", s, s, None),
        _ => return Err("give either --eq or --expr".into()),
    };
    let p = parse(text).map_err(|e| format!("--expr: {e}"))?;
    if p.vars.len() != 1 {
        return Err(format!(
            "roots needs exactly one variable, '{text}' has {}",
            p.vars.len()
        ));
    }
    let domain = match (flags.get("--domain"), default) {
        (Some(s), _) => parse_domain(s, 1)?.get(0),
        (None, Some(d)) => d,
        (None, None) => return Err("--expr needs a --domain".into()),
    };
    let roots = find_roots_1d(&p.expr, p.root, domain, eps);
    let verified = roots.iter().filter(|r| r.verified).count();

    if flags.json {
        let list = |verified: bool| {
            let v: Vec<String> = roots
                .iter()
                .filter(|r| r.verified == verified)
                .map(|r| json_interval(r.interval))
                .collect();
            v.join(",")
        };
        return Ok(format!(
            "{{\"{label}\":{},\"eps\":{eps},\"roots\":[{}],\"candidates\":[{}]}}\n",
            json_string(name),
            list(true),
            list(false)
        ));
    }
    let mut out = format!(
        "equation   : {text} = 0\neps        = {eps}\ndomain     = {domain}\n\
         roots      = {verified} verified, {} unverified candidates\n",
        roots.len() - verified
    );
    for r in &roots {
        let kind = if r.verified {
            "exactly one root in"
        } else {
            "possible roots in  "
        };
        out.push_str(&format!("  {kind} {}\n", r.interval));
    }
    Ok(out)
}

fn main() -> ExitCode {
    let args: Vec<String> = match env::args_os().map(|a| a.into_string()).collect() {
        Ok(v) => v,
        Err(a) => {
            eprintln!("error: argument {a:?} is not valid UTF-8");
            return ExitCode::FAILURE;
        }
    };
    let result = match args.get(1).map(String::as_str) {
        Some("minimize") => cmd_minimize(&args[2..]),
        Some("roots") => cmd_roots(&args[2..]),
        Some("--help" | "-h" | "help") => Ok(USAGE.to_string()),
        Some("--version" | "-V") => Ok(format!("veribound {}\n", env!("CARGO_PKG_VERSION"))),
        Some(other) => Err(format!("unknown command '{other}'")),
        None => Err("no command given".to_string()),
    };
    match result {
        Ok(text) => {
            // A closed pipe (`veribound ... | head`) is not an error.
            use std::io::Write;
            match std::io::stdout().write_all(text.as_bytes()) {
                Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
                _ => ExitCode::SUCCESS,
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            eprint!("{USAGE}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parse_domain_accepts_well_formed_box() {
        let b = parse_domain("-1, 1,0,2.5", 2).unwrap();
        assert_eq!(b.dim(), 2);
        assert_eq!(b.get(0), Interval::new(-1.0, 1.0));
        assert_eq!(b.get(1), Interval::new(0.0, 2.5));
    }

    #[test]
    fn parse_domain_rejects_wrong_dimension() {
        // Previously accepted and then panicked with an out-of-bounds index
        // when the 2-D benchmark read variable 1.
        assert!(parse_domain("-1,1", 2).is_err());
        assert!(parse_domain("-1,1,0,1,0,1", 2).is_err());
    }

    #[test]
    fn parse_domain_rejects_junk_tokens_instead_of_dropping_them() {
        // "1,2,x,y" used to become the 1-D box [1, 2].
        assert!(parse_domain("1,2,x,y", 2).is_err());
        assert!(parse_domain("1,2,NaN,3", 2).is_err());
    }

    #[test]
    fn parse_domain_rejects_reversed_bounds() {
        // A reversed pair is the empty interval and used to print a bogus
        // "minimum ∈ [-inf, -inf]".
        assert!(parse_domain("2,1,0,1", 2).is_err());
    }

    #[test]
    fn minimize_rejects_bad_numeric_flags() {
        let base = ["--bench", "himmelblau"];
        for extra in [
            ["--eps", "abc"],
            ["--eps", "0"],
            ["--eps", "-1e-3"],
            ["--degree", "7"],
            ["--degree", "two"],
            ["--domain", "-1,1"],
            ["--domain", "inf,inf,0,1"],
            ["--domain", "0,1e999,0,1"],
            ["--eps", "inf"],
            ["--max-nodes", "0"],
            ["--bench", "ackley"],
            ["--expr", "x"],
            // A typo used to be ignored and the default used.
            ["--esp", "1e-6"],
        ] {
            let a = args(&[base[0], base[1], extra[0], extra[1]]);
            assert!(cmd_minimize(&a).is_err(), "{extra:?} should be rejected");
        }
    }

    #[test]
    fn json_output_has_no_infinities() {
        // The upper bound overflows here; `inf` is not JSON.
        let a = args(&[
            "--bench",
            "himmelblau",
            "--domain",
            "1e200,1e201,0,1",
            "--json",
        ]);
        let out = cmd_minimize(&a).unwrap();
        assert!(
            out.contains("\"best_upper\":null") && !out.contains("inf"),
            "{out}"
        );
        assert_eq!(json_string("a\"\\\n"), "\"a\\\"\\\\\\u000a\"");
    }

    #[test]
    fn user_expressions() {
        let out = cmd_minimize(&args(&[
            "--expr",
            "(b-1)^2 + (a+2)^2 + 3",
            "--domain",
            "-5,5,0,4",
            "--eps",
            "1e-4",
        ]))
        .unwrap();
        assert!(
            out.contains("a in [-5") && out.contains("minimum in ["),
            "{out}"
        );
        let out = cmd_minimize(&args(&["--expr", "sqrt(-1-x*x)", "--domain", "-5,5"])).unwrap();
        assert!(out.contains("undefined on the whole domain"), "{out}");
        assert!(cmd_minimize(&args(&["--expr", "x +", "--domain", "0,1"])).is_err());
        assert!(cmd_minimize(&args(&["--expr", "x"])).is_err());
        let a = ["--expr", "x^3 - x", "--domain", "-2,2"];
        assert!(cmd_roots(&args(&a))
            .unwrap()
            .contains("3 verified, 0 unverified"));
        assert!(cmd_roots(&args(&["--expr", "x*y", "--domain", "0,1"])).is_err());
    }

    #[test]
    fn roots_rejects_bad_eps() {
        assert!(cmd_roots(&args(&["--eq", "cubic", "--eps", "nope"])).is_err());
    }
}
