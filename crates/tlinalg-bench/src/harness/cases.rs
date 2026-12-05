//! Case parsing and deterministic fixture selection.

use std::fmt;

/// A requested matrix shape and batch count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Case {
    /// Matrix rows.
    pub m: usize,
    /// Matrix columns.
    pub n: usize,
    /// Number of matrices.
    pub batch: usize,
}

impl Case {
    /// Stable label used in diagnostics.
    pub fn label(self) -> String {
        format!("{}x{}xb{}", self.m, self.n, self.batch)
    }
}

/// All operation families in the harness.
pub const FAMILIES: &[&str] = &[
    "lu_factor",
    "lu_solve_prepared",
    "lu_factor_solve",
    "solve",
    "lu",
    "cholesky",
    "triangular_solve",
    "qr",
    "rank_revealing_qr",
    "svd_thin",
    "svd_full",
    "svd_values",
    "eigh",
    "eigvalsh",
    "eig",
    "eigvals",
    "full_piv_lu",
    "full_piv_lu_solve",
    "householder_factor",
    "householder_apply",
];

/// Parse `N` or `MxN`.
pub fn parse_shape(text: &str) -> Result<(usize, usize), String> {
    let mut parts = text.split('x');
    let m = parts
        .next()
        .ok_or_else(|| format!("invalid shape {text:?}"))?
        .parse::<usize>()
        .map_err(|_| format!("invalid shape {text:?}"))?;
    let n = match parts.next() {
        None => m,
        Some(value) if parts.next().is_none() => value
            .parse()
            .map_err(|_| format!("invalid shape {text:?}"))?,
        _ => return Err(format!("invalid shape {text:?}")),
    };
    if m == 0 || n == 0 {
        return Err("matrix dimensions must be positive".into());
    }
    Ok((m, n))
}

/// Parse a comma-separated positive integer list.
pub fn parse_usizes(text: &str, what: &str) -> Result<Vec<usize>, String> {
    let values: Result<Vec<_>, _> = text.split(',').map(|v| v.parse::<usize>()).collect();
    let values = values.map_err(|_| format!("invalid {what} list {text:?}"))?;
    if values.is_empty() || values.contains(&0) {
        return Err(format!("{what} values must be positive"));
    }
    Ok(values)
}

/// Whether a family accepts this shape.
pub fn applicable(family: &str, c: Case) -> bool {
    match family {
        "cholesky" | "lu_factor" | "lu_solve_prepared" | "lu_factor_solve" | "solve" | "lu"
        | "triangular_solve" | "eigh" | "eigvalsh" | "eig" | "eigvals" | "full_piv_lu_solve" => {
            c.m == c.n
        }
        // The faer `full_piv_lu` takes rectangular `m x n`; `full_piv_lu_solve` rejects it. The
        // LAPACK provider's `tlinalg_blas::full_piv_lu` is square-only: see `vendor_applicable`.
        "full_piv_lu" | "householder_factor" | "householder_apply" | "qr" | "rank_revealing_qr"
        | "svd_thin" | "svd_full" | "svd_values" => true,
        _ => false,
    }
}

/// The note recorded for a vendor cell skipped by [`vendor_applicable`].
pub const VENDOR_SQUARE_ONLY_NOTE: &str = "vendor full_piv_lu is square-only";

/// Whether the vendor (LAPACK) row accepts this shape: [`applicable`], except that
/// `tlinalg_blas::full_piv_lu` is square-only, so a rectangular `full_piv_lu` case is a declared
/// skip for the vendor row while the faer rows still run it.
pub fn vendor_applicable(family: &str, c: Case) -> bool {
    applicable(family, c) && (family != "full_piv_lu" || c.m == c.n)
}

/// The declared-skip note for the vendor row of a case that otherwise applies, or `None` when the
/// vendor row measures it. Pure (independent of whether a vendor library is linked), so the decision
/// is testable in every build.
pub fn vendor_skip_note(family: &str, c: Case) -> Option<&'static str> {
    (applicable(family, c) && !vendor_applicable(family, c)).then_some(VENDOR_SQUARE_ONLY_NOTE)
}

impl fmt::Display for Case {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_piv_lu_accepts_rectangular_but_solve_does_not() {
        let case = |m, n| Case { m, n, batch: 1 };
        for c in [case(48, 32), case(32, 48)] {
            assert!(applicable("full_piv_lu", c));
            assert!(!applicable("full_piv_lu_solve", c));
        }
        let sq = case(32, 32);
        assert!(applicable("full_piv_lu", sq) && applicable("full_piv_lu_solve", sq));
    }

    #[test]
    fn vendor_full_piv_lu_is_square_only() {
        let case = |m, n| Case { m, n, batch: 1 };
        assert!(!vendor_applicable("full_piv_lu", case(48, 32)));
        assert!(!vendor_applicable("full_piv_lu", case(32, 48)));
        assert!(vendor_applicable("full_piv_lu", case(32, 32)));
        // Other families are unchanged.
        assert!(vendor_applicable("qr", case(48, 32)));
        assert!(!vendor_applicable("full_piv_lu_solve", case(48, 32)));
        assert_eq!(
            vendor_skip_note("full_piv_lu", case(48, 32)),
            Some(VENDOR_SQUARE_ONLY_NOTE)
        );
        assert_eq!(vendor_skip_note("full_piv_lu", case(32, 32)), None);
        assert_eq!(vendor_skip_note("qr", case(48, 32)), None);
        // Not applicable at all is a different skip, not a vendor one.
        assert_eq!(vendor_skip_note("full_piv_lu_solve", case(48, 32)), None);
    }
}
