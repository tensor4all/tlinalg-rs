//! One module per vendor, each behind its own Cargo feature. Features are additive: enabling one
//! never removes or changes another, and nothing here selects a vendor with `cfg(not(feature))`.

#[cfg(feature = "cuda")]
pub mod cuda;
