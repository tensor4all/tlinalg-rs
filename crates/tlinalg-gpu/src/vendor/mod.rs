//! One module per vendor, each behind its own Cargo feature, over one shared loader.
//!
//! Features are additive: enabling one never removes or changes another, and nothing here selects a
//! vendor with `cfg(not(feature))`. The crate does not choose between vendors either: each vendor
//! module answers [`Availability`] for itself (`cuda::probe`, `rocm::probe`), touching only its own
//! libraries, and the host decides what to do with the answers.
//!
//! The shared seam is [`loader`] (when any vendor feature is on): how a library is found, opened and
//! reported. `cuda` and `rocm` both call it; neither carries its own copy.

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub mod loader;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "rocm")]
pub mod rocm;

/// What a vendor module's `probe` found on this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Availability {
    /// The vendor's libraries load (and, where the module can tell, a device is present).
    Available {
        /// What was found.
        detail: String,
    },
    /// The vendor's feature is built but the machine cannot run it.
    Unavailable {
        /// Why, naming the library or the device count.
        reason: String,
    },
}

impl Availability {
    /// Whether the vendor can be used.
    #[must_use]
    pub fn is_available(&self) -> bool {
        matches!(self, Availability::Available { .. })
    }
}
