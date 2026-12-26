//! # Z₃ Lattice Gauge Theory
//!
//! Implementation of a Z₃ gauge field on a 2D square lattice using the Wilson action.
//!
//! ## Key Concepts
//!
//! - **Link variables** `U_μ(x) ∈ {1, ω, ω²}` where `ω = exp(2πi/3)`
//! - **Plaquette action**: `S = -β × Σ Re(U_p)`
//! - **Monte Carlo**: Metropolis algorithm with local link updates
//! - **Exact results** for the periodic lattice, to check the sampler against

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Largest number of sites in a lattice.
pub const MAX_SITES: usize = 1 << 20;
/// Largest number of sweeps in one run.
pub const MAX_SWEEPS: usize = 10_000_000;
/// Largest number of measurements one run records.
pub const MAX_RECORDS: usize = 1_000_000;

/// Input that cannot be simulated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaugeError {
    /// A side is 0, or there are more than [`MAX_SITES`] sites.
    BadSize,
    /// β is not finite, or an interval or measurement count is 0.
    BadConfig,
    /// More than [`MAX_SWEEPS`] sweeps or [`MAX_RECORDS`] measurements.
    TooLong,
}

impl std::fmt::Display for GaugeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::BadSize => "unusable lattice size",
            Self::BadConfig => "unusable simulation settings",
            Self::TooLong => "the run is too long",
        })
    }
}

impl std::error::Error for GaugeError {}

use rand::{Rng, SeedableRng};

// ---------------------------------------------------------------------------
// Ternary field element: Z₃ = {0, 1, 2} representing {1, ω, ω²}
// ---------------------------------------------------------------------------

/// An element of Z₃, stored as an exponent of ω = exp(2πi/3).
///
/// Value 0 → ω⁰ = 1, 1 → ω¹, 2 → ω².
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Z3(u8);

impl Z3 {
    /// Identity element (ω⁰ = 1).
    pub const ONE: Z3 = Z3(0);
    /// ω = exp(2πi/3).
    pub const OMEGA: Z3 = Z3(1);
    /// ω² = exp(4πi/3).
    pub const OMEGA2: Z3 = Z3(2);

    /// All three elements of Z₃.
    pub const ALL: [Z3; 3] = [Z3::ONE, Z3::OMEGA, Z3::OMEGA2];

    /// Create from an exponent (wraps mod 3).
    pub fn new(k: u8) -> Self {
        Z3(k % 3)
    }

    /// The raw exponent in {0, 1, 2}.
    pub fn exp(self) -> u8 {
        self.0
    }

    /// Multiplication in Z₃ (add exponents mod 3).
    pub fn mul(self, other: Z3) -> Z3 {
        Z3((self.0 + other.0) % 3)
    }

    /// Inverse element: `self * self.inv() = ONE`.
    pub fn inv(self) -> Z3 {
        Z3((3 - self.0) % 3)
    }

    /// Real part of ω^k = cos(2πk/3).
    pub fn re(self) -> f64 {
        match self.0 {
            0 => 1.0,
            1 => -0.5,
            2 => -0.5,
            _ => unreachable!(),
        }
    }

    /// Imaginary part of ω^k = sin(2πk/3).
    pub fn im(self) -> f64 {
        match self.0 {
            0 => 0.0,
            1 => SQRT3_OVER_2,
            2 => -SQRT3_OVER_2,
            _ => unreachable!(),
        }
    }

    /// Complex value as (re, im).
    pub fn to_complex(self) -> (f64, f64) {
        (self.re(), self.im())
    }

    /// Random Z₃ element.
    pub fn random<R: Rng>(rng: &mut R) -> Self {
        Z3(rng.gen_range(0..3))
    }

    /// Power: ω^(k·n) mod 3.
    pub fn pow(self, n: u8) -> Z3 {
        Z3((self.0 * (n % 3)) % 3)
    }
}

/// sqrt(3)/2, precomputed.
const SQRT3_OVER_2: f64 = 0.8660254037844386;

impl std::ops::Mul for Z3 {
    type Output = Z3;
    fn mul(self, rhs: Z3) -> Z3 {
        self.mul(rhs)
    }
}

impl std::ops::MulAssign for Z3 {
    fn mul_assign(&mut self, rhs: Z3) {
        *self = self.mul(rhs);
    }
}

// ---------------------------------------------------------------------------
// 2D Lattice
// ---------------------------------------------------------------------------

/// A 2D square lattice with periodic boundary conditions.
///
/// Links are indexed by `(x, y, μ)` where μ ∈ {0, 1} (x-direction, y-direction).
/// Link variable `U_μ(x, y)` lives on the edge from site `(x,y)` in direction μ.
#[derive(Clone, Debug)]
pub struct Lattice {
    /// Lattice extents (Lx, Ly).
    size: (usize, usize),
    /// Link variables, indexed as `links[y * Lx * 2 + x * 2 + μ]`.
    /// For site (x,y), direction μ: the link U_μ(x,y).
    links: Vec<Z3>,
}

impl Lattice {
    /// Create a new Lx × Ly lattice with all links set to identity (cold start).
    pub fn new(lx: usize, ly: usize) -> Result<Self, GaugeError> {
        match lx.checked_mul(ly) {
            Some(n @ 1..=MAX_SITES) => Ok(Lattice {
                size: (lx, ly),
                links: vec![Z3::ONE; n * 2],
            }),
            _ => Err(GaugeError::BadSize),
        }
    }

    /// Create a lattice with random link variables (hot start).
    pub fn hot<R: Rng>(lx: usize, ly: usize, rng: &mut R) -> Result<Self, GaugeError> {
        let mut lattice = Self::new(lx, ly)?;
        lattice.links.fill_with(|| Z3::random(rng));
        Ok(lattice)
    }

    /// Lattice dimensions.
    pub fn size(&self) -> (usize, usize) {
        self.size
    }

    /// Total number of sites.
    pub fn n_sites(&self) -> usize {
        self.size.0 * self.size.1
    }

    /// Total number of links.
    pub fn n_links(&self) -> usize {
        self.links.len()
    }

    /// Total number of plaquettes (oriented).
    pub fn n_plaquettes(&self) -> usize {
        self.size.0 * self.size.1
    }

    /// Flat index for link (x, y, μ); μ must be 0 or 1.
    #[inline]
    fn link_idx(&self, x: usize, y: usize, mu: usize) -> usize {
        let (lx, ly) = self.size;
        ((y % ly) * lx + x % lx) * 2 + mu
    }

    /// Link variable U_μ(x, y), with periodic x and y. `None` unless μ is 0 or 1.
    pub fn get_link(&self, x: usize, y: usize, mu: usize) -> Option<Z3> {
        (mu < 2).then(|| self.link(x, y, mu))
    }

    fn link(&self, x: usize, y: usize, mu: usize) -> Z3 {
        self.links[self.link_idx(x, y, mu)]
    }

    /// Set link variable U_μ(x, y). Returns `false`, changing nothing, unless
    /// μ is 0 or 1.
    #[must_use]
    pub fn set_link(&mut self, x: usize, y: usize, mu: usize, val: Z3) -> bool {
        if mu < 2 {
            let idx = self.link_idx(x, y, mu);
            self.links[idx] = val;
        }
        mu < 2
    }

    /// Compute the plaquette variable U_p at site (x, y).
    ///
    /// Plaquette orientation: go μ=0 (x), then ν=1 (y), back μ=0†, back ν=1†.
    ///
    /// ```text
    ///   (x,y+1)---U_0(x,y+1)--->(x+1,y+1)
    ///      ^                        |
    ///   U_1(x,y)                U_1(x+1,y)†
    ///      |                        v
    ///    (x,y)----U_0(x,y)---->(x+1,y)
    /// ```
    ///
    /// U_p = U_0(x,y) · U_1(x+1,y) · U_0(x,y+1)† · U_1(x,y)†
    pub fn plaquette(&self, x: usize, y: usize) -> Z3 {
        let (x, y) = (x % self.size.0, y % self.size.1);
        let u0 = self.link(x, y, 0); // U_0(x,y)
        let u1_fwd = self.link(x + 1, y, 1); // U_1(x+1,y)
        let u0_up_inv = self.link(x, y + 1, 0).inv(); // U_0(x,y+1)†
        let u1_inv = self.link(x, y, 1).inv(); // U_1(x,y)†
        u0 * u1_fwd * u0_up_inv * u1_inv
    }

    /// Wilson action: S = -β × Σ_p Re(Tr(U_p)).
    ///
    /// In Z₃, Tr(U_p) is just the scalar complex value since it's a 1×1 matrix.
    /// Re(ω^k) = 1 for k=0, -1/2 for k=1,2.
    ///
    /// Returns the total action as a floating-point value.
    pub fn action(&self, beta: f64) -> f64 {
        let (lx, ly) = self.size;
        let mut s = 0.0;
        for y in 0..ly {
            for x in 0..lx {
                let up = self.plaquette(x, y);
                // S_p = -β * Re(Tr(U_p)) = -β * Re(ω^k)
                s -= beta * up.re();
            }
        }
        s
    }

    // -----------------------------------------------------------------------
    // Divergence of the link exponents
    // -----------------------------------------------------------------------

    /// Outgoing minus incoming link exponents at site (x, y), mod 3.
    ///
    /// This depends on the choice of gauge. Its sum over all sites is 0 mod 3
    /// for every configuration, because each link leaves one site and enters
    /// another; it therefore tests nothing about a simulation.
    pub fn ternary_divergence(&self, x: usize, y: usize) -> u8 {
        let (lx, ly) = self.size;
        let (x, y) = (x % lx, y % ly);
        let out = self.link(x, y, 0).exp() as i32 + self.link(x, y, 1).exp() as i32;
        let into = self.link(x + lx - 1, y, 0).exp() as i32
            + self.link(x, y + ly - 1, 1).exp() as i32;
        (out - into).rem_euclid(3) as u8
    }

    /// Count sites by ternary charge type.
    ///
    /// Returns `(neutral, gamma, eta)` counts where:
    /// - neutral (0): no net ternary charge
    /// - gamma (1): γ-type charge
    /// - eta (2): η-type charge
    pub fn charge_histogram(&self) -> (usize, usize, usize) {
        let (lx, ly) = self.size;
        let mut counts = [0usize; 3];
        for y in 0..ly {
            for x in 0..lx {
                counts[self.ternary_divergence(x, y) as usize] += 1;
            }
        }
        (counts[0], counts[1], counts[2])
    }

    // -----------------------------------------------------------------------
    // Observables
    // -----------------------------------------------------------------------

    /// Average plaquette value: `<Re(U_p)>`.
    ///
    /// In Z₃, this is the mean of cos(2π·k/3) over all plaquettes.
    /// For β → ∞ (ordered), this approaches 1.
    /// For β → 0 (disordered), this approaches 0.
    pub fn average_plaquette(&self) -> f64 {
        let (lx, ly) = self.size;
        let n = (lx * ly) as f64;
        let mut sum = 0.0;
        for y in 0..ly {
            for x in 0..lx {
                sum += self.plaquette(x, y).re();
            }
        }
        sum / n
    }

    /// Wilson loop W(R, T): product of link variables around an R×T rectangle.
    ///
    /// Returns the Z₃ value of the loop (ω^k), and its real part.
    /// The real part gives the expectation value contribution.
    ///
    /// Starting at (x, y), go R steps in x, T steps in y, back R in x, back T in y.
    pub fn wilson_loop(&self, x: usize, y: usize, r: usize, t: usize) -> Option<(Z3, f64)> {
        if r > self.size.0 || t > self.size.1 {
            return None;
        }
        let (x, y) = (x % self.size.0, y % self.size.1);
        let mut product = Z3::ONE;

        // Forward in x (R steps)
        for i in 0..r {
            product = product * self.link(x + i, y, 0);
        }
        // Forward in y (T steps)
        for j in 0..t {
            product = product * self.link(x + r, y + j, 1);
        }
        // Backward in x (R steps)
        for i in (0..r).rev() {
            product = product * self.link(x + i, y + t, 0).inv();
        }
        // Backward in y (T steps)
        for j in (0..t).rev() {
            product = product * self.link(x, y + j, 1).inv();
        }

        let re = product.re();
        Some((product, re))
    }

    /// Average Wilson loop of size R×T over all starting positions.
    pub fn average_wilson_loop(&self, r: usize, t: usize) -> Option<f64> {
        let (lx, ly) = self.size;
        let mut sum = 0.0;
        for y in 0..ly {
            for x in 0..lx {
                sum += self.wilson_loop(x, y, r, t)?.1;
            }
        }
        Some(sum / (lx * ly) as f64)
    }
}

// ---------------------------------------------------------------------------
// Monte Carlo: Metropolis algorithm
// ---------------------------------------------------------------------------

/// Configuration for the Metropolis Monte Carlo simulation.
#[derive(Debug, Clone)]
pub struct McConfig {
    /// Inverse coupling β.
    pub beta: f64,
    /// Number of thermalization sweeps (discarded).
    pub thermalization: usize,
    /// Number of measurement sweeps.
    pub measurements: usize,
    /// Interval between measurements (in sweeps).
    pub measure_interval: usize,
    /// Seed for reproducibility (optional).
    pub seed: Option<u64>,
}

impl Default for McConfig {
    fn default() -> Self {
        McConfig {
            beta: 2.0,
            thermalization: 500,
            measurements: 1000,
            measure_interval: 5,
            seed: None,
        }
    }
}

/// Results from a Monte Carlo simulation.
#[derive(Debug, Clone)]
pub struct McResult {
    /// Configuration used.
    pub config: McConfig,
    /// Lattice dimensions.
    pub lattice_size: (usize, usize),
    /// Average plaquette measurements.
    pub plaquette_history: Vec<f64>,
    /// Mean of the plaquette history.
    pub mean_plaquette: f64,
    /// Sample variance of the history; `None` with fewer than two values.
    /// Successive values are correlated, so this is not the error of the mean.
    pub var_plaquette: Option<f64>,
    /// Wilson loop measurements: (R, T) -> history of values.
    pub wilson_loops: Vec<((usize, usize), Vec<f64>)>,
    /// Acceptance rate.
    pub acceptance_rate: f64,
}

impl McResult {
    /// Compute the mean of a slice of f64.
    fn mean(data: &[f64]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }
        data.iter().sum::<f64>() / data.len() as f64
    }

    /// Compute the variance of a slice of f64.
    fn variance(data: &[f64]) -> Option<f64> {
        if data.len() < 2 {
            return None;
        }
        let m = Self::mean(data);
        let n = data.len() as f64;
        Some(data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0))
    }

    /// Mean Wilson loop for a given (R, T).
    pub fn mean_wilson_loop(&self, r: usize, t: usize) -> Option<f64> {
        self.wilson_loops
            .iter()
            .find(|((rr, tt), _)| *rr == r && *tt == t)
            .map(|(_, hist)| Self::mean(hist))
    }
}

/// Run a Monte Carlo simulation of Z₃ lattice gauge theory.
///
/// ## Algorithm
///
/// 1. **Propose**: Pick a random link and multiply by ω or ω²
/// 2. **Accept**: With probability min(1, exp(-ΔS)) where ΔS is the change in action
/// 3. **Measure**: Record observables every `measure_interval` sweeps
///
/// A "sweep" makes as many proposals as there are links, each on a link picked
/// at random (with replacement).
pub fn run_monte_carlo(lattice: &mut Lattice, config: McConfig) -> Result<McResult, GaugeError> {
    if !config.beta.is_finite() || config.measure_interval == 0 || config.measurements == 0 {
        return Err(GaugeError::BadConfig);
    }
    let sweeps = config.thermalization.checked_add(config.measurements);
    if sweeps.is_none_or(|n| n > MAX_SWEEPS)
        || config.measurements.div_ceil(config.measure_interval) > MAX_RECORDS
    {
        return Err(GaugeError::TooLong);
    }
    let mut rng = match config.seed {
        Some(s) => rand::rngs::StdRng::seed_from_u64(s),
        None => rand::rngs::StdRng::from_entropy(),
    };

    let (lx, ly) = lattice.size();
    let n_links = lattice.n_links();
    let total_links_visited = (config.thermalization + config.measurements) * n_links;
    let mut accepted: usize = 0;

    let mut plaquette_history = Vec::new();
    let mut wilson_loops: Vec<((usize, usize), Vec<f64>)> = {
        // Measure Wilson loops up to half the lattice size
        let max_r = (lx / 2).min(4);
        let max_t = (ly / 2).min(4);
        let mut wl = Vec::new();
        for r in 1..=max_r {
            for t in 1..=max_t {
                wl.push(((r, t), Vec::new()));
            }
        }
        wl
    };

    let total_sweeps = config.thermalization + config.measurements;
    for sweep in 0..total_sweeps {
        // One sweep: visit each link once
        for _ in 0..n_links {
            // Pick random link
            let x = rng.gen_range(0..lx);
            let y = rng.gen_range(0..ly);
            let mu = rng.gen_range(0..2);

            // Current link and plaquettes it participates in
            let old_link = lattice.link(x, y, mu);

            let idx = lattice.link_idx(x, y, mu);

            // Propose change: multiply by ω or ω²
            let delta = if rng.gen_bool(0.5) { Z3::OMEGA } else { Z3::OMEGA2 };
            let new_link = old_link * delta;

            // Compute ΔS: the link participates in 2 plaquettes (in 2D)
            // Plaquette 1: with the site at (x,y)
            // Plaquette 2: with the site behind the link
            let old_p1 = lattice.neighbour(x, y, mu, true);
            let old_p2 = lattice.neighbour(x, y, mu, false);

            // Temporarily update the link
            lattice.links[idx] = new_link;

            let new_p1 = lattice.neighbour(x, y, mu, true);
            let new_p2 = lattice.neighbour(x, y, mu, false);

            // ΔS = -β × (Re(new_p1) + Re(new_p2) - Re(old_p1) - Re(old_p2))
            let delta_s = -config.beta
                * (new_p1.re() + new_p2.re() - old_p1.re() - old_p2.re());

            // Metropolis accept/reject
            if delta_s <= 0.0 || rng.gen_bool((-delta_s).exp()) {
                // Accept
                accepted += 1;
            } else {
                // Reject: restore old link
                lattice.links[idx] = old_link;
            }
        }

        // Measurements (after thermalization)
        if sweep >= config.thermalization {
            let sweep_in_measure = sweep - config.thermalization;
            if sweep_in_measure % config.measure_interval == 0 {
                // Average plaquette
                plaquette_history.push(lattice.average_plaquette());

                // Wilson loops
                for ((r, t), hist) in &mut wilson_loops {
                    hist.extend(lattice.average_wilson_loop(*r, *t));
                }
            }
        }
    }

    let acceptance_rate = accepted as f64 / total_links_visited as f64;

    Ok(McResult {
        mean_plaquette: McResult::mean(&plaquette_history),
        var_plaquette: McResult::variance(&plaquette_history),
        config,
        lattice_size: (lx, ly),
        plaquette_history,
        wilson_loops,
        acceptance_rate,
    })
}

// ---------------------------------------------------------------------------
// Additional lattice helpers
// ---------------------------------------------------------------------------

impl Lattice {
    /// One of the two plaquettes containing link (x, y, μ): the one based at
    /// (x, y) if `forward`, otherwise the one below (μ=0) or to the left (μ=1).
    /// `None` unless μ is 0 or 1.
    pub fn plaquette_for_link(&self, x: usize, y: usize, mu: usize, forward: bool) -> Option<Z3> {
        (mu < 2).then(|| self.neighbour(x, y, mu, forward))
    }

    fn neighbour(&self, x: usize, y: usize, mu: usize, forward: bool) -> Z3 {
        let (x, y) = (x % self.size.0, y % self.size.1);
        match (mu, forward) {
            (_, true) => self.plaquette(x, y),
            (0, false) => self.plaquette(x, y + self.size.1 - 1),
            _ => self.plaquette(x + self.size.0 - 1, y),
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Z₃ action computation
// ---------------------------------------------------------------------------

/// Exact free energy `-ln Z` of the periodic L×L lattice, summing over all
/// link configurations. `None` if `l` is 0 or β is not finite.
///
/// On a torus the plaquettes must multiply to 1, which gives
/// `Z = 3^(L²) [(w0 + 2 w1)^(L²) + 2 (w0 - w1)^(L²)]` with `w0 = e^β` and
/// `w1 = e^(-β/2)`.
pub fn exact_free_energy(l: usize, beta: f64) -> Option<f64> {
    if l == 0 || !beta.is_finite() {
        return None;
    }
    let n = (l as f64) * (l as f64);
    // ln(w0 + 2 w1) and r = (w0 - w1) / (w0 + 2 w1), without overflow
    let (ln_a, r) = if beta >= 0.0 {
        let q = (-1.5 * beta).exp();
        (beta + (2.0 * q).ln_1p(), (1.0 - q) / (1.0 + 2.0 * q))
    } else {
        let p = (1.5 * beta).exp();
        (-0.5 * beta + (p + 2.0).ln(), (p - 1.0) / (p + 2.0))
    };
    // |r| < 1 for finite β, but it can round to 1; l² is odd exactly when l is.
    let magnitude = r.abs().powf(n);
    let power = if r < 0.0 && l % 2 == 1 {
        -magnitude
    } else {
        magnitude
    };
    let f = -(n * (3.0_f64.ln() + ln_a) + (2.0 * power).ln_1p());
    f.is_finite().then_some(f)
}

/// Average plaquette in the large-lattice limit:
/// `(w0 - w1) / (w0 + 2 w1)`. Small periodic lattices differ from this.
pub fn exact_average_plaquette(beta: f64) -> f64 {
    if beta >= 0.0 {
        let q = (-1.5 * beta).exp();
        (1.0 - q) / (1.0 + 2.0 * q)
    } else {
        let p = (1.5 * beta).exp();
        (p - 1.0) / (p + 2.0)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z3_arithmetic() {
        // Multiplication
        assert_eq!(Z3::OMEGA * Z3::OMEGA, Z3::OMEGA2);
        assert_eq!(Z3::OMEGA * Z3::OMEGA2, Z3::ONE);
        assert_eq!(Z3::ONE * Z3::OMEGA, Z3::OMEGA);

        // Inverse
        assert_eq!(Z3::OMEGA.inv(), Z3::OMEGA2);
        assert_eq!(Z3::OMEGA2.inv(), Z3::OMEGA);
        assert_eq!(Z3::ONE.inv(), Z3::ONE);

        // Power
        assert_eq!(Z3::OMEGA.pow(3), Z3::ONE);
        assert_eq!(Z3::OMEGA.pow(0), Z3::ONE);
    }

    #[test]
    fn z3_complex_values() {
        let eps = 1e-10;
        assert!((Z3::ONE.re() - 1.0).abs() < eps);
        assert!((Z3::ONE.im()).abs() < eps);
        assert!((Z3::OMEGA.re() + 0.5).abs() < eps);
        assert!((Z3::OMEGA.im() - SQRT3_OVER_2).abs() < eps);
        assert!((Z3::OMEGA2.re() + 0.5).abs() < eps);
        assert!((Z3::OMEGA2.im() + SQRT3_OVER_2).abs() < eps);
    }

    #[test]
    fn cold_start_action() {
        let lat = Lattice::new(4, 4).unwrap();
        // All plaquettes = 1 → Re = 1
        // S = -β × 16 × 1 = -16β
        assert!((lat.action(1.0) - (-16.0)).abs() < 1e-10);
        assert!((lat.average_plaquette() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn single_link_change_breaks_plaquettes() {
        let mut lat = Lattice::new(4, 4).unwrap();
        assert!(lat.set_link(1, 1, 0, Z3::OMEGA));
        // The plaquette at (1,1) is now ω, so Re = -1/2
        let p = lat.plaquette(1, 1);
        assert_ne!(p, Z3::ONE, "Plaquette should have changed");
    }

    #[test]
    fn wilson_loop_cold_start() {
        let lat = Lattice::new(4, 4).unwrap();
        // All links = 1 → Wilson loop = 1
        for r in 1..=3 {
            for t in 1..=3 {
                let (z3, re) = lat.wilson_loop(0, 0, r, t).unwrap();
                assert_eq!(z3, Z3::ONE);
                assert!((re - 1.0).abs() < 1e-10, "W({},{}) = {}", r, t, re);
            }
        }
    }

    #[test]
    fn periodic_boundary() {
        let lat = Lattice::new(4, 4).unwrap();
        // Accessing (4, 0) should wrap to (0, 0)
        assert_eq!(lat.get_link(4, 0, 0), lat.get_link(0, 0, 0));
        assert_eq!(lat.get_link(0, 4, 1), lat.get_link(0, 0, 1));
    }

    #[test]
    fn monte_carlo_runs() {
        let mut lat = Lattice::new(4, 4).unwrap();
        let config = McConfig {
            beta: 2.0,
            thermalization: 100,
            measurements: 50,
            measure_interval: 10,
            seed: Some(12345),
        };
        let result = run_monte_carlo(&mut lat, config).unwrap();

        // Should have some measurements
        assert!(!result.plaquette_history.is_empty());
        // Plaquette should be between -0.5 and 1.0
        for &p in &result.plaquette_history {
            assert!(
                (-0.6..=1.1).contains(&p),
                "Plaquette out of range: {}",
                p
            );
        }
        // Acceptance rate should be reasonable
        assert!(
            result.acceptance_rate > 0.0 && result.acceptance_rate <= 1.0,
            "Acceptance rate: {}",
            result.acceptance_rate
        );
    }

    #[test]
    fn exact_plaquette_benchmark() {
        // At large β, the average plaquette should approach 1
        let exact = exact_average_plaquette(5.0);
        assert!((exact - 1.0).abs() < 0.1, "exact = {}", exact);

        // At β=0, all states equally likely
        // <Re> = (1 - 1/2 - 1/2) / 3 = 0
        let exact_zero = exact_average_plaquette(0.0);
        assert!((exact_zero).abs() < 1e-10, "exact(β=0) = {}", exact_zero);
    }

    #[test]
    fn charge_histogram_cold() {
        let lat = Lattice::new(6, 6).unwrap();
        let (neutral, gamma, eta) = lat.charge_histogram();
        assert_eq!(neutral, 36);
        assert_eq!(gamma, 0);
        assert_eq!(eta, 0);
    }
}
