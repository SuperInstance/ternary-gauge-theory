# ternary-gauge-theory

Z₃ lattice gauge theory on a 2D square lattice. Wilson action, Metropolis Monte Carlo, exact results to check it against. A teaching simulator.

## What this is

An implementation of a discrete gauge theory where the gauge group is Z₃ = {1, ω, ω²} with ω = exp(2πi/3). Link variables live on the edges of a square lattice with periodic boundary conditions. The Wilson action drives the dynamics. A Metropolis algorithm samples configurations.

This is real lattice gauge theory, just with a finite gauge group instead of SU(3). The physics is well-understood — see Creutz's work on Z_N gauge theories and the references below.

## The physics

**Link variables.** Each edge of the lattice carries a variable U_μ(x) ∈ Z₃. In the code these are stored as exponents k ∈ {0, 1, 2} representing ω^k.

**Plaquettes.** The smallest loop on the lattice. For site (x, y):

```text
U_p = U_0(x,y) · U_1(x+1,y) · U_0(x,y+1)† · U_1(x,y)†
```

This is a product of four link variables around a unit square. For Z₃ it's a scalar, not a matrix trace.

**Wilson action.**

```text
S = -β × Σ_p Re(U_p)
```

Re(ω^k) is 1 for k=0, −½ for k=1,2. At large β the system orders (all plaquettes = 1). At β → 0 it disorders.

**Divergence.** `ternary_divergence` is outgoing minus incoming link exponents at a site, mod 3. Its sum over all sites is 0 for every configuration, by counting, and it changes with the gauge. It is not a test of the simulation and not Gauss's law; earlier versions said otherwise.

## Install

```sh
cargo add ternary-gauge-theory
```

## Usage

```rust
use ternary_gauge_theory::{run_monte_carlo, GaugeError, Lattice, McConfig};

fn main() -> Result<(), GaugeError> {
    let mut lattice = Lattice::new(8, 8)?;
    let config = McConfig {
        beta: 1.0,
        thermalization: 50,
        measurements: 100,
        measure_interval: 5,
        seed: Some(42),
    };
    let result = run_monte_carlo(&mut lattice, config)?;

    println!("mean plaquette: {:.4}", result.mean_plaquette);
    println!("acceptance rate: {:.2}%", result.acceptance_rate * 100.0);
    Ok(())
}
```

## Running tests

```bash
cargo test
```

## Exact results

```rust
use ternary_gauge_theory::{exact_average_plaquette, exact_free_energy};

// Average plaquette at coupling β, in the large-lattice limit
let p = exact_average_plaquette(1.0);

// Free energy -ln Z of the periodic L×L lattice, exact at any size
let f = exact_free_energy(4, 1.0);
```

At β → 0 all three plaquette values are equally likely, so ⟨Re(U_p)⟩ = 0. At large β the plaquettes approach 1.

## Observables

The MC simulation measures:
- **Average plaquette** ⟨Re(U_p)⟩ — order parameter
- **Wilson loops** W(R,T) — product of links around an R×T rectangle, used to extract the static quark potential
- **Charge histogram** — counts of sites by divergence value (gauge dependent)

## Structure

```text
src/lib.rs    — everything (Z₃ arithmetic, lattice, Monte Carlo, exact results, tests)
```

No external dependencies beyond `rand`. Lattices up to 2^20 sites.

## Open questions

- **No phase transition to look for.** Pure Z₃ gauge theory in 2D confines at every β. A transition needs 3D or more.
- **Topological charge.** Not implemented.
- **Matter fields.** Not implemented. A real Gauss's law check would need them or a Hamiltonian formulation.

## References

- Creutz, M. "Monte Carlo study of quantized SU(2) gauge theory." *Phys. Rev. D* 21, 2308 (1980). The original lattice gauge theory MC paper.
- Creutz, M. "Z_N gauge theories." *Phys. Rev. D* 21, 3006 (1980). Specifically about discrete gauge groups.
- Kogut, J. "An introduction to lattice gauge theory and spin systems." *Rev. Mod. Phys.* 51, 659 (1979). Review article.
- Rothe, H. *Lattice Gauge Theories: An Introduction.* World Scientific. Textbook treatment.

## Version history

See [CHANGELOG.md](CHANGELOG.md). Current release: see crates.io.

## Installation

```toml
[dependencies]
ternary-gauge-theory = "0.2"
```

## Links

- API docs: https://docs.rs/ternary-gauge-theory
- crates.io: https://crates.io/crates/ternary-gauge-theory
- Sibling crate: [ternary-mud](https://crates.io/crates/ternary-mud)
- Sibling crate: [ternary-bayesian](https://crates.io/crates/ternary-bayesian)
- Sibling crate: [ternary-coordination](https://crates.io/crates/ternary-coordination)

## License

MIT
