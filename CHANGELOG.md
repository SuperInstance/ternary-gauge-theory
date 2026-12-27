# Changelog

## 0.2.0

- `exact_free_energy` was wrong (at β = 0 it gave half the value). It is now the exact torus result and returns `Option`.
- Removed `verify_conservation`, `conservation_verified`, `measure_ternary_charge` and `TernaryCharge`: the summed divergence is zero for every configuration, so the check could not fail.
- `measure_interval` 0, bad β, empty lattices and huge sizes are errors instead of panics. `Lattice::new` and `run_monte_carlo` return `Result`; link and loop accessors return `Option` or `bool`.
- `Z3::pow` overflowed for large exponents. `exact_average_plaquette` overflowed for large β.
- Licence is MIT.
