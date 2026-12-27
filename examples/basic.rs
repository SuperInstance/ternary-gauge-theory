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
