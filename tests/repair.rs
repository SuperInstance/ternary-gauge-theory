use ternary_gauge_theory::*;

/// Slow and plain: visit every link configuration.
/// Returns (ln Z, mean plaquette).
fn enumerate(l: usize, beta: f64) -> (f64, f64) {
    let mut lat = Lattice::new(l, l).unwrap();
    let (mut z, mut p) = (0.0, 0.0);
    for code in 0..3usize.pow((2 * l * l) as u32) {
        let mut c = code;
        for y in 0..l {
            for x in 0..l {
                for mu in 0..2 {
                    assert!(lat.set_link(x, y, mu, Z3::new((c % 3) as u8)));
                    c /= 3;
                }
            }
        }
        let w = (-lat.action(beta)).exp();
        z += w;
        p += w * lat.average_plaquette();
    }
    (z.ln(), p / z)
}

#[test]
fn free_energy_matches_every_configuration() {
    for l in [1, 2] {
        for beta in [-2.0, -0.3, 0.0, 0.7, 3.0] {
            let want = -enumerate(l, beta).0;
            let got = exact_free_energy(l, beta).unwrap();
            assert!((got - want).abs() < 1e-9, "l={l} beta={beta}: {got} {want}");
        }
    }
}

#[test]
fn sampler_matches_every_configuration() {
    let want = enumerate(2, 0.7).1;
    let mut lat = Lattice::new(2, 2).unwrap();
    let got = run_monte_carlo(
        &mut lat,
        McConfig {
            beta: 0.7,
            thermalization: 100,
            measurements: 100_000,
            measure_interval: 1,
            seed: Some(7),
        },
    )
    .unwrap()
    .mean_plaquette;
    assert!((got - want).abs() < 0.01, "{got} {want}");
}

#[test]
fn unusable_input_is_refused() {
    assert!(Lattice::new(0, 4).is_err());
    assert!(Lattice::new(usize::MAX, 2).is_err());
    let mut lat = Lattice::new(2, 2).unwrap();
    for (beta, measurements, measure_interval) in [(1.0, 1, 0), (f64::NAN, 1, 1), (1.0, 0, 1)] {
        let c = McConfig {
            beta,
            thermalization: 0,
            measurements,
            measure_interval,
            seed: Some(1),
        };
        assert!(run_monte_carlo(&mut lat, c).is_err());
    }
    assert_eq!(lat.get_link(0, 0, 2), None);
    assert_eq!(lat.wilson_loop(0, 0, usize::MAX, 1), None);
    assert_eq!(Z3::OMEGA2.pow(200), Z3::OMEGA);
    assert!((exact_average_plaquette(2000.0) - 1.0).abs() < 1e-12);
}
