//! Small numerical helpers (Nelder-Mead simplex minimisation).

/// Nelder-Mead minimisation from an explicit simplex.
pub fn nelder_mead<F>(
    mut f: F,
    mut simplex: Vec<Vec<f64>>,
    max_fev: usize,
    xatol: f64,
    fatol: f64,
) -> (Vec<f64>, f64)
where
    F: FnMut(&[f64]) -> f64,
{
    if simplex.is_empty() {
        return (Vec::new(), f64::INFINITY);
    }
    let dim = simplex[0].len();
    let n = dim + 1;
    let mut values: Vec<f64> = simplex.iter().map(|x| f(x)).collect();
    let mut fev = n;
    let mut order: Vec<usize> = (0..n).collect();
    let alpha = 1.0;
    let gamma = 2.0;
    let rho = 0.5;
    let sigma = 0.5;
    while fev < max_fev {
        order.sort_by(|&a, &b| {
            values[a]
                .partial_cmp(&values[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        simplex = order.iter().map(|&i| simplex[i].clone()).collect();
        values = order.iter().map(|&i| values[i]).collect();
        let spread = (0..n)
            .map(|i| {
                (0..dim)
                    .map(|j| (simplex[i][j] - simplex[0][j]).abs())
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        let fspread = (values[n - 1] - values[0]).abs();
        if spread.max(fspread) < xatol.max(fatol) {
            break;
        }
        let mut centroid = vec![0.0; dim];
        for i in 0..dim {
            for j in 0..dim {
                centroid[j] += simplex[i][j] / dim as f64;
            }
        }
        let worst = simplex[n - 1].clone();
        let reflected: Vec<f64> = (0..dim)
            .map(|j| centroid[j] + alpha * (centroid[j] - worst[j]))
            .collect();
        let fr = f(&reflected);
        fev += 1;
        if fr < values[0] {
            let expanded: Vec<f64> = (0..dim)
                .map(|j| centroid[j] + gamma * (reflected[j] - centroid[j]))
                .collect();
            let fe = f(&expanded);
            fev += 1;
            if fe < fr {
                simplex[n - 1] = expanded;
                values[n - 1] = fe;
            } else {
                simplex[n - 1] = reflected;
                values[n - 1] = fr;
            }
        } else if fr < values[n - 2] {
            simplex[n - 1] = reflected;
            values[n - 1] = fr;
        } else {
            let contracted: Vec<f64> = if fr < values[n - 1] {
                (0..dim)
                    .map(|j| centroid[j] + rho * (reflected[j] - centroid[j]))
                    .collect()
            } else {
                (0..dim)
                    .map(|j| centroid[j] + rho * (worst[j] - centroid[j]))
                    .collect()
            };
            let fc = f(&contracted);
            fev += 1;
            if fc < fr.min(values[n - 1]) {
                simplex[n - 1] = contracted;
                values[n - 1] = fc;
            } else {
                for i in 1..n {
                    for j in 0..dim {
                        simplex[i][j] = simplex[0][j] + sigma * (simplex[i][j] - simplex[0][j]);
                    }
                    values[i] = f(&simplex[i]);
                    fev += 1;
                }
            }
        }
    }
    order.sort_by(|&a, &b| {
        values[a]
            .partial_cmp(&values[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    (simplex[order[0]].clone(), values[order[0]])
}

/// Gamma function (Lanczos approximation) used by the Lévy flight sampler.
fn gamma_fn(z: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * z).sin() * gamma_fn(1.0 - z));
    }
    let z = z - 1.0;
    let mut x = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * x
}

pub fn levy_sigma(beta: f64) -> f64 {
    let num = gamma_fn(1.0 + beta) * (std::f64::consts::PI * beta / 2.0).sin();
    let den = gamma_fn((1.0 + beta) / 2.0) * beta * 2f64.powf((beta - 1.0) / 2.0);
    (num / den).powf(1.0 / beta)
}
