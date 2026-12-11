use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Доля по всем элементам кластеров (кластер = один бриф, элементы = утверждения или потребности).
pub fn pooled(clusters: &[&Vec<f64>]) -> f64 {
    let (sum, n) = clusters.iter().fold((0.0, 0usize), |(s, n), c| {
        (s + c.iter().sum::<f64>(), n + c.len())
    });
    if n == 0 {
        f64::NAN
    } else {
        sum / n as f64
    }
}

fn interval(mut stats: Vec<f64>) -> (f64, f64) {
    stats.retain(|x| x.is_finite());
    stats.sort_by(f64::total_cmp);
    (quantile(&stats, 0.025), quantile(&stats, 0.975))
}

/// 95% бутстрэп-интервал, пересэмплирую брифы, а не отдельные утверждения.
pub fn cluster_ci(clusters: &[Vec<f64>], resamples: usize, seed: u64) -> (f64, f64) {
    let k = clusters.len();
    if k == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut rng = SmallRng::seed_from_u64(seed);
    let stats = (0..resamples)
        .map(|_| {
            let pick: Vec<&Vec<f64>> = (0..k).map(|_| &clusters[rng.random_range(0..k)]).collect();
            pooled(&pick)
        })
        .collect();
    interval(stats)
}

/// Разница b − a на одних и тех же брифах: один и тот же набор брифов для обоих процессов.
pub fn paired_ci(a: &[Vec<f64>], b: &[Vec<f64>], resamples: usize, seed: u64) -> (f64, f64) {
    let k = a.len().min(b.len());
    if k == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut rng = SmallRng::seed_from_u64(seed);
    let stats = (0..resamples)
        .map(|_| {
            let idx: Vec<usize> = (0..k).map(|_| rng.random_range(0..k)).collect();
            let pa: Vec<&Vec<f64>> = idx.iter().map(|&i| &a[i]).collect();
            let pb: Vec<&Vec<f64>> = idx.iter().map(|&i| &b[i]).collect();
            pooled(&pb) - pooled(&pa)
        })
        .collect();
    interval(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_interpolates() {
        let s = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(quantile(&s, 0.0), 1.0);
        assert_eq!(quantile(&s, 1.0), 4.0);
        assert!((quantile(&s, 0.5) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn constant_clusters_give_degenerate_interval() {
        let c = vec![vec![1.0, 1.0], vec![1.0]];
        assert_eq!(cluster_ci(&c, 200, 1), (1.0, 1.0));
    }

    #[test]
    fn paired_difference_of_identical_processes_is_zero() {
        let a = vec![vec![1.0, 0.0], vec![1.0], vec![0.0]];
        assert_eq!(paired_ci(&a, &a, 200, 7), (0.0, 0.0));
    }
}
