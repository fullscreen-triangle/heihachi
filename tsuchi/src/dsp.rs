//! Spectral helpers shared by the systems.

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use std::f64::consts::PI;

pub fn hann(n: usize) -> Vec<f64> {
    if n < 2 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|m| 0.5 * (1.0 - (2.0 * PI * m as f64 / (n - 1) as f64).cos()))
        .collect()
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// The value below which a fraction `q` of the finite values lie.
pub fn quantile(mut v: Vec<f64>, q: f64) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let i = ((v.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    v[i]
}

/// Welch spectra of one or two signals: auto-spectra and, for two, the cross-spectrum.
pub struct Welch {
    pub bin_hz: f64,
    pub paa: Vec<f64>,
    pub pbb: Vec<f64>,
    pub pab: Vec<Complex<f64>>,
    pub segments: usize,
}

pub fn welch(a: &[f32], b: Option<&[f32]>, fs: f64, nfft: usize) -> Welch {
    let w = hann(nfft);
    let hop = nfft / 2;
    let half = nfft / 2 + 1;
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nfft);
    let mut paa = vec![0.0; half];
    let mut pbb = vec![0.0; half];
    let mut pab = vec![Complex::new(0.0, 0.0); half];
    let mut segments = 0;
    let mut start = 0;
    let mut xa = vec![Complex::new(0.0, 0.0); nfft];
    let mut xb = vec![Complex::new(0.0, 0.0); nfft];
    while start + nfft <= a.len() {
        for i in 0..nfft {
            xa[i] = Complex::new(a[start + i] as f64 * w[i], 0.0);
        }
        fft.process(&mut xa);
        if let Some(b) = b {
            for i in 0..nfft {
                xb[i] = Complex::new(b[start + i] as f64 * w[i], 0.0);
            }
            fft.process(&mut xb);
        }
        for k in 0..half {
            paa[k] += xa[k].norm_sqr();
            if b.is_some() {
                pbb[k] += xb[k].norm_sqr();
                pab[k] += xa[k] * xb[k].conj();
            }
        }
        segments += 1;
        start += hop;
    }
    if segments > 0 {
        let s = segments as f64;
        paa.iter_mut().for_each(|x| *x /= s);
        pbb.iter_mut().for_each(|x| *x /= s);
        pab.iter_mut().for_each(|x| *x /= s);
    }
    Welch {
        bin_hz: fs / nfft as f64,
        paa,
        pbb,
        pab,
        segments,
    }
}
