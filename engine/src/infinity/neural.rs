//! Float32 policy/value evaluation. Weights stored input-major so each
//! multiply visits consecutive output channels. Only the G3 module uses SIMD.
use std::arch::wasm32::*;
const N: usize = 448;
const M: usize = 120;
const WEIGHTS: usize = 449 * 192 + 193 * 128 + 129 * 96 + 97 * M;
struct Network {
    input: [f32; N],
    weights: Vec<f32>,
    output: [f32; M],
}

#[no_mangle]
extern "C" fn g3_model_new() -> *mut Network {
    Box::into_raw(Box::new(Network {
        input: [0.; N],
        weights: vec![0.; WEIGHTS],
        output: [0.; M],
    }))
}
#[no_mangle]
unsafe extern "C" fn g3_model_free(p: *mut Network) {
    drop(Box::from_raw(p));
}
#[no_mangle]
extern "C" fn g3_size() -> usize {
    WEIGHTS
}
#[no_mangle]
unsafe extern "C" fn g3_weights(p: *mut Network) -> *mut f32 {
    (*p).weights.as_mut_ptr()
}
#[no_mangle]
unsafe extern "C" fn g3_features(p: *mut Network) -> *mut f32 {
    (*p).input.as_mut_ptr()
}

#[target_feature(enable = "simd128")]
unsafe fn dense<const I: usize, const O: usize>(
    x: &[f32; I],
    w: *const f32,
    y: &mut [f32; O],
    relu: bool,
) -> *const f32 {
    // O is always divisible by eight. Inputs after ReLU are usually sparse.
    std::ptr::copy_nonoverlapping(w.add(I * O), y.as_mut_ptr(), O);
    for (i, &a) in x.iter().enumerate() {
        if a == 0. {
            continue;
        }
        let scale = f32x4_splat(a);
        let row = w.add(i * O);
        for j in (0..O).step_by(8) {
            let q = y.as_mut_ptr().add(j) as *mut v128;
            let r = row.add(j) as *const v128;
            let a = f32x4_add(v128_load(q), f32x4_mul(scale, v128_load(r)));
            let b = f32x4_add(v128_load(q.add(1)), f32x4_mul(scale, v128_load(r.add(1))));
            v128_store(q, a);
            v128_store(q.add(1), b);
        }
    }
    if relu {
        for j in (0..O).step_by(4) {
            let q = y.as_mut_ptr().add(j) as *mut v128;
            v128_store(q, f32x4_max(v128_load(q), f32x4_splat(0.)));
        }
    }
    w.add((I + 1) * O)
}

#[no_mangle]
unsafe extern "C" fn g3_forward(p: *mut Network) -> *const f32 {
    let n = &mut *p;
    let mut a = [0.; 192];
    let mut b = [0.; 128];
    let mut c = [0.; 96];
    let w = dense(&n.input, n.weights.as_ptr(), &mut a, true);
    let w = dense(&a, w, &mut b, true);
    let w = dense(&b, w, &mut c, true);
    dense(&c, w, &mut n.output, false);
    n.output.as_ptr()
}
