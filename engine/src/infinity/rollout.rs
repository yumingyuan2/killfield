//! G2's simulator starts only from Scene::decode(public_board). There is
//! no game handle, seed, hidden trigger, other controller or future input.
use super::world::{hit, pos, shift, Point, Scene, MAX_WORDS};
use crate::game::{advance_projectile, norm_rot, Bullet};

fn tick(s: &mut Scene, controls: [usize; 2]) {
    let before = s.tanks;
    let mut next_id = s.bullets.iter().map(|b| b.id).max().unwrap_or(0);
    for (i, &a) in controls.iter().enumerate() {
        if !before[i].alive {
            continue;
        }
        let mut t = shift(&s.map, before[i], a / 2);
        if a % 2 == 0 {
            t.trigger_released = true;
        } else if t.trigger_released && t.bullets_fired < 5 {
            next_id += 1;
            let mut b = Bullet::new(next_id, i, &t, s.map.scale);
            b.just_created = true;
            s.bullets.push(b);
            t.bullets_fired += 1;
            t.trigger_released = false;
        }
        s.tanks[i] = t;
    }
    for b in &mut s.bullets {
        if b.just_created {
            b.just_created = false;
            continue;
        }
        advance_projectile(&s.map.grid, b);
        for i in 0..2 {
            if i == b.owner && (!b.has_bounced || b.injected) {
                continue;
            }
            if s.tanks[i].alive && s.tanks[i].point_in_shape(b.x, b.y) {
                s.tanks[i].alive = false;
                s.tanks[b.owner].bullets_fired -= 1;
                b.removed = true;
            }
        }
        b.lifetime -= 1;
        if b.lifetime <= 0 && !b.removed {
            s.tanks[b.owner].bullets_fired -= 1;
            b.removed = true;
        }
    }
    s.bullets.retain(|b| !b.removed);
    s.still = if pos(&s.tanks[0]).distance(pos(&before[0])) < s.map.scale * 0.008 {
        s.still + 1
    } else {
        0
    };
    let t = s.tanks[1];
    s.motion = [
        t.x - before[1].x,
        t.y - before[1].y,
        norm_rot(t.rotation - before[1].rotation),
    ];
    for p in &mut s.prior[..9] {
        *p *= 0.72;
    }
    s.prior[controls[1] / 2] += 0.28;
    s.prior[9] = if t.trigger_released {
        s.prior[9] * 0.95 + 0.005
    } else {
        0.
    };
    s.frame += 1;
}

// Two sets of 18 local tactical features. Nine held movement escape
// times under existing fire, then nine muzzle tests against a stationary
// opponent. These are hints; the tree moves both players simultaneously.
fn probes(s: &Scene, out: &mut [f64]) {
    const H: usize = 8;
    let mut tracks = [[None; H]; 10];
    for (j, b) in s.bullets.iter().enumerate() {
        let mut p = *b;
        for point in &mut tracks[j] {
            if p.just_created {
                p.just_created = false;
                continue;
            }
            if p.lifetime <= 0 {
                break;
            }
            advance_projectile(&s.map.grid, &mut p);
            *point = Some((Point { x: p.x, y: p.y }, p.has_bounced));
            p.lifetime -= 1;
        }
    }
    for i in 0..2 {
        let me = s.tanks[i];
        for m in 0..9 {
            let index = 18 * i + m;
            let mut t = shift(&s.map, me, m);
            out[index] = 1.;
            out[index + 9] = 0.;
            if me.trigger_released && me.bullets_fired < 5 {
                let mut shot = Bullet::new(0, i, &t, s.map.scale);
                for f in 0..12 {
                    advance_projectile(&s.map.grid, &mut shot);
                    let q = Point {
                        x: shot.x,
                        y: shot.y,
                    };
                    if shot.has_bounced && hit(&t, q) {
                        out[index + 9] = -1.;
                        break;
                    }
                    if hit(&s.tanks[1 - i], q) {
                        out[index + 9] = 1. - f as f64 / 16.;
                        break;
                    }
                }
            }
            if s.bullets.is_empty() {
                continue;
            }
            'escape: for f in 0..H {
                if f > 0 {
                    t = shift(&s.map, t, m);
                }
                for (j, b) in s.bullets.iter().enumerate() {
                    if let Some((q, reflected)) = tracks[j][f] {
                        if (b.owner != i || (reflected && !b.injected)) && hit(&t, q) {
                            out[index] = f as f64 / H as f64;
                            break 'escape;
                        }
                    }
                }
            }
        }
    }
}

struct Rollout {
    input: [f64; MAX_WORDS],
    board: Option<Scene>,
    hints: [f64; 36],
    #[cfg(feature = "infinity_g3")]
    tactics: super::tactical::Tactical,
}

#[no_mangle]
extern "C" fn g2_new() -> *mut Rollout {
    Box::into_raw(Box::new(Rollout {
        input: [0.; MAX_WORDS],
        board: None,
        hints: [0.; 36],
        #[cfg(feature = "infinity_g3")]
        tactics: super::tactical::Tactical::new(),
    }))
}
#[no_mangle]
unsafe extern "C" fn g2_free(p: *mut Rollout) {
    drop(Box::from_raw(p));
}
#[no_mangle]
unsafe extern "C" fn g2_input(p: *mut Rollout) -> *mut f64 {
    (*p).input.as_mut_ptr()
}
#[no_mangle]
unsafe extern "C" fn g2_load(p: *mut Rollout, n: usize) -> bool {
    let r = &mut *p;
    if n > MAX_WORDS {
        return false;
    }
    let Some(scene) = Scene::decode(&r.input[..n], r.board.as_ref().map(|s| &s.map)) else {
        return false;
    };
    r.board = Some(scene);
    true
}
#[no_mangle]
unsafe extern "C" fn g2_probes(p: *mut Rollout) -> *const f64 {
    let r = &mut *p;
    probes(r.board.as_ref().unwrap(), &mut r.hints);
    r.hints.as_ptr()
}

#[cfg(feature = "infinity_g3")]
#[no_mangle]
unsafe extern "C" fn g3_probes(p: *mut Rollout, root: bool) -> *const f32 {
    let r = &mut *p;
    let Some(scene) = r.board.as_ref() else { return std::ptr::null() };
    r.tactics.calculate(scene, root);
    r.tactics.values.as_ptr()
}
#[no_mangle]
unsafe extern "C" fn g2_step(p: *mut Rollout, a: usize, b: usize, frames: usize) -> usize {
    if a >= 18 || b >= 18 || !(1..=8).contains(&frames) {
        return 0;
    }
    let r = &mut *p;
    let Some(s) = r.board.as_mut() else { return 0 };
    for f in 0..frames {
        // Fire on the first frame only; release on subsequent frames.
        tick(s, if f == 0 { [a, b] } else { [a & !1, b & !1] });
        if !s.tanks[0].alive || !s.tanks[1].alive || s.frame >= 750 {
            break;
        }
    }
    let v = &mut r.input;
    v[4] = s.frame as f64;
    v[7] = s.bullets.len() as f64;
    v[8] = s.still as f64;
    v[9..12].copy_from_slice(&s.motion);
    v[12..22].copy_from_slice(&s.prior);
    for (i, t) in s.tanks.iter().enumerate() {
        let start = 22 + i * 6;
        v[start..start + 6].copy_from_slice(&[
            t.x,
            t.y,
            t.rotation,
            t.alive as u8 as f64,
            (5 - t.bullets_fired).clamp(0, 5) as f64,
            (t.trigger_released && t.bullets_fired < 5) as u8 as f64,
        ]);
    }
    let mut k = 34;
    for b in &s.bullets {
        v[k..k + 10].copy_from_slice(&[
            b.id as f64,
            b.owner as f64,
            b.x,
            b.y,
            b.x_speed,
            b.y_speed,
            b.lifetime as f64,
            b.has_bounced as u8 as f64,
            b.just_created as u8 as f64,
            b.injected as u8 as f64,
        ]);
        k += 10;
    }
    for &bit in &s.map.bits {
        v[k] = bit as f64;
        k += 1;
    }
    k
}
