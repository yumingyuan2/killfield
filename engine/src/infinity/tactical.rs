//! Extra public-state features and first-turn reply enumeration for Infinity G3.
//! The learner and browser call the same implementation. A hypothetical
//! projectile starts at the shifted muzzle and can first hit on tick two.
use super::world::{bearing, hit, pos, shift, Point, Scene};
use crate::game::{advance_projectile, Bullet, Tank};

const H: usize = 10;
const ESCAPE: usize = 7;
const MISS: usize = H + 1;
const INPUTS: usize = 245;
const MATRIX: usize = INPUTS + 2 * 9 * 2;
const N: usize = MATRIX + 2 * 9 * 9 * 4;
type Route = [Tank; H + 1];

#[derive(Clone, Copy, Default)]
struct Flight {
    owner: usize,
    start: usize,
    end: usize,
    bounce: usize,
    point: [Point; H + 1],
}
impl Flight {
    fn make(s: &Scene, mut bullet: Bullet, birth: usize) -> Self {
        let start = birth + 1 + bullet.just_created as usize;
        let end = (start - 1 + bullet.lifetime as usize).min(H);
        let mut x = Flight {
            owner: bullet.owner,
            start,
            end,
            bounce: MISS,
            ..Flight::default()
        };
        for f in start..=end {
            advance_projectile(&s.map.grid, &mut bullet);
            x.point[f] = Point {
                x: bullet.x,
                y: bullet.y,
            };
            if !bullet.injected && bullet.has_bounced {
                x.bounce = x.bounce.min(f);
            }
        }
        x
    }
    #[inline]
    fn from(&self, seat: usize) -> usize {
        if seat == self.owner {
            self.bounce
        } else {
            self.start
        }
    }
    #[inline]
    fn impact(&self, seat: usize, poses: &Route, limit: usize) -> usize {
        for f in self.from(seat)..=self.end.min(limit) {
            if hit(&poses[f], self.point[f]) {
                return f;
            }
        }
        MISS
    }
}
fn urgency(f: usize) -> f32 {
    if f > H {
        0.
    } else {
        1. / (1. + 0.22 * f.saturating_sub(2) as f32)
    }
}
fn aim(t: &Tank, p: Point) -> f32 {
    let error = bearing(t, p).abs();
    (1. - error / 60.).clamp(-1., 1.) as f32
}
fn pose(s: &Scene, i: usize, m: usize) -> Route {
    let mut poses = [s.tanks[i]; H + 1];
    for f in 1..=H {
        poses[f] = shift(&s.map, poses[f - 1], m);
    }
    poses
}

pub(super) struct Tactical {
    pub(super) values: [f32; N],
}
impl Tactical {
    pub(super) fn new() -> Self {
        Self { values: [0.; N] }
    }

    pub(super) fn calculate(&mut self, s: &Scene, root: bool) {
        self.values.fill(0.);
        let scale = s.map.scale;
        let mut live = [Flight::default(); 10];
        for (b, path) in s.bullets.iter().zip(&mut live) {
            *path = Flight::make(s, *b, 0);
        }
        let live = &live[..s.bullets.len()];
        let paths: [[Route; 9]; 2] =
            std::array::from_fn(|i| std::array::from_fn(|m| pose(s, i, m)));
        let mut shots = [[Flight::default(); 9]; 2];
        let mut ready = [false; 2];
        let mut survive = [[MISS; 9]; 2];
        let center = [pos(&s.tanks[0]), pos(&s.tanks[1])];
        let distance = center[0].distance(center[1]) / scale;
        let inv = 1. / (scale * distance.max(1e-6));
        let dir = [
            (center[1].x - center[0].x) * inv,
            (center[1].y - center[0].y) * inv,
        ];
        let vx = s.motion[0] / scale;
        let vy = s.motion[1] / scale;
        self.values[..9].copy_from_slice(&[
            (distance < 1.) as u8 as f32,
            (distance < 1.65) as u8 as f32,
            (distance < 0.55) as u8 as f32,
            (1. / (1. + 4. * distance)) as f32,
            ((vx * dir[0] + vy * dir[1]) / 0.08).clamp(-1., 1.) as f32,
            ((vy * dir[0] - vx * dir[1]) / 0.08).clamp(-1., 1.) as f32,
            (s.frame as f32 / 750.).clamp(0., 1.),
            ((s.still as f32) / 20.).clamp(0., 1.),
            (s.bullets.len() as f32) / 10.,
        ]);
        for i in 0..2 {
            let me = &s.tanks[i];
            let mut first = 251;
            let mut second = 251;
            let mut bounced = 0;
            let mut soon = 0;
            for b in s.bullets.iter().filter(|b| b.owner == i) {
                let eta = b.lifetime + b.just_created as i32;
                if eta < first {
                    second = first;
                    first = eta;
                } else if eta < second {
                    second = eta;
                }
                bounced += b.has_bounced as u8;
                soon += (eta <= 24) as u8;
            }
            let free = 5 - me.bullets_fired;
            ready[i] = me.alive && me.trigger_released && free > 0;
            let offset = 9 + i * 10;
            self.values[offset..offset + 10].copy_from_slice(&[
                (free == 0) as u8 as f32,
                (free == 1) as u8 as f32,
                (free == 2) as u8 as f32,
                first as f32 / 251.,
                second as f32 / 251.,
                soon as f32 / 5.,
                bounced as f32 / 5.,
                aim(me, center[1 - i]),
                (free <= 1 && first > 24) as u8 as f32,
                ready[i] as u8 as f32,
            ]);
            for (m, route) in paths[i].iter().enumerate() {
                let mut margin = (scale * 0.6).powi(2);
                let mut alive = MISS;
                for path in live {
                    for f in path.from(i)..=path.end {
                        let point = path.point[f];
                        if f <= 6 {
                            margin = margin.min(pos(&route[f]).dist2(point));
                        }
                        if hit(&route[f], point) {
                            alive = alive.min(f);
                            break;
                        }
                    }
                }
                survive[i][m] = alive;
                let off = 29 + 12 * (i * 9 + m);
                let t = &route[1];
                let p = pos(t);
                let target = center[1 - i];
                self.values[off..off + 6].copy_from_slice(&[
                    (alive - 1) as f32 / H as f32,
                    (margin.sqrt() / (0.6 * scale)) as f32,
                    ((distance - p.distance(target) / scale) / 0.08).clamp(-1., 1.) as f32,
                    aim(t, target),
                    aim(&s.tanks[1 - i], p),
                    aim(&route[3], target),
                ]);
                if ready[i] {
                    let shot = Flight::make(s, Bullet::new(0, i, t, scale), 1);
                    shots[i][m] = shot;
                    let me_at = shot.impact(i, route, H);
                    let foe_at = shot.impact(1 - i, &paths[1 - i][4], H);
                    if foe_at <= me_at {
                        self.values[off + 6] = urgency(foe_at);
                    }
                    self.values[off + 7] = urgency(me_at);
                }
            }
        }
        for shooter in 0..2 {
            if !ready[shooter] {
                continue;
            }
            let victim = 1 - shooter;
            for (a, shot) in shots[shooter].iter().enumerate() {
                let src = 29 + 12 * (shooter * 9 + a);
                let back = shot.impact(shooter, &paths[shooter][a], H);
                for (b, route) in paths[victim].iter().enumerate() {
                    let dst = 29 + 12 * (victim * 9 + b);
                    let f = shot.impact(victim, route, H);
                    if f <= back && f < survive[victim][b] {
                        let v = urgency(f);
                        self.values[src + 8] += v / 9.;
                        self.values[dst + 9] += v / 9.;
                        self.values[dst + 10] = self.values[dst + 10].max(v);
                        if f <= 4 {
                            self.values[src + 11] += 1. / 9.;
                        }
                    }
                }
            }
        }
        // More expensive root-only data. For each joint first move, let the
        // victim select any held escape after seeing the muzzle. Use this as
        // evidence of a trap, never as a proof of a forced win.
        if root {
            for i in 0..2 {
                self.responses(s, i, live, &paths[i], &shots, ready);
            }
        }
    }

    fn responses(
        &mut self,
        s: &Scene,
        i: usize,
        live: &[Flight],
        paths: &[Route; 9],
        shots: &[[Flight; 9]; 2],
        ready: [bool; 2],
    ) {
        let attacker = 1 - i;
        for (b, path) in paths.iter().enumerate() {
            let mut outs = 0;
            let mut fired_outs = 0;
            let mut denied = [0i32; 9];
            let mut fast = [0i32; 9];
            let mut score = [0f32; 9];
            let mut last = [0usize; 9];
            for m in 0..9 {
                let mut poses = *path;
                for f in 2..=ESCAPE {
                    poses[f] = shift(&s.map, poses[f - 1], m);
                }
                if live.iter().any(|x| x.impact(i, &poses, ESCAPE) != MISS) {
                    continue;
                }
                outs += 1;
                if !ready[i] || shots[i][b].impact(i, &poses, ESCAPE) == MISS {
                    fired_outs += 1;
                }
                if !ready[attacker] {
                    continue;
                }
                for (a, shot) in shots[attacker].iter().enumerate() {
                    let t = shot.impact(i, &poses, ESCAPE);
                    if t != MISS {
                        denied[a] += 1;
                        fast[a] += (t <= 4) as i32;
                        score[a] += urgency(t);
                        last[a] = last[a].max(t);
                    }
                }
            }
            let off = INPUTS + (i * 9 + b) * 2;
            self.values[off] = outs as f32 / 9.;
            self.values[off + 1] = fired_outs as f32 / 9.;
            if outs == 0 || !ready[attacker] {
                continue;
            }
            for a in 0..9 {
                let k = MATRIX + 4 * ((attacker * 9 + a) * 9 + b);
                self.values[k] = denied[a] as f32 / outs as f32;
                self.values[k + 1] = fast[a] as f32 / outs as f32;
                self.values[k + 2] = score[a] / outs as f32;
                if denied[a] == outs {
                    self.values[k + 3] = urgency(last[a]);
                }
            }
        }
    }
}
