//! Joint forecasts. Bullets follow the exact wall solver. Future tank inputs
//! are hypotheses. The distinction matters when another tank crosses a ray.
use super::world::*;
use crate::game::{advance_projectile, Bullet, Tank};

pub const LOOK:usize=48;
const TRAILS:usize=18;
const FIRE_TIMES:[usize;5]=[1,2,4,6,9];

pub struct Trail {
    pub poses:[Tank;LOOK+1],
    pub weight:f64,
    pub death:usize,
}
pub struct Escape {
    pub poses:[Tank;16],
    pub safe_until:usize,
}

#[derive(Clone,Copy)]
pub struct Threat {
    pub p:Point,
    pub mask:u64,
    pub weight:f64,
    pub fired:usize,
    pub movement:usize,
}

#[derive(Default,Clone,Copy,Debug)]
pub struct Shot {
    pub value:f64,
    pub probability:f64,
    pub first:usize,
    pub covered:u32,
    pub returning:usize,
    pub escapes:u128,
}

pub struct Forecast {
    pub trails:Vec<Trail>,
    pub threats:Vec<Vec<Threat>>,
    /// Indexed by the nine post-motion muzzles. Empty when a shot cannot
    /// legally be created by the opposing tank on this tick.
    pub current:Vec<Track>,
    pub occupancy:Vec<[u64;4]>,
    pub route_cost:Vec<f64>,
    /// First tick a full magazine can use a slot from an expiring round.
    pub refill:[usize;2],
    /// For a close-range simultaneous turn, the second frame is the first
    /// impact test. Preserve every legal reply after the muzzle becomes visible.
    pub replies:Vec<Escape>,
}

pub fn project(scene:&Scene,live:&[Track],m:usize)->Trail { trail(scene,live,m,0,24) }
fn trail(scene:&Scene,live:&[Track],m:usize,variant:usize,depth:usize)->Trail {
    let mut t=scene.tanks[1];
    let mut result=Trail{poses:[t;LOOK+1],weight:scene.prior[m],death:LOOK+1};
    let map=&scene.map;
    let turn_for=if variant==0 {2}else{11};
    let mut last=m;
    for f in 1..=depth {
        if f>turn_for {last=m/3*3+1;}
        t=shift(map,t,last);
        result.poses[f]=t;
        if result.death>f && live.iter().any(|b|b.hit(f,&t)){
            result.death=f;
        }
    }
    // If holding this movement would take a hit, leave the branch in the
    // adversarial set but expect a competent player to change course.
    if result.death<=12 {result.weight*=0.08;}
    else if result.death<=24 {result.weight*=0.42;}
    result.weight*=if variant==0{0.58}else{0.42};
    result
}

impl Forecast {
    pub fn build(scene:&Scene,live:&[Track],depth:usize)->Self {
        let a=&scene.map;
        let s=a.scale;
        let mut occupancy=vec![[0u64;4];a.w*a.h];
        let mut refill=[usize::MAX;2];
        for b in live {
            let owner=b.bullet.owner;
            let available=b.bullet.lifetime as usize+b.bullet.just_created as usize+1;
            refill[owner]=refill[owner].min(available);
            for f in b.skip..b.points.len()-b.start {
                let p=b.points[b.start+f];
                occupancy[a.cell(p)][f/64]|=1u64<<(f%64);
            }
        }
        let me=&scene.tanks[0];
        let other=&scene.tanks[1];
        let mut out=Self{trails:Vec::with_capacity(TRAILS),threats:vec![Vec::new();LOOK+1],
            occupancy,replies:Vec::new(),current:Vec::new(),route_cost:Vec::new(),refill};
        out.route_cost=out.routes(scene);
        if !other.alive {return out;}
        let limit=depth.clamp(24,LOOK);
        for v in 0..2 {
            for m in 0..9 {
                out.trails.push(trail(scene,live,m,v,limit));
            }
        }
        if me.trigger_released && pos(me).distance(pos(other))<s*2.6 {
            for p in &out.trails[..9] {
                for m in 0..9 {
                    let mut poses=[p.poses[1];16];
                    let mut safe_until=16;
                    for f in 2..16 {
                        poses[f]=shift(a,poses[f-1],m);
                        if live.iter().any(|b|b.hit(f,&poses[f])){
                            safe_until=f;break;
                        }
                    }
                    out.replies.push(Escape{poses,safe_until});
                }
            }
        }
        let sum=out.trails.iter().map(|e|e.weight).sum::<f64>().max(1e-8);
        for e in &mut out.trails{
            e.weight/=sum;
        }
        // Every possible current firing pose, and later shots from multiple
        // headings. A mask records which counterfactual was already charged.
        for (k,&f) in FIRE_TIMES.iter().enumerate() {
            let ammo=other.bullets_fired<5 || refill[1]<=f;
            if (f==1 && !other.trigger_released) || !ammo {continue;}
            for m in 0..9 {
                let tr=&out.trails[9+m];
                if tr.death<f{continue;}
                let t=tr.poses[f];
                let mut b=Bullet::new(0,1,&t,s);
                if f==1 {
                    out.current.push(Track::new(b,&a.grid,LOOK));
                }
                let mask=1u64<<(9*k+m);
                // Probability-calibrated threat weight. The previous 0.38
                // floor let a move with a tiny prior still dominate `worst`.
                // (Baselines remain >0 for every move, so nothing is removed
                // from the hypothesis set.)
                let weight=(scene.prior[m]*3.5).min(1.);
                for time in f+1..=limit.min(f+28) {
                    let p=if f==1 {
                        out.current[m].at(time-1).unwrap()
                    } else {
                        advance_projectile(&a.grid,&mut b);
                        Point{x:b.x,y:b.y}
                    };
                    let reach=(0.4+time as f64*0.083)*s;
                    if pos(me).dist2(p)<=reach*reach {
                        out.threats[time].push(Threat{p,mask,weight,fired:f,movement:m});
                    }
                    // Both hulls can be hit on the same tick. Only stop the
                    // forecast after checking our hull as well.
                    let bounce=if f==1 {out.current[m].bounce<=time-1}else{b.has_bounced};
                    if bounce && time<=tr.death && hit(&tr.poses[time],p){break;}
                }
            }
        }
        if pos(me).dist2(pos(other))<(2.7*s).powi(2) && other.bullets_fired<5 {
            out.aimed_replies(scene,live);
        }
        out
    }

    /// Turning continuously misses the very common turn, straighten, fire
    /// sequence. Also roll out three steering policies that actually track
    /// our last visible hull: pursue, rotate in place and back away.
    fn aimed_replies(&mut self, scene:&Scene, live:&[Track]) {
        let a=&scene.map;
        let target=pos(&scene.tanks[0]);
        for move_axis in 0..3 {
            let mut t=scene.tanks[1];
            let mut first=4;
            for f in 1..=7 {
                let angle=bearing(&t,target);
                let m=3*move_axis+if angle.abs()<=5.{1}else if angle>0.{2}else{0};
                if f==1 {first=m;}
                t=shift(a,t,m);
                let killed=live.iter().any(|b|b.hit(f,&t));
                let distance=pos(&t).distance(target)/a.scale;
                if f>=2 && distance<1.85 && bearing(&t,target).abs()<23. {
                    let mask=1u64<<(45+6*move_axis+f-2);
                    let mut b=Bullet::new(0,1,&t,a.scale);
                    for time in f+1..=f+9 {
                        advance_projectile(&a.grid,&mut b);
                        let p=Point{x:b.x,y:b.y};
                        if b.has_bounced && hit(&t,p){break;}
                        let weight=match time-f {
                            1..=2=>3.8, 3=>2.8, 4=>2., 5=>1.3, _=>0.7,
                        };
                        self.threats[time].push(Threat{p,mask,weight,fired:f,movement:first});
                    }
                }
                if killed{break;}
            }
        }
    }
    /// Reversible geometry is used only for navigation. Every opportunity is
    /// checked forward from the new muzzle, against moving hulls, at 7 substeps.
    pub fn assess(&self,scene:&Scene,t:&Tank,when:usize,limit:usize,work:&mut u32)->Shot{
        let mut shot=Shot{first:LOOK+1,returning:LOOK+1,..Default::default()};
        if self.trails.is_empty() || when>=limit {return shot;}
        let mut b=Bullet::new(0,0,t,scene.map.scale);
        let s=scene.map.scale;
        let mut total=0.;
        let mut benefit=0.;
        let mut seen=0u32;
        let mut best_close:f64=0.;
        let mut response_hit=[0u8;81];
        for time in when+1..=limit.min(when+36) {
            advance_projectile(&scene.map.grid,&mut b);
            *work+=1;
            let p=Point{x:b.x,y:b.y};
            if b.has_bounced && shot.returning>time && hit(t,p){shot.returning=time;}
            let delay=(time-when) as f64;
            if when==1 && time<16 {
                for (i,path) in self.replies.iter().enumerate(){
                    if response_hit[i]==0 && time<path.safe_until && hit(&path.poses[time],p) {
                        response_hit[i]=time as u8;
                    }
                }
            }
            let eta=1./(1.+((delay-1.)/4.5).powi(3));
            for (j,path) in self.trails.iter().enumerate(){
                if seen&(1<<j)!=0 || time>=path.death {continue;}
                let target=&path.poses[time];
                if (p.x-target.x).abs()>s*0.36 || (p.y-target.y).abs()>s*0.36 {continue;}
                if hit(target,p) {
                    shot.first=shot.first.min(time);
                    total+=path.weight;
                    benefit+=eta*(0.35*path.weight+0.65/TRAILS as f64);
                    shot.covered|=1<<(j%9);
                    seen|=1<<j;
                    best_close=best_close.max(eta);
                }
            }
            if seen.count_ones()==TRAILS as u32{break;}
        }
        shot.probability=total;
        shot.value=benefit*23.+best_close*(0.65+0.30*shot.covered.count_ones() as f64);
        // A shot which misses a motionless target and only works when
        // they continue charging is easy to disarm by tapping reverse.
        if shot.covered&(1<<4)==0 {shot.value*=0.52;}
        if shot.first<=when+5 && shot.covered.count_ones()>=7 {shot.value+=4.;}
        if when==1 && !self.replies.is_empty(){
            // The enemy sees a newly fired round *after* both players move.
            // Price the exits we actually close, taking any earlier rounds
            // already denying a lane into account.
            let mut forced=0.;
            let mut blocked=0.;
            let mut instant=0.;
            for (i,options) in self.replies.chunks_exact(9).enumerate(){
                let mut eligible=0.;
                let mut denied=0.;
                let mut fast=0.;
                for (j,path) in options.iter().enumerate(){
                    if path.safe_until<12 {continue;}
                    eligible+=1.;
                    let f=response_hit[i*9+j];
                    if f!=0 {
                        denied+=1.;
                        if f<=4 { fast+=1.; }
                    }else{
                        shot.escapes|=1u128<<(i*9+j);
                    }
                }
                if eligible>0.{
                    let w=scene.prior[i]*0.55+0.45/9.;
                    let fraction=denied/eligible;
                    blocked+=w*fraction*fraction;
                    instant+=w*fast/eligible;
                    if denied==eligible {forced+=w;}
                }
            }
            shot.value=shot.value*(0.22+blocked*0.7)+instant*10.+forced*16.;
        }
        shot
    }
    /// Follow the chosen line through a trigger release and a second
    /// muzzle. Only credit exits missed by the first shot. The follow-up
    /// is optional and must be confirmed from a fresh view on a later tick.
    pub fn volley_value(&self,scene:&Scene,poses:&[Tank],shot:Shot,work:&mut u32)->f64{
        if shot.escapes==0 || poses.len()<7 {return 0.;}
        let mut best:f64=0.;
        let n=shot.escapes.count_ones() as f64;
        for fired in [3,6,9]{
            if fired+2>=poses.len(){break;}
            if scene.tanks[0].bullets_fired>=4 && self.refill[0]>fired {continue;}
            let b=Bullet::new(0,0,&poses[fired],scene.map.scale);
            let end=poses.len().min(25);
            let track=Track::new(b,&scene.map.grid,end-fired-1);
            *work+=(end-fired-1) as u32;
            if (fired+1..end).any(|t|track.hit(t-fired,&poses[t])){continue;}
            let mut exits=shot.escapes;
            let mut gain=0.;
            for t in fired+1..end.min(16){
                let point=track.at(t-fired).unwrap();
                let mut set=exits;
                while set!=0 {
                    let i=set.trailing_zeros() as usize;
                    set&=set-1;
                    let path=&self.replies[i];
                    if t<path.safe_until && hit(&path.poses[t],point){
                        exits&=!(1u128<<i);
                        gain+=1./(1.+(t-fired-1) as f64*0.2);
                    }
                }
                if exits==0{break;}
            }
            let covered=1.-exits.count_ones() as f64/n;
            let value=(covered*covered*5.+gain*0.095)*(8./(5.+fired as f64));
            best=best.max(value);
        }
        best
    }
    pub fn dangerous_at(&self,cell:usize,eta:usize)->f64{
        if eta>250{return 0.;}
        let mut d:f64=0.;
        for t in eta.saturating_sub(4)..=(eta+6).min(250){
            if self.occupancy[cell][t/64]&(1u64<<(t%64))!=0{
                d=d.max(1.-0.09*t.abs_diff(eta) as f64);
            }
        }
        d
    }

    /// Price the complete remaining route, including distant ricochets
    /// timed to cross a later junction. Travel time is a lower bound from
    /// the current cell, not a claim that the tank can turn instantaneously.
    fn routes(&self,scene:&Scene)->Vec<f64>{
        let a=&scene.map;
        let start=a.cell(pos(&scene.tanks[0]));
        let goal=a.cell(pos(&scene.tanks[1]));
        let n=a.w*a.h;
        if scene.bullets.is_empty()||!scene.tanks[1].alive{
            return (0..n).map(|i|a.distances[i][goal] as f64).collect();
        }
        let cost:Vec<_>=(0..n).map(|i|{
            let eta=(a.distances[start][i] as usize*25)/2;
            let now=self.dangerous_at(i,eta);
            let later=self.dangerous_at(i,eta+8);
            1.+(0.31*now+0.15*later)/(1.+eta as f64/110.)
        }).collect();
        let mut distance=vec![f64::INFINITY;n];
        let mut done=[false;MAX_CELLS];
        distance[goal]=0.;
        for _ in 0..n{
            let mut best=f64::INFINITY;
            let mut j=n;
            for k in 0..n{
                if !done[k] && distance[k]<best {best=distance[k];j=k;}
            }
            if j==n{break;}
            done[j]=true;
            for &i in &a.exits[j]{
                distance[i]=distance[i].min(best+cost[j]);
            }
        }
        distance
    }

}

/// Continuous residual distance along the ingress/egress of a cell, so the
/// optimum need not be exactly at a grid centre. All reachable neighbours
/// participate, including detours around an imminent crossing.
pub fn navigation(scene:&Scene,fc:&Forecast,t:&Tank,frame:usize)->(f64,Point,f64) {
    let a=&scene.map;
    let q=pos(t);
    let i=a.cell(q);
    let enemy=pos(&scene.tanks[1]);
    let j=a.cell(enemy);
    let dist=q.distance(enemy)/a.scale;
    if i==j || (dist<3.6 && a.clear(q,enemy)) {
        return (dist,enemy,a.exits[i].len() as f64);
    }
    let mut best=f64::INFINITY;
    let mut target=enemy;
    let mut exits=0.;
    for &k in &a.exits[i] {
        let mid=a.centers[i].towards(a.centers[k],0.5);
        let eta=frame+(q.distance(mid)/(0.08*a.scale)) as usize;
        let risk=fc.dangerous_at(k,eta+5);
        exits+=1.-risk;
        let dst=if k==j {enemy}else{a.centers[k]};
        let value=q.distance(mid)/a.scale+mid.distance(dst)/a.scale+
            fc.route_cost[k]+0.23*risk;
        if value<best {
            best=value;
            target=mid.towards(dst,0.35);
        }
    }
    (best.min(120.),target,exits)
}


