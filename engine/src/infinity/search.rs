//! Anytime beam search over simultaneous controls. Every movement carries
//! both trigger alternatives. The opponent's nine movements x two trigger
//! alternatives share geometry, so we don't clone 324 entire Game objects.
use super::{forecast::*,world::*};
use super::duel;
use crate::game::{norm_rot,Bullet,Tank};

pub const MAX_DEPTH:usize=192;
pub const ROUTE:usize=24;
pub const RECORD:usize=10+ROUTE*2+MAX_DEPTH;
pub const NO_SCORE:f64=-1e7;

#[derive(Clone,Copy,Debug)]
pub struct Parameters {
    pub offense:f64,
    pub danger:f64,
    pub ammo:f64,
    pub approach:f64,
}
impl Default for Parameters {
    fn default()->Self { Self{offense:1.,danger:1.15,ammo:1.45,approach:1.} }
}
impl Parameters {
    pub fn from_slice(p:&[f64])->Self {
        if p.len()!=4 || p.iter().any(|v|!v.is_finite() || !(0.1..=4.).contains(v)) { return Self::default(); }
        Self{offense:p[0],danger:p[1],ammo:p[2],approach:p[3]}
    }
}

#[derive(Clone,Copy)]
struct Path {
    t:Tank,
    f:usize,
    death:usize,
    first:usize,
    controls:[u8;MAX_DEPTH],
    shot:Shot,
    value:f64,
    next:f64,
    charge:f64,
    hit_by:u64,
    worst:f64,
    exposure:f64,
    near:f64,
    clearance:f64,
    contact:f64,
    switches:f64,
    position:f64,
    progress:f64,
    rating:f64,
    own_hit:f64,
}

fn reserve(spent:i32)->f64{
    [3.0,4.5,7.2,10.0,13.0,100.][spent.clamp(0,5) as usize]
}
impl Path {
    fn new(t:Tank,first:usize,shot:Shot)->Self{
        Self{t,f:0,death:0,first,controls:[4;MAX_DEPTH],shot,value:0.,next:0.,charge:0.,
            hit_by:0,worst:0.,exposure:0.,near:0.,clearance:2.,contact:0.,switches:0.,
            position:0.,progress:0.,rating:0.,own_hit:0.}
    }
    fn same(&self,p:&Self,s:f64)->bool{
        pos(&self.t).dist2(pos(&p.t))<(0.085*s).powi(2) &&
            norm_rot(self.t.rotation-p.t.rotation).abs()<13.
            && self.death==p.death
    }
}

#[derive(Default)]
pub struct Work {
    pub motion:u32,
    pub flight:u32,
    pub pairs:u32,
}

pub struct Branch {
    beam:Vec<Path>,
    missile:Option<Track>,
    best:Path,
    continuation:Option<Path>,
    root:Path,
    response:f64,
    f:usize,
    pub work:Work,
}
pub struct Context<'a>{
    pub scene:&'a Scene,
    pub tracks:&'a [Track],
    pub fc:&'a Forecast,
    pub params:Parameters,
    pub warm:&'a [u8],
    pub initial:f64,
}

impl Context<'_>{
    fn evaluate_step(&self,path:&mut Path,m:usize,shot:Option<&Track>,work:&mut Work){
        let scene=self.scene;
        let s=scene.map.scale;
        let f=path.f+1;
        let opp=&scene.tanks[1];
        let was=path.t;
        path.t=shift(&scene.map,was,m);
        work.motion+=1;
        if f>1 && m!=path.controls[f-2] as usize {path.switches+=1./(1.+f as f64*0.10);}
        path.controls[f-1]=m as u8;
        path.f=f;
        let q=pos(&path.t);
        let discount=14./(13.+f as f64);
        if path.t.hit_something || (m/3!=1 && q.dist2(pos(&was))<(s*0.01).powi(2)){
            path.contact+=discount;
        }else if path.t.wall_sliding{path.contact+=discount*0.13;}
        for b in self.tracks {
            if !b.danger(f,0) {continue;}
            if let Some(p)=b.at(f) {
                let dist=q.dist2(p)/(s*s);
                if dist<0.8 {
                    if dist<0.105 && hit(&path.t,p){
                        path.death=f;
                        return;
                    }
                    let d=dist.sqrt();
                    path.clearance=path.clearance.min(d);
                    path.near=path.near.max(((0.44-d)*5.).max(0.)*discount);
                }
            }
        }
        if let Some(b)=shot {
            if f>1 && b.danger(f-1,0) {
                if let Some(p)=b.at(f-1){
                    if hit(&path.t,p){
                        // This shot may already have been absorbed by the
                        // opponent. Do not assume an uncertain hit saves us.
                        if path.shot.first>=f || path.shot.probability<0.93{
                            path.death=f;return;
                        }
                        path.own_hit=1.-path.shot.probability;
                    }
                    if f<18 && path.shot.probability<0.85 {
                        path.near=path.near.max((0.38-q.distance(p)/s).max(0.)*3.*discount);
                    }
                }
            }
        }
        if !opp.alive{return;}
        if let Some(threats)=self.fc.threats.get(f){
            for th in threats {
                if path.hit_by&th.mask!=0 || !hit(&path.t,th.p) {continue;}
                path.hit_by|=th.mask;
                if path.first%2==1 && path.shot.first<th.fired &&
                    path.shot.covered&(1<<th.movement)!=0 && path.shot.probability>0.90 {continue;}
                let soon=1./(1.+0.075*(f-2) as f64);
                let possible=1./(1.+0.23*(th.fired-1) as f64);
                let risk=possible*soon*(0.8+scene.prior[9].min(0.5))*th.weight;
                path.worst=path.worst.max(risk);
                path.exposure+=risk;
            }
        }
    }

    fn rate(&self,p:&mut Path,work:&mut Work){
        let scene=self.scene;
        let f=p.f;
        let me=&scene.tanks[0];
        let enemy=&scene.tanks[1];
        if p.death>0 {
            // Losing later buys more options on the next real frame. If a
            // trade is the only way out, prefer one to a certain loss.
            let trade=if p.first%2==1 {p.shot.probability*180.}else{0.};
            p.rating=-10000.+(p.death as f64)*20.+trade-p.worst;
            return;
        }
        let s=scene.map.scale;
        let tune=self.params;
        if !enemy.alive {
            p.rating=3.*p.clearance.min(1.)-p.near*4.-p.contact*0.015-p.switches*0.05
                -pos(&p.t).distance(pos(me))/s*0.04;
            return;
        }
        let q=pos(&p.t);
        let see=q.distance(pos(enemy))/s;
        let (d,target,space)=navigation(scene,self.fc,&p.t,f);
        let urgency=if scene.still>10 {1.7} else {1.};
        let progress=(self.initial-d).clamp(-2.,2.);
        let spent=me.bullets_fired+(p.first%2) as i32-(self.fc.refill[0]<=f) as i32;
        let armed=spent<5;
        let enemy_armed=enemy.bullets_fired<5 || self.fc.refill[1]<=f;
        let open=see<3.2 && scene.map.clear(q,pos(enemy));
        let mut location;
        if open {
            let aim=bearing(&p.t,pos(enemy)).abs();
            let foe=bearing(enemy,q).abs();
            let pressing=(foe/65.).min(1.);
            let alignment=(1.-aim/100.).max(0.)+(1.-aim/25.).max(0.)*0.6;
            let threat=(1.-foe/65.).max(0.)*(1.4-see).max(0.);
            location=if armed {
                (2.25-see.min(2.5))*4.0*tune.approach+alignment*3.4-aim*0.018
                +pressing*(2.0-see).max(0.)*1.6-(0.46-see).max(0.)*25.
            } else {see.min(3.)*4.5};
            if enemy_armed {
                let disadvantage=if armed{(aim/75.).min(1.)}else{1.};
                let reserved=if p.first%2==1 && p.shot.probability>0.9 && p.shot.first<5 {0.5}else{1.};
                location-=reserved*(threat*11.+(1.1-see).max(0.)*disadvantage*9.)*tune.danger;
            }
        } else {
            let angle=bearing(&p.t,target).abs();
            location=5.5*progress*urgency*tune.approach-angle*0.019+space*0.14;
            if !armed && enemy_armed {location=space*0.5+d.min(3.5)*2.5;}
        }
        // Compare firing after a short sequence with firing immediately.
        // Planning a future shot is discounted because the target can react.
        if f>1 && f<=16 && (p.first%2==0 || f>2) && armed {
            let range=((f+22) as f64)*0.09+0.8;
            if see<range+1.7 {
                let next=self.fc.assess(scene,&p.t,f,LOOK.min(f+24),&mut work.flight);
                let bonus=if next.returning<=f+2 && next.returning<next.first {0.}
                    else { (next.value*tune.offense-reserve(spent)*tune.ammo).max(0.) };
                let potential=bonus*(4./(6.+f as f64));
                p.next=p.next.max(potential);
            }
        }
        let decay=1./(1.+(0.17*f as f64).powi(2));
        p.progress+=location*decay;
        p.position+=decay;
        let pos_score=p.progress/p.position*2.;
        let gain=if p.first%2==1{p.value+p.next*0.09-p.charge}else{p.next};
        // More covered lines improve a shot, but should never be worth
        // walking into an equally strong return shot.
        let tactical=gain/(1.+gain.max(0.)/21.);
        let cost=(p.worst*6.0+p.exposure.min(4.)*1.1)*tune.danger;
        p.rating=pos_score+tactical-cost-p.contact*0.19-p.switches*0.14
            -p.near*1.4-p.own_hit*65.+p.clearance.min(0.6)*0.28;
        if self.warm.first().is_some_and(|&m|m as usize==p.first/2) {
            p.rating+=0.07;
        }
    }
}

impl Branch {
    pub fn new(cx:&Context,action:usize)->Self {
        let t=cx.scene.tanks[0];
        let invalid=action%2!=0 && (!t.trigger_released || t.bullets_fired>=5 || !cx.scene.tanks[1].alive);
        let mut work=Work::default();
        let mut path=Path::new(t,action,Shot::default());
        let mut missile=None;
        if !invalid {
            cx.evaluate_step(&mut path,action/2,None,&mut work);
            if action%2==1{
                let shot=cx.fc.assess(cx.scene,&path.t,1,LOOK,&mut work.flight);
                path.shot=shot;
                path.value=shot.value*cx.params.offense;
                path.charge=reserve(t.bullets_fired)*cx.params.ammo;
                let b=Bullet::new(0,0,&path.t,cx.scene.map.scale);
                missile=Some(Track::new(b,&cx.scene.map.grid,LIFE));
                work.flight+=LIFE as u32;
            }
            cx.rate(&mut path,&mut work);
        } else {path.rating=NO_SCORE;}
        let dominated=action%2==1 && path.value<path.charge && path.death==0;
        if dominated {path.rating=NO_SCORE;}
        let beam=if invalid || dominated || path.death!=0{vec![]}else{vec![path]};
        let continuation=if cx.warm.first().is_some_and(|&a|a==action as u8/2) && !beam.is_empty() {
            Some(path)
        }else{None};
        let response=if beam.is_empty(){0.}else{duel::reply_cost(cx,path.t,missile.as_ref(),&mut work)};
        Self{beam,missile,best:path,root:path,continuation,response,f:1,work}
    }

    /// A missed single-frame steering change must not turn an escapable
    /// position into a forced loss. Reopen only exhausted early beams, with
    /// much finer diversity and no expensive offensive ranking inside.
    fn rescue(&mut self,cx:&Context,limit:usize,children:&mut Vec<Path>){
        let s=cx.scene.map.scale;
        let mut survivors=vec![self.root];
        let mut candidates=Vec::with_capacity(54);
        for f in 2..=limit{
            candidates.clear();
            for parent in &survivors{
                for m in MOVES{
                    let mut p=*parent;
                    cx.evaluate_step(&mut p,m,self.missile.as_ref(),&mut self.work);
                    if p.death!=0{continue;}
                    let q=pos(&p.t);
                    let mut margin=0.6_f64;
                    for b in cx.tracks.iter().chain(self.missile.iter()){
                        let born=(b.bullet.id==0) as usize;
                        for dt in 0..=3 {
                            let time=f+dt-born;
                            if !b.danger(time,0){continue;}
                            if let Some(x)=b.at(time){
                                let projected=q.towards(pos(&parent.t),-(dt as f64));
                                margin=margin.min(projected.dist2(x)/(s*s)+0.008*dt as f64);
                            }
                        }
                    }
                    p.rating=margin-0.008*p.contact-0.02*p.near-0.01*p.worst;
                    candidates.push(p);
                }
            }
            if candidates.is_empty(){return;}
            candidates.sort_unstable_by(|a,b|b.rating.total_cmp(&a.rating));
            survivors.clear();
            for p in &candidates{
                if survivors.iter().all(|q|pos(&p.t).dist2(pos(&q.t))>(s*0.045).powi(2)
                    ||norm_rot(p.t.rotation-q.t.rotation).abs()>8.){
                    survivors.push(*p);
                    if survivors.len()>=6{break;}
                }
            }
        }
        for mut p in survivors{
            cx.rate(&mut p,&mut self.work);
            children.push(p);
        }
    }
    pub fn deepen(&mut self,cx:&Context,limit:usize,width:usize){
        if self.beam.is_empty() {return;}
        let limit=limit.min(MAX_DEPTH);
        let s=cx.scene.map.scale;
        let mut children=Vec::with_capacity(9*width);
        while self.f<limit {
            let step=match self.f {0..=2=>2,3..=10=>3,11..=23=>4,24..=47=>6,_=>8};
            let end=limit.min(self.f+step);
            children.clear();
            // A survival certificate must never be pruned merely because the
            // next replanning tick uses a different macro-action boundary.
            // Recheck yesterday's route with today's bullets, frame by frame.
            if let Some(mut p)=self.continuation.take() {
                for f in self.f..end {
                    let m=cx.warm.get(f).copied().unwrap_or(4);
                    cx.evaluate_step(&mut p,m as usize,self.missile.as_ref(),&mut self.work);
                    if p.death!=0 {break;}
                }
                if p.death==0 {
                    cx.rate(&mut p,&mut self.work);
                    self.continuation=Some(p);
                    children.push(p);
                }
            }
            for current in self.beam.iter(){
                if current.death>0 {continue;}
                for m in MOVES {
                    let mut path=*current;
                    for _ in self.f..end {
                        cx.evaluate_step(&mut path,m,self.missile.as_ref(),&mut self.work);
                        if path.death>0 {break;}
                    }
                    cx.rate(&mut path,&mut self.work);
                    children.push(path);
                }
            }
            // Reopen the root with long, unbroken evasive manoeuvres before
            // declaring a position lost. Steering for an extra frame can be
            // essential to slip a hull corner past a returning projectile.
            if children.iter().all(|p|p.death>0) && end<=48 {
                for m in MOVES {
                    let mut p=self.root;
                    for _ in 1..end {
                        cx.evaluate_step(&mut p,m,self.missile.as_ref(),&mut self.work);
                        if p.death!=0 {break;}
                    }
                    cx.rate(&mut p,&mut self.work);
                    children.push(p);
                }
                if end<=16 && children.iter().all(|p|p.death>0){
                    self.rescue(cx,end,&mut children);
                }
            }
            children.sort_unstable_by(|a,b|b.rating.total_cmp(&a.rating));
            if let Some(p)=children.first(){self.best=*p;}else{break;}
            self.beam.clear();
            for p in &children {
                if p.death>0{break;}
                if self.beam.iter().all(|old|!p.same(old,s)) {
                    self.beam.push(*p);
                    if self.beam.len()>=width {break;}
                }
            }
            self.f=end;
            if self.beam.is_empty(){break;}
        }
    }

    pub fn record(&mut self,cx:&Context,out:&mut [f64]){
        let scene=cx.scene;
        let p=&self.best;
        out.fill(0.);
        out[0]=p.first as f64;
        out[1]=p.rating-self.response;
        out[2]=p.f as f64;
        out[5]=p.shot.probability;
        out[6]=p.worst;
        out[7]=p.clearance;
        out[8]=p.death as f64;
        out[9]=p.f.min(ROUTE) as f64;
        let mut poses=[scene.tanks[0];LOOK+1];
        for f in 0..p.f {
            out[10+ROUTE*2+f]=p.controls[f] as f64;
            if f<LOOK {
                poses[f+1]=shift(&scene.map,poses[f],p.controls[f] as usize);
                if f<ROUTE {
                    out[10+2*f]=poses[f+1].x;
                    out[11+2*f]=poses[f+1].y;
                }
            }
        }
        if p.rating!=NO_SCORE {
            out[1]-=duel::reply_risk(cx,&poses[..=p.f.min(LOOK)],self.missile.as_ref(),&mut self.work);
            // An aligned tank can keep scoring the same stationary pose
            // forever. Allow a complete 180 degree turn and a short wait
            // before asking for a safe change of position or a real shot.
            if scene.still>22 && scene.tanks[1].alive && p.death==0 && p.first%2==0
                && pos(&poses[1]).dist2(pos(&poses[0]))<(scene.map.scale*0.008).powi(2) {
                out[1]-=((scene.still-22) as f64*0.41).min(9.);
            }
            if p.death==0 && self.missile.is_some(){
                let follow=cx.fc.volley_value(scene,&poses[..=p.f.min(LOOK)],p.shot,&mut self.work.flight);
                out[1]+=follow.min(5.)*0.12;
            }
        }
        out[3]=(self.work.motion+self.work.pairs) as f64;
        out[4]=self.work.flight as f64;
    }
}
