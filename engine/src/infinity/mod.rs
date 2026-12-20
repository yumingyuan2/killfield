//! Infinity: pure geometry, short-term public statistics and adversarial
//! receding-horizon control. No model weights, no controller or RNG access.
pub mod forecast;
mod duel;
pub mod search;
pub mod world;
#[cfg(feature="infinity_g2")]
mod rollout;
#[cfg(feature="infinity_g3")]
mod tactical;
#[cfg(all(feature="infinity_g3",target_arch="wasm32"))]
mod neural;
#[cfg(test)]
mod tests;

use crate::game::Game;
use forecast::{Forecast,navigation};
use search::{Branch,Context,Parameters,MAX_DEPTH};
use world::*;

#[derive(Clone, Default)]
pub struct Observer {
    memory:[Memory;2],
    pub view:Vec<f64>,
}
impl Observer {
    pub fn read(&mut self,g:&Game,seat:usize,adaptive:bool)->&[f64]{
        let mem=&mut self.memory[seat];
        mem.update(g,seat,adaptive);
        snapshot(g,seat,mem,&mut self.view);
        &self.view
    }
}

#[derive(Default)]
pub struct InfinityAgent {
    scene:Option<Scene>,
    tracks:Vec<Track>,
    forecast:Option<Forecast>,
    roots:[Option<Branch>;18],
    initial:f64,
    params:Parameters,
    warm:Vec<u8>,
}
impl InfinityAgent {
    pub fn load(&mut self,data:&[f64],params:Parameters,warm:&[u8])->bool {
        let Some(scene)=Scene::decode(data,self.scene.as_ref().map(|s|&s.map)) else{return false;};
        let mut old=std::mem::take(&mut self.tracks);
        if !self.scene.as_ref().is_some_and(|s| s.round==scene.round &&
            s.frame<scene.frame && std::sync::Arc::ptr_eq(&s.map,&scene.map)){old.clear();}
        self.tracks=scene.bullets.iter().map(|&b|{
            if let Some(i)=old.iter().position(|t|t.bullet.id==b.id) {
                let mut t=old.swap_remove(i);
                if t.reuse(b){return t;}
            }
            Track::new(b,&scene.map.grid,LIFE)
        }).collect();
        self.params=params;
        self.warm.clear();
        self.warm.extend(warm.iter().copied().take(MAX_DEPTH).filter(|&x|x<9));
        self.scene=Some(scene);
        self.roots.fill_with(||None);
        self.forecast=None;
        true
    }

    /// A bounded, same-frame result is available before starting the workers.
    /// Avoid a colliding first move even if every deeper search misses budget.
    pub fn fallback(&self)->usize {
        let Some(s)=&self.scene else{return 8;};
        if !s.tanks[0].alive {return 8;}
        let mut best=(f64::NEG_INFINITY,8);
        let scale=s.map.scale;
        // Recheck the previous evasive sequence as well as held controls.
        // This is a new evaluation, so a new bullet can invalidate it.
        for i in 0..MOVES.len()+usize::from(!self.warm.is_empty()) {
            let held=MOVES.get(i).copied();
            let m=held.unwrap_or_else(||self.warm[0] as usize);
            let mut t=s.tanks[0];
            let mut d:f64=2.;
            let mut safe=0;
            let mut wall=0.;
            'path: for f in 1..=8 {
                let control=held.unwrap_or_else(||self.warm.get(f-1).copied().unwrap_or(4) as usize);
                t=shift(&s.map,t,control);
                if t.hit_something {wall+=1.;}
                for b in &self.tracks {
                    if !b.danger(f,0){continue;}
                    if let Some(p)=b.at(f) {
                        if hit(&t,p){break 'path;}
                        d=d.min(pos(&t).distance(p)/scale);
                    }
                }
                safe=f;
            }
            let mut value=100.*safe as f64+d.min(0.65)*3.-wall*0.04;
            if s.tanks[1].alive{
                value+=(pos(&s.tanks[0]).distance(pos(&s.tanks[1]))-pos(&t).distance(pos(&s.tanks[1])))/scale;
                value-=bearing(&t,pos(&s.tanks[1])).abs()*0.005;
            } else if m==4 {value+=0.25;}
            if self.warm.first().copied()==Some(m as u8) {value+=0.21;}
            if value>best.0 {best=(value,m*2);}
        }
        best.1
    }

    pub fn prepare(&mut self){
        let Some(s)=&self.scene else{return;};
        if self.forecast.is_none(){
            let f=Forecast::build(s,&self.tracks,forecast::LOOK);
            self.initial=navigation(s,&f,&s.tanks[0],0).0;
            self.forecast=Some(f);
        }
    }
    pub fn run(&mut self,action:usize,depth:usize,width:usize,out:&mut [f64]){
        self.prepare();
        let scene=self.scene.as_ref().expect("load a public position first");
        let cx=Context{scene,tracks:&self.tracks,fc:self.forecast.as_ref().unwrap(),
            params:self.params,warm:&self.warm,initial:self.initial};
        let b=self.roots[action].get_or_insert_with(||Branch::new(&cx,action));
        let depth=if scene.remaining>=0 {depth.min((scene.remaining-1).max(1) as usize)}else{depth};
        b.deepen(&cx,depth,width.clamp(1,64));
        b.record(&cx,out);
    }
    /// A variable-size drawing buffer is only produced when the overlay is on.
    /// Each track is a polyline with integer flight times, including every wall
    /// bounce. Enemy paths are hypotheses. They never feed actions to a tank.
    pub fn trace(&mut self,out:&mut Vec<f64>){
        let Some(s)=self.scene.as_ref()else{return;};
        out.clear();
        out.push(self.tracks.len() as f64);
        for b in &self.tracks {
            let n=b.points.len()-b.start;
            out.extend_from_slice(&[b.bullet.owner as f64,n as f64]);
            for p in &b.points[b.start..] {out.push(p.x);out.push(p.y);}
        }
        if !s.tanks[1].alive {out.push(0.);return;}
        out.push(9.);
        for m in 0..9{
            let route=forecast::project(s,&self.tracks,m);
            out.extend_from_slice(&[route.weight,route.death.min(24) as f64]);
            for p in &route.poses[1..=route.death.min(24)] {out.push(p.x);out.push(p.y);}
        }
    }
}

#[cfg(target_arch="wasm32")]
mod abi {
    use super::*;
    use super::search::RECORD;
    struct Planner{
        agent:InfinityAgent,
        input:[f64;MAX_WORDS+MAX_DEPTH+4],
        result:[f64;RECORD],
        overlay:Vec<f64>,
    }
    #[no_mangle]
    pub extern "C" fn inf_new()->usize{
        Box::into_raw(Box::new(Planner{agent:InfinityAgent::default(),input:[0.;MAX_WORDS+MAX_DEPTH+4],
            result:[0.;RECORD],overlay:Vec::new()})) as usize
    }
    #[no_mangle]
    pub unsafe extern "C" fn inf_free(p:usize){drop(Box::from_raw(p as *mut Planner));}
    #[no_mangle]
    pub extern "C" fn inf_record_len()->usize{RECORD}
    #[no_mangle]
    pub unsafe extern "C" fn inf_input(p:usize)->*mut f64{(*(p as *mut Planner)).input.as_mut_ptr()}
    #[no_mangle]
    pub unsafe extern "C" fn inf_load(p:usize,n:usize,w:usize)->u32{
        let p=&mut *(p as *mut Planner);
        if n>MAX_WORDS || w>MAX_DEPTH{return 0;}
        let tune=Parameters::from_slice(&p.input[n..n+4]);
        let warm:Vec<_>=p.input[n+4..n+4+w].iter().map(|v|*v as u8).collect();
        p.agent.load(&p.input[..n],tune,&warm) as u32
    }
    #[no_mangle]
    pub unsafe extern "C" fn inf_fallback(p:usize)->usize{(*(p as *mut Planner)).agent.fallback()}
    #[no_mangle]
    pub unsafe extern "C" fn inf_search(p:usize,action:usize,depth:usize,width:usize)->*const f64{
        let p=&mut *(p as *mut Planner);
        p.agent.run(action.min(17),depth,width,&mut p.result);
        p.result.as_ptr()
    }
    #[no_mangle]
    pub unsafe extern "C" fn inf_trace(p:usize)->*const f64{
        let p=&mut *(p as *mut Planner);
        p.agent.trace(&mut p.overlay);p.overlay.as_ptr()
    }
    #[no_mangle]
    pub unsafe extern "C" fn inf_trace_len(p:usize)->usize{(*(p as *mut Planner)).overlay.len()}
}
