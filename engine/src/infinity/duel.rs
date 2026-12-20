//! Resolve simultaneous volleys without cloning a game per action pair.
//! Tank motion is independent and projectiles do not collide with each
//! other. With two targets at most one earlier interception can change
//! the second death. Keep the first two distinct rays per target.
use super::{forecast::LOOK, search::{Context,Work}, world::*};
use crate::{constants::SETTLEMENT_FRAMES,game::Tank};

const NEVER:usize=usize::MAX;
const NONE:(usize,usize)=(NEVER,NEVER);
const RESPONSE:usize=8;

#[derive(Clone, Copy)]
struct Hits {
    first:(usize,usize),
    second:(usize,usize),
}

impl Hits {
    fn new()->Self{Self{first:NONE,second:NONE}}
    fn add(&mut self,poses:&[Tank],b:&Track,slot:usize,delay:usize){
        let end=poses.len().min(self.second.0.saturating_add(1));
        for f in delay+b.skip..end {
            if b.hit(f-delay,&poses[f]){
                let event=(f,slot);
                if event<self.first {
                    self.second=self.first;
                    self.first=event;
                }else if event<self.second {self.second=event;}
                return;
            }
        }
    }
    fn live(poses:&[Tank],tracks:&[Track],shot:Option<&Track>)->Self {
        let mut result=Self::new();
        for (i,b) in tracks.iter().enumerate(){result.add(poses,b,i,0);}
        if let Some(b)=shot{result.add(poses,b,MAX_BULLETS,1);}
        result
    }
    fn after(self,other:Self)->usize {
        if self.first.1==other.first.1 && self.first.0>other.first.0 {
            self.second.0
        }else{self.first.0}
    }
}

#[derive(Debug,PartialEq)]
struct Volley {
    us:usize,
    them:usize,
    /// Tick that would assign points if no more shots were fired.
    finish:usize,
}

fn resolve(us:Hits,them:Hits)->Volley {
    let mut us_at=us.after(them);
    let mut them_at=them.after(us);
    let first=us_at.min(them_at);
    let freeze=first.saturating_add(SETTLEMENT_FRAMES as usize);
    // Scoring runs before motion. A second kill before the freeze restarts
    // the timer. A collision on the freeze tick no longer counts.
    if them_at>=freeze{them_at=NEVER;}
    if us_at>=freeze{us_at=NEVER;}
    let last=if us_at==NEVER||them_at==NEVER{first}else{us_at.max(them_at)};
    Volley{us:us_at,them:them_at,finish:last.saturating_add(SETTLEMENT_FRAMES as usize)}
}

/// How many safe replies remain after seeing the opponent's shot? A
/// speculative trajectory that would get hit is not equivalent to a shot
/// that closes *every* exit. Re-plan only after the muzzle becomes visible.
pub fn reply_cost(cx:&Context,first:Tank,shot:Option<&Track>,work:&mut Work)->f64{
    let fc=cx.fc;
    let s=cx.scene;
    if fc.current.is_empty() || pos(&first).dist2(pos(&s.tanks[1]))>(1.96*s.map.scale).powi(2){return 0.;}
    let mut options=Vec::with_capacity(9);
    for m in MOVES{
        let mut poses=[first;RESPONSE+1];
        for f in 2..=RESPONSE{
            poses[f]=shift(&s.map,poses[f-1],m);
            work.motion+=1;
        }
        let hits=Hits::live(&poses,cx.tracks,shot);
        options.push((poses,hits));
    }
    let mut cost:f64=0.;
    let mut expected=0.;
    for (i,round) in fc.current.iter().enumerate(){
        let enemy=&fc.trails[i].poses[..=RESPONSE];
        let mut their_hits=Hits::live(enemy,cx.tracks,shot);
        their_hits.add(enemy,round,MAX_BULLETS+1,1);
        let mut best=0;
        let mut denied=0.;
        for (poses,hits) in &options{
            let mut impact=*hits;
            impact.add(poses,round,MAX_BULLETS+1,1);
            let pair=resolve(impact,their_hits);
            best=best.max(pair.us);
            if pair.us<=RESPONSE {denied+=2./pair.us as f64;}
        }
        let penalty=match best { 2=>105.,3=>66.,4=>41.,5=>23.,6=>12.,7=>7.,8=>4.,_=>0. }+denied*0.5;
        // A near-impossible first move must not set the worst-case cost at
        // full strength. `expected` already applies the prior; this keeps the
        // max term in the same probability units.
        cost=cost.max(penalty*(s.prior[i]*3.5).min(1.));
        expected+=s.prior[i]*penalty;
    }
    (cost*0.68+expected*0.32)*cx.params.danger
}

/// Evaluate the chosen line against all root replies, with and without
/// firing. Neither a trajectory hit nor a first kill is a confirmed win.
pub fn reply_risk(cx:&Context,poses:&[Tank],shot:Option<&Track>,work:&mut Work)->f64{
    let fc=cx.fc;
    if fc.trails.is_empty(){return 0.;}
    let n=poses.len().min(LOOK+1);
    let me=Hits::live(&poses[..n],cx.tracks,shot);
    let mut worst:f64=0.;
    let mut expected=0.;
    for (i,tr) in fc.trails[..9].iter().enumerate(){
        let enemy=&tr.poses[..n];
        let them=Hits::live(enemy,cx.tracks,shot);
        let quiet=resolve(me,them);
        work.pairs+=1;
        if let Some(b)=fc.current.get(i){
            let mut a=me;
            a.add(&poses[..n],b,MAX_BULLETS+1,1);
            let mut e=them;
            e.add(enemy,b,MAX_BULLETS+1,1);
            let volley=resolve(a,e);
            work.pairs+=1;
            if volley.us>=quiet.us {continue;}
            let k=volley.us as f64;
            let risk=1./(1.+((k-1.)/4.).powi(2));
            expected+=cx.scene.prior[i]*risk;
            worst=worst.max(risk*(cx.scene.prior[i]*3.5).min(1.));
        }
    }
    (worst*1.1+expected*1.8)*cx.params.danger
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interception_and_shared_hit() {
        let me=Hits{first:(7,2),second:(12,3)};
        let them=Hits{first:(5,2),second:NONE};
        assert_eq!(resolve(me,them),Volley{us:12,them:5,finish:87});
        assert_eq!(resolve(them,them),Volley{us:5,them:5,finish:80});
        let last=Hits{first:(80,3),second:NONE};
        assert_eq!(resolve(last,them),Volley{us:NEVER,them:5,finish:80});
    }
}




