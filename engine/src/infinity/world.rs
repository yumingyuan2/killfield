//! Public board view, independent of the controller that happens to be playing.
//! The wire representation contains only doubles. Walls change once per round,
//! so rebuilding the navigation graph is off the per-frame hot path.
use crate::constants as c;
use crate::game::{advance_projectile, advance_tank, norm_rot, Bullet, Game, Tank};
use crate::maze::{build_wall_segments, Maze, WallGrid};
use std::collections::VecDeque;
use std::sync::Arc;

pub const MAX_WORDS: usize = 384;
pub const OBS_VERSION: f64 = 1.0;
pub const MAX_CELLS: usize = 120;
pub const LIFE: usize = c::BULLETLIFETIME as usize;
pub const MAX_BULLETS: usize = c::SETTINGS_MAX_BULLETS * 2;
pub const MOVES: [usize;9] = [7,6,8,1,0,2,4,3,5];

#[derive(Clone, Copy, Default, Debug)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}
impl Point {
    pub fn dist2(self, p: Point) -> f64 { (self.x-p.x).powi(2)+(self.y-p.y).powi(2) }
    pub fn distance(self, p: Point) -> f64 { self.dist2(p).sqrt() }
    pub fn towards(self, p: Point, w: f64) -> Self {
        Self{x:self.x+(p.x-self.x)*w,y:self.y+(p.y-self.y)*w}
    }
}
pub fn pos(t:&Tank)->Point { Point{x:t.x,y:t.y} }
pub fn bearing(t:&Tank,p:Point)->f64 {
    norm_rot((p.y-t.y).atan2(p.x-t.x) / c::DEG + 90.0 - t.rotation)
}
pub fn set_move(t:&mut Tank,m:usize) {
    t.forward=m>=6;
    t.backup=m<3;
    t.turn_left=m%3==0;
    t.turn_right=m%3==2;
}
pub fn shift(map:&Arena,mut t:Tank,m:usize)->Tank {
    set_move(&mut t,m);
    advance_tank(&map.grid,map.scale,t)
}

#[derive(Clone)]
pub struct Arena {
    pub grid: WallGrid,
    pub scale: f64,
    pub w: usize,
    pub h: usize,
    pub bits: Vec<u8>,
    pub centers: Vec<Point>,
    pub exits: Vec<Vec<usize>>,
    pub distances: Vec<[u8;MAX_CELLS]>,
}

impl Arena {
    pub fn new(w:usize,h:usize,scale:f64,bits:Vec<u8>)->Self {
        let maze=Maze{w,h,cells:bits.iter().map(|&p|[1,p&1,(p>>1)&1]).collect()};
        let walls=build_wall_segments(&maze,scale);
        // Small buckets mean most point tests see an empty slice.
        let grid=WallGrid::new(&walls,(scale/16.).floor(),scale/6.);
        let mut exits=vec![Vec::new();w*h];
        let mut centers=Vec::with_capacity(w*h);
        for i in 0..w*h {
            let (x,y)=((i/h) as i64,(i%h) as i64);
            centers.push(Point{x:(x as f64+0.5)*scale,y:(y as f64+0.5)*scale});
            if x>0 && maze.v_open(x,y) {exits[i].push(i-h);}
            if x+1<w as i64 && maze.v_open(x+1,y) {exits[i].push(i+h);}
            if y>0 && maze.h_open(x,y-1) {exits[i].push(i-1);}
            if y+1<h as i64 && maze.h_open(x,y) {exits[i].push(i+1);}
        }
        let mut distances=vec![[255;MAX_CELLS];w*h];
        for (i,row) in distances.iter_mut().enumerate(){
            let mut wave=VecDeque::from([i]); row[i]=0;
            while let Some(j)=wave.pop_front(){
                for &k in &exits[j] { if row[k]==255 {row[k]=row[j]+1;wave.push_back(k);} }
            }
        }
        Self{w,h,bits,scale,grid,centers,exits,distances}
    }
    #[inline]
    pub fn cell(&self,p:Point)->usize {
        ((p.x/self.scale) as usize).min(self.w-1)*self.h+((p.y/self.scale) as usize).min(self.h-1)
    }
    pub fn clear(&self,a:Point,b:Point)->bool {
        let count=(a.distance(b)/(self.scale*0.07)).ceil() as usize;
        (1..count).all(|i|{let p=a.towards(b,i as f64/count as f64); !self.grid.hit(p.x,p.y)})
    }
}

/// A short, decayed frequency table. Its only evidence is observed displacement
/// and newly visible muzzle rounds. An opponent can release a held trigger
/// without moving, so we never consume their private trigger latch.
#[derive(Clone, Default)]
pub struct Memory {
    previous: Option<(i32,i64,Tank,Tank,u32)>,
    histogram: [[f64;10];12],
    prev_move: usize,
    pub prior:[f64;10],
    pub motion:[f64;3],
    pub still: i32,
}
fn context(me:&Tank,enemy:&Tank,scale:f64)->usize {
    let d=pos(me).distance(pos(enemy))/scale;
    (if d<1.6{0}else if d<3.5{4}else{8})
      +2*(bearing(enemy,pos(me)).abs()<30.) as usize
      +(bearing(me,pos(enemy)).abs()<30.) as usize
}
impl Memory {
    pub fn update(&mut self,g:&Game,seat:usize,adaptive:bool) {
        let me=&g.tanks[seat];let them=&g.tanks[1-seat];
        let mut observed_fire=false;
        let last_id=g.bullets.iter().map(|b|b.id).max().unwrap_or(0);
        if let Some((round,frame,prev,old,id))=self.previous {
            if round==g.round_number && frame==g.frame {return;}
            if round!=g.round_number || frame+1!=g.frame {
                *self=Self::default();
                self.prev_move=4;
            } else {
                let dx=them.x-old.x;let dy=them.y-old.y;
                let turn=norm_rot(them.rotation-old.rotation);
                self.motion=[dx,dy,turn];
                let a=((them.rotation-turn*0.5)-90.)*c::DEG;
                let v=(dx*a.cos()+dy*a.sin())/g.scale;
                let movement=if v>0.015{6}else if v< -0.015{0}else{3};
                self.prev_move=movement+if turn>4.{2}else if turn< -4.{0}else{1};
                observed_fire=g.bullets.iter().any(|b|b.owner!=seat && b.id>id && b.lifetime==c::BULLETLIFETIME);
                let hist=&mut self.histogram[context(&prev,&old,g.scale)];
                for n in hist.iter_mut(){*n*=0.94;}
                hist[self.prev_move]+=1.;
                hist[9]+=observed_fire as i32 as f64;
                self.still=if pos(me).distance(pos(&prev))<g.scale*0.008 {self.still+1} else {0};
            }
        } else { self.prev_move=4; }
        let counts=&self.histogram[context(me,them,g.scale)];
        let mut prior=[0.;10];
        for i in 0..9{
            let baseline=[0.32,0.72,0.32,0.38,0.7,0.38,0.8,2.8,0.8][i];
            prior[i]=baseline+if i==self.prev_move{6.}else{0.}
                +if adaptive{counts[i]*0.65}else{0.};
        }
        let sum=prior[..9].iter().sum::<f64>();
        for p in &mut prior[..9]{*p/=sum;}
        prior[9]=if observed_fire{0.}else if adaptive{(1.5+counts[9])/(10.+counts[..9].iter().sum::<f64>())}else{0.15};
        self.prior=prior;
        self.previous=Some((g.round_number,g.frame,*me,*them,last_id));
    }
}

pub fn snapshot(g:&Game,seat:usize,mem:&Memory,out:&mut Vec<f64>) {
    out.clear();
    let m=&g.maze;
    out.extend_from_slice(&[OBS_VERSION,m.w as f64,m.h as f64,g.scale,
        (g.frame-g.round_start_frame) as f64,g.round_number as f64,
        if g.alive_count<2{(g.end_count-c::NUMBEROFFRAMESFROZEN).max(0) as f64}else{-1.},
        g.bullets.len() as f64,mem.still as f64]);
    out.extend_from_slice(&mem.motion);
    out.extend_from_slice(&mem.prior);
    for s in [seat,1-seat] {
        let t=&g.tanks[s];
        let released=if s==seat{t.trigger_released}else{
            !g.bullets.iter().any(|b| b.owner==s && b.lifetime==c::BULLETLIFETIME)
        };
        out.extend_from_slice(&[t.x,t.y,t.rotation,t.alive as u8 as f64,
            (g.settings_max_bullets-t.bullets_fired).clamp(0,5) as f64,
            (released && g.weapon_ready(s)) as u8 as f64]);
    }
    for b in &g.bullets{
        out.extend_from_slice(&[b.id as f64,(b.owner!=seat) as u8 as f64,b.x,b.y,b.x_speed,b.y_speed,
            b.lifetime as f64,b.has_bounced as u8 as f64,b.just_created as u8 as f64,b.injected as u8 as f64]);
    }
    out.extend(m.cells.iter().map(|p|(p[1]+p[2]*2) as f64));
}

#[derive(Clone)]
pub struct Scene {
    pub map:Arc<Arena>,
    pub tanks:[Tank;2],
    pub frame:i32,
    pub round:i32,
    pub remaining:i32,
    pub bullets:Vec<Bullet>,
    pub motion:[f64;3],
    pub prior:[f64;10],
    pub still:i32,
}
impl Scene {
    pub fn decode(v:&[f64],cached:Option<&Arc<Arena>>)->Option<Self>{
        if v.len()<34 || v.len()>MAX_WORDS || v[0]!=OBS_VERSION || !v.iter().all(|x| x.is_finite() && x.abs()<=4294967296.) {return None;}
        let (w,h,s,n)=(v[1] as usize,v[2] as usize,v[3],v[7] as usize);
        if !(1..=12).contains(&w) || !(1..=10).contains(&h) || !(1.0..=400.0).contains(&s)
            || n>MAX_BULLETS || v.len()!=34+w*h+n*10
            || [1,2,4,5,6,7,8].iter().any(|&i|v[i].fract()!=0.)
            || v[12..22].iter().any(|p|!(0.0..=1.0).contains(p))
            || v[34+n*10..].iter().any(|p|p.fract()!=0. || !(0.0..=3.0).contains(p))
            {return None;}
        let bounded=|x:f64,y:f64|(-s..=(w+1) as f64*s).contains(&x) &&
            (-s..=(h+1) as f64*s).contains(&y);
        let flag=|x:f64|x==0.||x==1.;
        for p in v[22..34].chunks_exact(6) {
            if !bounded(p[0],p[1])||p[2].abs()>360.||!flag(p[3])||!flag(p[5])||
               !(0.0..=5.).contains(&p[4])||p[4].fract()!=0.{return None;}
        }
        let bits:Vec<_>=v[34+n*10..].iter().map(|p|*p as u8).collect();
        let map=if let Some(a)=cached.filter(|a|a.w==w && a.h==h && a.scale==s && a.bits==bits){
            Arc::clone(a)
        }else{Arc::new(Arena::new(w,h,s,bits))};
        let tanks=std::array::from_fn(|i|{
            let p=&v[22+i*6..];
            Tank{number:i,x:p[0],y:p[1],rotation:p[2],alive:p[3]!=0.,
                forward_speed:c::TANK_FORWARD_SPEED_BASE*(s/50.),backup_speed:c::TANK_BACKUP_SPEED_BASE*(s/50.),
                turn_speed:c::TANK_TURN_SPEED,display_scale:c::TANK_DISPLAY_SCALE_FACTOR*s,
                trigger_released:p[5]!=0.,bullets_fired:5-(p[4] as i32).clamp(0,5),..Tank::default()}
        });
        let mut bullets=Vec::with_capacity(n);
        for p in v[34..34+n*10].chunks_exact(10) {
            if !(1.0..=LIFE as f64).contains(&p[6]) || p[6].fract()!=0. ||
                !flag(p[1])||!flag(p[7])||!flag(p[8])||!flag(p[9])||
                p[2].abs()>40.*s||p[3].abs()>40.*s||p[4].abs()>s||p[5].abs()>s {return None;}
            bullets.push(Bullet{id:p[0] as u32,owner:p[1] as usize,x:p[2],y:p[3],x_speed:p[4],y_speed:p[5],
                lifetime:p[6] as i32,has_bounced:p[7]!=0.,just_created:p[8]!=0.,injected:p[9]!=0.,..Bullet::default()});
        }
        Some(Self{map,tanks,frame:v[4] as i32,round:v[5] as i32,remaining:v[6] as i32,bullets,
            still:v[8] as i32,motion:v[9..12].try_into().ok()?,prior:v[12..22].try_into().ok()?})
    }
}

/// A potential path without tank interception. The first point is always
/// the firing/current pose. Test for tank hits only from the next moving tick.
#[derive(Clone)]
pub struct Track {
    pub bullet:Bullet,
    pub points:Vec<Point>,
    pub bounce:usize,
    pub skip:usize,
    pub start:usize,
}
impl Track {
    pub fn new(b:Bullet,grid:&WallGrid,limit:usize)->Self{
        let mut state=b;
        let length=limit.min(b.lifetime as usize);
        let mut points=Vec::with_capacity(length+2);
        let mut bounce=if b.has_bounced{0}else{usize::MAX};
        points.push(Point{x:b.x,y:b.y});
        if b.just_created {points.push(points[0]);}
        for _ in 0..length {
            if advance_projectile(grid,&mut state)>0 {bounce=bounce.min(points.len());}
            points.push(Point{x:state.x,y:state.y});
        }
        Self{bullet:b,bounce,points,skip:1+b.just_created as usize,start:0}
    }
    pub fn reuse(&mut self,b:Bullet)->bool {
        if self.bullet.id!=b.id || self.bullet.owner!=b.owner || b.just_created {return false;}
        let diff=self.bullet.lifetime-b.lifetime;
        if diff<0{return false;}
        let i=self.start+diff as usize+self.bullet.just_created as usize;
        if self.points.get(i).is_some_and(|p|p.x==b.x && p.y==b.y) &&
            (i>=self.bounce)==b.has_bounced && self.bullet.x_speed.abs()==b.x_speed.abs() &&
            self.bullet.y_speed.abs()==b.y_speed.abs() {
            self.start=i;self.bullet=b;self.skip=1;true
        } else {false}
    }
    #[inline]
    pub fn at(&self,frame:usize)->Option<Point>{self.points.get(self.start+frame).copied()}
    #[inline]
    pub fn danger(&self,frame:usize,seat:usize)->bool {
        frame>=self.skip && (self.bullet.owner!=seat || (!self.bullet.injected && self.start+frame>=self.bounce))
    }
    #[inline]
    pub fn hit(&self,frame:usize,t:&Tank)->bool {
        self.danger(frame,t.number) && self.at(frame).is_some_and(|p|hit(t,p))
    }
}
#[inline]
pub fn hit(t:&Tank,p:Point)->bool{
    let r=t.display_scale*56.;
    (p.x-t.x).abs()<=r && (p.y-t.y).abs()<=r && t.point_in_shape(p.x,p.y)
}
