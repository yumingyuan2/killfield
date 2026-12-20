//! Local search process with a persistent pool. The loopback server only
//! forwards public observations. No player input or game seed crosses stdin.
//! Protocol: u32 LE byte length followed by f64 LE words. The fixed-size
//! answer is [action, nodes, fallback, ...best path record].
use kf_engine::infinity::{InfinityAgent, search::{Parameters, MAX_DEPTH, RECORD}, world::{MAX_WORDS, Scene}};
use std::{io::{self, Read, Write},sync::{Arc,mpsc},thread,time::{Duration,Instant}};

const ACTIONS:[usize;18]=[14,12,16,2,0,4,8,6,10,11,7,9,5,1,3,17,13,15];
struct Request{
    view:Vec<f64>,
    warm:Vec<u8>,
    parameters:Parameters,
    depths:Vec<usize>,
    width:usize,
    clock:Option<Instant>,
}
impl Request {
    fn decode(data:&[f64])->Option<Self>{
        if data.len()<9 || !data.iter().all(|x|x.is_finite()){return None;}
        let (n,w,depth,width,ms)=(data[0] as usize,data[1] as usize,data[2] as usize,data[3] as usize,data[4]);
        if n>MAX_WORDS || w>MAX_DEPTH || n+w+9!=data.len() ||
           !(1..=MAX_DEPTH).contains(&depth) || !(1..=64).contains(&width) ||
           !(0.0..=1000.0).contains(&ms) {return None;}
        let view=data[9..9+n].to_vec();
        Scene::decode(&view,None)?;
        let warm=data[9+n..].iter().map(|x|*x as u8).collect();
        let mut depths:Vec<_>=[12,24,48,96].into_iter().filter(|&v|v<depth).collect();
        depths.push(depth);
        Some(Self{view,warm,depths,width,parameters:Parameters::from_slice(&data[5..9]),
            clock:if ms==0.{None}else{Some(Instant::now()+Duration::from_secs_f64(ms/1000.))}})
    }
    fn expired(&self)->bool{self.clock.is_some_and(|d|Instant::now()>=d)}
}

struct Report{
    stage:usize,
    count:usize,
    nodes:u64,
    best:[f64;RECORD],
}
impl Default for Report {
    fn default()->Self{
        let mut best=[0.;RECORD]; best[1]=f64::NEG_INFINITY;
        Self{stage:0,count:0,nodes:0,best}
    }
}
impl Report{
    fn add(&mut self,r:&[f64;RECORD]) {
        if r[1]>self.best[1] || (r[1]==self.best[1] && r[0]<self.best[0]) {self.best=*r;}
    }
}
struct Job{
    tasks:Vec<usize>,
    req:Arc<Request>,
    answers:mpsc::Sender<Report>,
}
struct Pool{workers:Vec<mpsc::Sender<Job>>}

impl Pool{
    fn new(threads:usize)->Self{
        let workers=(0..threads).map(|i|{
            let (tx,rx)=mpsc::channel::<Job>();
            thread::Builder::new().name(format!("infinity-{i}")).spawn(move||{
                let mut agent=InfinityAgent::default();
                while let Ok(job)=rx.recv() {
                    let r=&job.req;
                    if r.expired() || !agent.load(&r.view,r.parameters,&r.warm) {continue;}
                    'stages: for (stage,&depth) in r.depths.iter().enumerate(){
                        let mut report=Report{stage,..Report::default()};
                        for &a in &job.tasks {
                            if r.expired(){break 'stages;}
                            let mut row=[0.;RECORD];
                            agent.run(a,depth,r.width,&mut row);
                            report.count+=1;
                            report.nodes+=row[3] as u64;
                            report.add(&row);
                        }
                        if job.answers.send(report).is_err(){break;}
                    }
                }
            }).expect("start planner thread");
            tx
        }).collect();
        Self{workers}
    }
    fn decide(&self,req:Request)->[f64;RECORD+3] {
        let r=Arc::new(req);
        let fire=r.view[27]!=0. && r.view[31]!=0.;
        let actions=&ACTIONS[..if fire{18}else{9}];
        let n=self.workers.len().min(actions.len());
        let (tx,rx)=mpsc::channel::<Report>();
        for i in 0..n {
            let tasks=actions.iter().skip(i).step_by(n).copied().collect();
            self.workers[i].send(Job{tasks,req:Arc::clone(&r),answers:tx.clone()}).expect("planner failed");
        }
        drop(tx);
        let mut stages:Vec<_>=r.depths.iter().map(|_|Report::default()).collect();
        loop {
            let reply=match r.clock {
                None=>rx.recv().ok(),
                Some(stop)=>rx.recv_timeout(stop.saturating_duration_since(Instant::now())).ok()
            };
            let Some(part)=reply else{break;};
            let stage=&mut stages[part.stage];
            stage.count+=part.count;
            stage.nodes+=part.nodes;
            stage.add(&part.best);
            if part.stage+1==r.depths.len() && stage.count==actions.len() {break;}
        }
        let mut out=[0.;RECORD+3];
        out[0]=-1.;
        if let Some(result)=stages.iter().rev().find(|v|v.count==actions.len()){
            out[0]=result.best[0];
            out[1]=result.nodes as f64;
            out[3..].copy_from_slice(&result.best);
        }
        out
    }
}
fn main()->io::Result<()> {
    let threads=std::env::args().nth(1).and_then(|s|s.parse::<usize>().ok()).unwrap_or(14).clamp(1,18);
    let pool=Pool::new(threads);
    let mut input=io::stdin().lock();
    let mut output=io::stdout().lock();
    let mut header=[0;4];
    while input.read_exact(&mut header).is_ok() {
        let bytes=u32::from_le_bytes(header) as usize;
        if bytes>(MAX_WORDS+MAX_DEPTH+9)*8 || bytes%8!=0 {return Err(io::ErrorKind::InvalidData.into());}
        let mut packet=vec![0;bytes]; input.read_exact(&mut packet)?;
        let words:Vec<_>=packet.chunks_exact(8).map(|v|f64::from_le_bytes(v.try_into().unwrap())).collect();
        let result=if let Some(r)=Request::decode(&words) {pool.decide(r)} else {[-1.;RECORD+3]};
        for v in result { output.write_all(&v.to_le_bytes())?; }
        output.flush()?;
    }
    Ok(())
}
