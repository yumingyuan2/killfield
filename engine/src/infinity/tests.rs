use super::*;
use crate::{duel::apply_duel_action,game::{Bullet,advance_projectile},constants as c};

fn observe(g:&Game,seat:usize)->Scene {
    Scene::decode(Observer::default().read(g,seat,true),None).unwrap()
}

#[test]
fn public_view_ignores_future_controls_and_private_trigger() {
    let mut game=Game::new(9182,2);
    for seat in 0..2 {
        let reference=Observer::default().read(&game,seat,true).to_vec();
        for a in 0..18 {
            apply_duel_action(&mut game,1-seat,a);
            game.tanks[1-seat].trigger_released=a%2==1;
            game.rng.random();
            assert_eq!(reference,Observer::default().read(&game,seat,true));
        }
    }
}

#[test]
fn adaptation_is_public_per_round_and_idempotent() {
    let mut game=Game::new(910,2);
    let mut observer=Observer::default();
    let mut fixed=Observer::default();
    for _ in 0..16 {
        observer.read(&game,0,true);
        fixed.read(&game,0,false);
        apply_duel_action(&mut game,1,8);
        game.step();
    }
    let a=observer.read(&game,0,true).to_vec();
    let b=fixed.read(&game,0,false);
    assert!(a[16]>b[16]);
    assert_eq!(a,observer.read(&game,0,true));
    assert_eq!(&a[..12],&b[..12]);
    assert_eq!(&a[22..],&b[22..]);
    game.setup_battle();
    assert_eq!(observer.read(&game,0,true),Observer::default().read(&game,0,true));
}

#[test]
fn predictions_match_every_motion_and_firing_pose_on_both_sides() {
    for seed in [18,271,6033,21879,327676]{
        let mut game=Game::new(seed,2);
        for f in 0..38 {
            for seat in 0..2 {
                let scene=observe(&game,seat);
                for a in 0..18 {
                    let mut actual=game.clone();
                    apply_duel_action(&mut actual,seat,a);
                    let t=shift(&scene.map,scene.tanks[0],(a/2) as usize);
                    actual.step();
                    let other=&actual.tanks[seat];
                    assert_eq!((t.x,t.y,t.rotation,t.hit_something,t.wall_sliding),
                        (other.x,other.y,other.rotation,other.hit_something,other.wall_sliding));
                    if a%2!=0 {
                        let shot=Bullet::new(0,0,&t,game.scale);
                        let live=&actual.bullets[0];
                        assert_eq!((shot.x,shot.y,shot.x_speed,shot.y_speed),
                            (live.x,live.y,live.x_speed,live.y_speed));
                    }
                }
            }
            apply_duel_action(&mut game,0,if f%12<9{14}else{12});
            apply_duel_action(&mut game,1,if f%8<4{16}else{14});
            game.step();
        }
    }
}

#[test]
fn complete_flight_and_reuse_match_authoritative_grid() {
    for seed in [1,2,512,425100,992980]{
        let game=Game::new(seed,2);
        let scene=observe(&game,0);
        for i in 0..36 {
            let mut t=game.tanks[i%2];
            t.rotation=i as f64*10.;
            let mut b=Bullet::new(i as u32,i%2,&t,game.scale);
            let mut track=Track::new(b,&scene.map.grid,LIFE);
            let original=track.clone();
            assert!(!track.danger(0,1-b.owner));
            for f in 1..=LIFE{
                advance_projectile(&game.wall_grid,&mut b);
                b.lifetime-=1;
                let p=original.at(f).unwrap();
                assert_eq!((p.x,p.y),(b.x,b.y));
                assert_eq!(original.danger(f,b.owner),b.has_bounced);
                assert_eq!(track.at(1).unwrap().dist2(p),0.);
                assert!(track.reuse(b));
            }
            assert!(original.at(LIFE+1).is_none());
        }
    }
}

#[test]
fn fire_edge_and_post_kill_are_respected() {
    let mut game=Game::new(8432,2);
    apply_duel_action(&mut game,0,15);
    game.step();
    let mut observer=Observer::default();
    let mut agent=InfinityAgent::default();
    assert!(agent.load(observer.read(&game,0,true),Parameters::default(),&[]));
    let mut row=[0.;search::RECORD];
    for a in (1..18).step_by(2){
        agent.run(a,12,2,&mut row);
        assert_eq!(row[1],search::NO_SCORE);
    }
    game.tanks[1].alive=false;
    game.alive_count=1;
    game.end_count=c::NUMBEROFFRAMESBEFOREEND;
    apply_duel_action(&mut game,0,8);
    game.step();
    assert!(agent.load(observer.read(&game,0,true),Parameters::default(),&[]));
    assert_eq!(agent.scene.as_ref().unwrap().remaining,c::SETTLEMENT_FRAMES-1);
    assert_eq!(agent.fallback()%2,0);
    agent.run(9,96,3,&mut row);
    assert_eq!(row[1],search::NO_SCORE);
    agent.run(8,96,3,&mut row);
    assert!(row[2]<=f64::from(c::SETTLEMENT_FRAMES-1));
}

#[test]
fn malformed_snapshots_are_rejected(){
    let game=Game::new(2141,2);
    let mut v=Observer::default().read(&game,0,true).to_vec();
    assert!(Scene::decode(&v[..v.len()-1],None).is_none());
    for (i,bad) in [(1,13.),(2,11.),(3,0.),(7,11.),(23,f64::NAN),(26,f64::INFINITY)] {
        let good=v[i];
        v[i]=bad;
        assert!(Scene::decode(&v,None).is_none());
        v[i]=good;
    }
}
