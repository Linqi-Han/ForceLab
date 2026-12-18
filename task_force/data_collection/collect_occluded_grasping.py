import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[1]
_UTILS_DIR = _DC_DIR / "utils"
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from pathlib import Path
import argparse,hashlib,json,os,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'ManiSkill'),str(ROOT),str(ROOT/'task_force/data_collection/utils')]
ENV_ID='OccludedGrasping'
STAGES=['approach_search','descend_probe','tare','tactile_sweep','contact_hold','raise_to_regrasp','align_open','descend_grasp','close','test_lift','confirm_load','clear_wall','transport','lower','release','retreat','settle','done','recovery_open','recovery_raise']

def arr(x):return x.detach().cpu().numpy().copy() if hasattr(x,'detach') else np.asarray(x)
def pose(x):return x.sp if hasattr(x,'sp') else x

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def source_hash():
    h=hashlib.sha256()
    for p in [Path(__file__),ROOT/'task_force/envs/occluded_grasping.py',ROOT/'task_force/envs/base_env.py']:
        h.update(p.read_bytes())
    return h.hexdigest()

def make_env(rgb=True,num_envs=1,backend='physx_cuda',max_steps=1000,goal_thresh=0.10):
    import gymnasium as gym,torch
    import task_force; task_force.register_all_forcelab_tasks()
    torch.set_num_threads(2)
    return gym.make(ENV_ID,num_envs=num_envs,obs_mode='rgb' if rgb else 'state_dict',sim_backend=backend,
        render_backend='sapien_cuda' if rgb or backend=='physx_cuda' else 'none',
        control_mode='pd_ee_delta_pose',reward_mode='none',max_episode_steps=max_steps,goal_thresh=goal_thresh,
        enhanced_determinism=True,reconfiguration_freq=0)

def servo(b,target,grip,max_translation=.004):
    import sapien
    from mani_skill.trajectory.utils.actions.conversion import delta_pose_to_pd_ee_delta
    cur=pose(b.agent.tcp.pose);dp=np.asarray(target.p-cur.p);dp*=min(1,max_translation/max(np.linalg.norm(dp),1e-9))
    ri=pose(b.agent.robot.pose).inv();c=ri*cur;t=ri*sapien.Pose(cur.p+dp,target.q)
    a=arr(delta_pose_to_pd_ee_delta(b.agent.controller.controllers['arm'],sapien.Pose(t.p-c.p,(c*t.inv()).q))).reshape(6)
    a[:3]=np.clip(a[:3],-1,1);a[3:]/=max(1,np.linalg.norm(a[3:]));return np.r_[a,grip].astype(np.float32)

def tick(env,action):
    import torch
    from trajectory_recorder import capture_control_step_wrench_sources
    b=env.unwrapped
    with capture_control_step_wrench_sources(b,b.agent,None,['incoming_joint'],'parent_to_child') as (samples,_):
        obs,_,term,trunc,info=env.step(torch.tensor(action[None],device=b.device))
    sub=np.stack(samples['incoming_joint']['wrench']).astype(np.float32)
    assert sub.shape==(10,6) and np.isfinite(sub).all()
    return obs,info,sub,bool(arr(trunc)[0])

class Planner:
    def __init__(self,env):
        from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
        from planning_pd_ee_delta_pose import JointTargetToEEDeltaPose
        self.planner=PandaArmMotionPlanningSolver(env,vis=False,debug=False,base_pose=pose(env.unwrapped.agent.robot.pose),
            visualize_target_grasp_pose=False,print_env_info=False,joint_vel_limits=2.,joint_acc_limits=6.)
        self.adapter=JointTargetToEEDeltaPose(self);self.queue=[];self.key=None;self.grip=1.;self.methods=[]
        b=env.unwrapped;cloud=[]
        for actor in [b.wall_back,b.wall_front,b.wall_left,b.wall_right]:
            shape=actor._bodies[0].collision_shapes[0];half=np.array(shape.half_size);p=pose(actor.pose);rot=p.to_transformation_matrix()[:3,:3]
            for axis in range(3):
                other=[j for j in range(3) if j!=axis]
                grids=[np.linspace(-half[j],half[j],max(2,int(2*half[j]/.006)+1)) for j in other]
                u,v=np.meshgrid(*grids,indexing='ij')
                for sign in [-1,1]:
                    pts=np.zeros((u.size,3));pts[:,axis]=sign*half[axis];pts[:,other[0]]=u.ravel();pts[:,other[1]]=v.ravel();cloud.append(pts@rot.T+p.p)
        self.planner.add_collision_pts(np.concatenate(cloud));self.planner.use_point_cloud=True
    def __call__(self,b,info,step):return np.r_[self.queue.pop(0),self.grip]
    def move(self,b,target,grip,label):
        if label!=self.key:
            self.key=label;self.grip=grip
            r=self.planner.move_to_pose_with_screw(target,dry_run=True);method='screw'
            if isinstance(r,int):r=self.planner.move_to_pose_with_RRTConnect(target,dry_run=True);method='rrt'
            if isinstance(r,int):raise RuntimeError('planning failed '+label)
            self.queue=[x.copy() for x in r['position']];self.methods.append(method)
        return self.adapter(b,{},0).reshape(7) if self.queue else servo(b,target,grip,.025)

    def close(self):
        if self.planner is not None:
            self.planner.close()
            self.planner=None

class Expert:
    def __init__(self,env,seed,feedback=True,inject_recovery=False):
        self.b=env.unwrapped;b=self.b;self.feedback=feedback;self.inject_recovery=inject_recovery;self.nominal_grasp_xy=None;self.rng=np.random.default_rng(np.random.SeedSequence([seed,404]))
        yaw=float(b.table_yaw);self.rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        closing=np.r_[self.rot[:,1],0.]
        approach=np.r_[-self.rot[:,0]*np.sin(.6),-np.cos(.6)]
        q=b.agent.build_grasp_pose(approach,closing,pose(b.agent.tcp.pose).p).q
        q2=b.agent.build_grasp_pose(approach,-closing,pose(b.agent.tcp.pose).p).q
        current=pose(b.agent.tcp.pose).q;self.q=q if abs(np.dot(q,current))>=abs(np.dot(q2,current)) else q2
        self.planner=Planner(env);self.stage=0;self.count=0;self.dwell=0;self.attempt=0
        self.rows=[.165,.155,.175];self.row=0;self.direction=1 if seed%2 else -1
        self.search_y=-self.direction*.18;self.speed=float(self.rng.uniform(.012,.013))
        self.base_samples=[];self.baseline=np.zeros(6);self.history=[];self.score=0.;self.load_score=0.
        self.contact_pose=None;self.grasp_xy=None;self.target=None;self.test_target=None;self.confirm=[];self.events=[]
        self.public_goal=arr(b.goal_site.pose.p)[0];self.probe_z=b.table_height+.028
    def xyz(self,x,y,z):return np.r_[np.array(self.b.table_xy)+self.rot@np.array([x,y]),z]
    def local(self,p):return self.rot.T@(np.asarray(p[:2])-self.b.table_xy)
    def next(self,previous):
        import sapien
        b=self.b;cur=pose(b.agent.tcp.pose);s=self.stage;self.count+=1;grip=-.8
        self.history.append(previous.copy());self.history=self.history[-3:]
        filtered=np.median(self.history,axis=0)
        self.score=float(np.linalg.norm(filtered[:3]-self.baseline[:3]))
        self.score=max(self.score,float(np.linalg.norm(filtered[3:]-self.baseline[3:]))/.07)
        def advance(stage=None):self.stage=self.stage+1 if stage is None else stage;self.count=0;self.dwell=0
        def at(p,tol=.0025):
            self.dwell=self.dwell+1 if np.linalg.norm(cur.p-p)<tol else 0
            return self.dwell>=1
        zsafe=b.table_height+b.wall_height+.07
        if s==0:
            target=self.xyz(self.rows[self.row],self.search_y,zsafe)
            if at(target):advance()
        elif s==1:
            target=self.xyz(self.rows[self.row],self.search_y,self.probe_z)
            if at(target):advance()
        elif s==2:
            target=self.xyz(self.rows[self.row],self.search_y,self.probe_z)
            if self.count>1:self.base_samples.append(previous.copy())
            if self.count>=5:self.baseline=np.median(self.base_samples[-3:],axis=0);advance()
        elif s==3:
            if self.feedback and self.count>5 and max(self.score,float(np.linalg.norm(previous[:3]-self.baseline[:3])))>.16:
                self.contact_pose=cur.p.copy();self.events.append(dict(event='contact',tcp=cur.p.tolist(),score=self.score,row=self.row));advance()
                target=cur.p.copy()
            else:
                self.search_y=float(self.local(cur.p)[1])+self.direction*self.speed
                target=self.xyz(self.rows[self.row],self.search_y,self.probe_z)
                if abs(self.search_y)>.185:
                    self.row+=1
                    if self.row>=len(self.rows):raise RuntimeError('no tactile contact after full search')
                    self.search_y=-self.direction*.18;self.base_samples=[];advance(0)
        elif s==4:
            target=self.contact_pose.copy()
            if self.count>=1:
                lp=self.local(cur.p);self.grasp_xy=lp+np.array([0,self.direction*.040]);self.nominal_grasp_xy=self.grasp_xy.copy()
                if self.inject_recovery:self.grasp_xy[1]+=-.08 if self.grasp_xy[1]>0 else .08
                advance()
        elif s==5:
            target=self.contact_pose.copy();target[2]=b.table_height+.09
            if at(target):advance()
        elif s==6:
            target=self.xyz(*self.grasp_xy,b.table_height+.09);grip=1.
            if at(target):advance()
        elif s==7:
            target=self.xyz(*self.grasp_xy,b.table_height+.029);grip=1.
            if at(target):advance()
        elif s==8:
            target=self.xyz(*self.grasp_xy,b.table_height+.029);grip=1+(-.10-1)*min(self.count/4,1)
            if self.count>=7:
                self.test_target=cur.p.copy();self.test_target[2]+=.016;advance()
        elif s==9:
            target=self.test_target;grip=-.1
            if at(target):self.confirm=[];advance()
        elif s==10:
            target=self.test_target;grip=-.1
            if self.count>2:self.confirm.append(previous.copy())
            if self.count>=5:
                self.load_score=float(np.linalg.norm(np.median(self.confirm,axis=0)[:3]-self.baseline[:3]))
                self.events.append(dict(event='load_check',score=self.load_score,tcp=cur.p.tolist()))
                if self.load_score>.45:advance()
                else:self.attempt+=1;advance(18)
        elif s==11:
            target=cur.p.copy();target[:2]=self.xyz(*self.grasp_xy,0)[:2];target[2]=zsafe;grip=-.1
            if at(target):advance()
        elif s==12:
            target=self.public_goal.copy();target[2]=zsafe;grip=-.1
            if at(target):advance()
        elif s==13:
            target=self.public_goal.copy();target[2]=b.table_height+.029;grip=-.1
            if at(target):advance()
        elif s==14:
            target=self.public_goal.copy();target[2]=b.table_height+.029;grip=-.1+1.1*min(self.count/4,1)
            if self.count>=7:advance()
        elif s==15:
            target=self.public_goal.copy();target[2]=b.table_height+.10;grip=1.
            if at(target):advance()
        elif s==16:
            target=self.public_goal.copy();target[2]=b.table_height+.10;grip=1.
            if self.count>=8:advance()
        elif s==18:
            target=cur.p.copy();grip=1.
            if self.count>=4:advance()
        elif s==19:
            target=self.xyz(*self.grasp_xy,b.table_height+.09);grip=1.
            if at(target):
                if self.attempt>=3:raise RuntimeError('force-confirmed grasp attempts exhausted')
                self.grasp_xy=self.nominal_grasp_xy.copy()
                if not self.inject_recovery:self.grasp_xy[0]+=.006*(-1 if self.attempt%2 else 1)
                advance(6)
        else:target=cur.p.copy();grip=1.
        goal=sapien.Pose(target,self.q)
        action=self.planner.move(b,goal,grip,f'{s}_{self.row}_{self.attempt}') if s in (0,11,12) else servo(b,goal,grip,.014 if s==3 else (.012 if s==9 else (.018 if s==7 else .030)))
        return action,s

def rollout(env,seed,cell,expert_seed=None,feedback=True,max_steps=1000,inject_recovery=False):
    obs,_=env.reset(seed=seed,options={'search_stratum':cell});b=env.unwrapped
    ex=Expert(env,seed if expert_seed is None else expert_seed,feedback,inject_recovery);prev=np.zeros(6,np.float32)
    keys=['rgb','qpos','qvel','tcp_pose','cube_pos','actions','wrench','substeps','stage','success','grasped','cleared','contact_score','action_loss_mask']
    rec={k:[] for k in keys};reason='timeout';last_stage=None
    initial_hash=source_hash()
    try:
        for t in range(max_steps):
            for k,val in [('rgb',obs['sensor_data']['base_camera']['rgb']),('qpos',b.agent.robot.get_qpos()),('qvel',b.agent.robot.get_qvel()),('tcp_pose',b.agent.tcp.pose.raw_pose),('cube_pos',b.cube.pose.p)]:rec[k].append(arr(val)[0])
            try:action,stage=ex.next(prev)
            except RuntimeError as exc:
                reason=str(exc)
                for key in ['rgb','qpos','qvel','tcp_pose','cube_pos']:rec[key].pop()
                break
            if t%50==0:
                print(json.dumps(dict(progress=t,stage=STAGES[stage],tcp=arr(b.agent.tcp.pose.p)[0].tolist(),wrench=prev.tolist(),score=ex.score)),flush=True)
            if stage!=last_stage:print(json.dumps(dict(step=t,stage=STAGES[stage],tcp=arr(b.agent.tcp.pose.p)[0].tolist(),score=ex.score)),flush=True);last_stage=stage
            rec['action_loss_mask'].append(not (ex.inject_recovery and ex.attempt==0 and stage in (6,7,8)))
            rec['actions'].append(action);rec['wrench'].append(prev.copy());rec['stage'].append(stage);rec['contact_score'].append(ex.score)
            obs,info,sub,trunc=tick(env,action);prev=sub.mean(0)
            rec['substeps'].append(sub);rec['success'].append(bool(arr(info['success'])[0]));rec['grasped'].append(bool(arr(info['is_grasped'])[0]));rec['cleared'].append(bool(arr(info['clears_physical_wall'])[0]))
            if ex.stage==17:reason='expert_completed';break
            if trunc:break
        data={k:np.asarray(v) for k,v in rec.items()}
        for k,val in [('qpos',b.agent.robot.get_qpos()),('qvel',b.agent.robot.get_qvel()),('rgb',obs['sensor_data']['base_camera']['rgb'])]:data['terminal_'+k]=arr(val)[0]
        data['terminal_wrench']=prev
        n=len(data['actions'])
        meta=dict(seed=seed,stratum=cell,expert_seed=seed if expert_seed is None else expert_seed,num_steps=n,success=bool(n>0 and data['success'][-1]),success_once=bool(n>0 and data['success'].any()),
            reason=reason,source_hash=initial_hash,backend='physx_cuda',force_feedback=feedback,inject_recovery=inject_recovery,recovery_attempts=ex.attempt,
            force_conditioned_fraction=float(np.mean(np.isin(data['stage'],[3,4,9,10,18,19]))) if n>0 else 0.0,events=ex.events,planner_methods=ex.planner.methods,
            timing_max_error=float(np.abs(data['wrench'][1:]-data['substeps'][:-1].mean(1)).max()) if n>=2 else 0.0)
        return data,meta
    finally:
        ex.planner.close()


def schedule(episodes=1000,seed=2046000000):
    if episodes<=0:raise ValueError('episodes must be positive')
    rng=np.random.default_rng(seed);jobs=[];n_groups=(episodes+7)//8
    for group in range(n_groups):
        for cell in rng.permutation(8):
            jobs.append(dict(seed=seed+group,stratum=int(cell),scene_group=group,expert_seed=seed+group,inject_recovery=bool(group%8==0)))
            if len(jobs)==episodes:return jobs
    return jobs

def write_h5(path,data,meta):
    import h5py
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    n=len(data['actions']);assert data['rgb'].shape==(n,224,224,3)
    stage=data['stage']
    contact=np.r_[False,data['grasped'][:-1]] | ((np.linalg.norm(data['wrench'][:,:3],axis=1)>.12) & np.isin(stage,[3,4,7,8,9,10,11,12,13,14,18,19]))
    phase=np.where(contact,2,np.where(np.isin(stage,[1,2,3,7,8]),1,0)).astype(np.int64)
    weights=np.ones(n,np.float32);weights[stage==3]=1.25
    weights[np.isin(stage,[4,9,10,18,19])]=3.
    for t in np.flatnonzero((stage[1:]==4)&(stage[:-1]==3))+1:weights[max(0,t-6):min(n,t+4)]=4.
    with h5py.File(p.with_suffix('.h5.tmp'),'w') as f:
        g=f.create_group('traj_0');g.create_dataset('actions',data=data['actions']);g.create_dataset('success',data=data['success'])
        g.create_dataset('action_loss_mask',data=data.get('action_loss_mask',np.ones(n,bool)));g.create_dataset('recovery_sample_weight',data=weights)
        for key in ['qpos','qvel']:g.create_dataset('obs/agent/'+key,data=np.concatenate([data[key],data['terminal_'+key][None]]))
        w=np.concatenate([data['wrench'],data['terminal_wrench'][None]])
        g.create_dataset('obs/extra/force_sensor_force',data=w[:,:3]);g.create_dataset('obs/extra/force_sensor_moment',data=w[:,3:])
        g.create_dataset('obs/extra/phase_id',data=np.r_[phase,phase[-1]])
        g.create_dataset('obs/sensor_data/base_camera/rgb',data=np.concatenate([data['rgb'],data['terminal_rgb'][None]]),compression='gzip',compression_opts=1)
        for key in ['stage','substeps','tcp_pose','cube_pos','grasped','cleared','contact_score']:g.create_dataset('audit/'+key,data=data[key])
        g.attrs['metadata_json']=json.dumps(meta);f.flush()
    p.with_suffix('.h5.tmp').replace(p)
    write_json(p.with_suffix('.json'),dict(env_info=dict(env_id=ENV_ID,env_kwargs=dict(control_mode='pd_ee_delta_pose',sim_backend='physx_cuda')),
        episodes=[dict(episode_id=0,episode_seed=meta['seed'],elapsed_steps=n)],metadata=dict(meta,
        agent_state_mode='qpos_qvel',agent_state_dim=18,force_torque_source='incoming_joint',
        force_torque_timing='pre_action_causal',
        force_torque_aggregation='previous_control_interval_physx_substep_mean',force_substep_mean=True,policy_force_baseline_compensated=False)))

def collect_batch(out_dir,num_episodes=1000,seed_base=2046000000,max_steps=400,max_attempts_per_slot=32,goal_thresh=0.10,merge_output=True):
    from task_force.data_collection.convert_to_h5 import merge_h5_shards
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    jobs=schedule(episodes=num_episodes,seed=seed_base)
    env=make_env(max_steps=max_steps,goal_thresh=goal_thresh)
    accepted=[]
    try:
        for idx,job in enumerate(jobs):
            ep_h5=out_dir/f'episode_{idx:06d}.h5'
            if ep_h5.is_file():
                accepted.append(ep_h5);continue
            ok=False
            for attempt in range(max_attempts_per_slot):
                ep_seed=int(job['seed']+attempt*100000)
                d,m=rollout(env,ep_seed,job['stratum'],expert_seed=int(job['expert_seed']+attempt*100000),max_steps=max_steps,inject_recovery=job['inject_recovery'])
                if m['success']:
                    write_h5(ep_h5,d,m);accepted.append(ep_h5);ok=True
                    print(json.dumps(dict(accepted=len(accepted),target=num_episodes,episode_id=idx,attempt=attempt,**m)),flush=True)
                    break
            if not ok:raise RuntimeError(f'Exhausted {max_attempts_per_slot} attempts for slot {idx}')
    finally:
        env.close()
    if merge_output:
        merge_h5_shards(out_dir,out_dir/'trajectory_rgb.h5',out_dir/'trajectory_rgb.json',env_id=ENV_ID,control_mode='pd_ee_delta_pose',overwrite=True)
    return accepted

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Collect OccludedGrasping demonstrations.')
    p.add_argument('--output-dir','--output',dest='output',type=Path,required=True)
    p.add_argument('--num-episodes',type=int,default=1000)
    p.add_argument('--seed',type=int,default=2046000000)
    p.add_argument('--max-steps',type=int,default=400)
    p.add_argument('--goal-thresh',type=float,default=0.10)
    p.add_argument('--no-merge',action='store_true')
    a=p.parse_args()
    collect_batch(a.output,num_episodes=a.num_episodes,seed_base=a.seed,max_steps=a.max_steps,goal_thresh=a.goal_thresh,merge_output=not a.no_merge)
