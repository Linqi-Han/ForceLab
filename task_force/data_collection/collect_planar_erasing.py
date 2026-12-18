import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[1]
_UTILS_DIR = _DC_DIR / "utils"
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from pathlib import Path
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'ManiSkill'),str(ROOT/'ManiSkill/examples/baselines/diffusion_policy')]
import numpy as np,torch,gymnasium as gym
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from diffusion_policy.force.wrappers import ForceRGBObservationWrapper
import task_force; task_force.register_all_forcelab_tasks()

def make_env(n):
 raw=gym.make('PlanarErasing',num_envs=n,obs_mode='rgb',control_mode='pd_ee_delta_pose',sim_backend='physx_cuda',render_mode='rgb_array',reward_mode='sparse',enhanced_determinism=True,max_episode_steps=300)
 return ManiSkillVectorEnv(ForceRGBObservationWrapper(raw,force_window=6,agent_state_mode='qpos_qvel',force_torque_source='incoming_joint',force_substep_mean=True),auto_reset=False,ignore_terminations=True,record_metrics=True)

class Expert:
 def __init__(self,env,blind=False):
  self.b=env.unwrapped;self.n=self.b.num_envs;self.dev=self.b.device;self.blind=blind
  self.phase=torch.zeros(self.n,dtype=torch.long,device=self.dev);self.sign=torch.ones(self.n,device=self.dev);self.baseforce=[];self.baseline=torch.zeros(self.n,device=self.dev);self.last_f=torch.zeros(self.n,device=self.dev)
 def action(self,obs,info,t):
  b=self.b;p=b.eraser.pose.p;bp=b.board.pose.p
  wr=obs['force'].reshape(self.n,-1,6)[:,-1];rot=quaternion_to_matrix(b.agent.tcp.pose.q);world=torch.einsum('bij,bj->bi',rot,wr[:,:3])
  if t<10:self.baseforce.append(world[:,2].clone());self.baseline=torch.stack(self.baseforce).median(0).values
  f=(self.baseline-world[:,2]).clamp_min(0)
  if self.blind:f=torch.full_like(f,7.)
  clean=info['erase_done'];remaining=~b.mark_erased;idx=remaining.long().argmax(1)
  xy=b.mark_local_xy[torch.arange(self.n,device=self.dev),idx]+bp[:,:2]
  top=bp[:,2]+.003
  delta=torch.zeros((self.n,3),device=self.dev)
  approach=xy.clone();approach[:,0]-=.022
  gap=p[:,2]-.02-top
  stage0=self.phase==0;target=torch.cat([approach,(top+.02+.018)[:,None]],dim=1)
  delta[stage0]=torch.clamp(target-p,-.008,.008)[stage0]
  arrive=(torch.linalg.norm(target-p,dim=1)<.006)&(t>=10);self.phase[stage0&arrive]=1
  contact=self.phase==1
  dz=(-.00165+.00025*(f-6.5)+.00008*(f-self.last_f)).clamp(-.003,.001)
  dz=torch.where(f<2.5,dz.clamp_min(-.0022),dz)
  if self.blind:dz=torch.full_like(dz,-.0021)
  dz=torch.where(f>11.,torch.full_like(dz,.001),dz)
  dz=torch.where((f<1)&(gap>.004),-torch.minimum(torch.full_like(gap,.002),gap-.002),dz)
  delta[contact,2]=dz[contact]
  goal=xy.clone();goal[:,0]+=self.sign*.038
  diff=goal-p[:,:2];dist=torch.linalg.norm(diff,dim=1)
  self.sign=torch.where(contact&(dist<.014),-self.sign,self.sign)
  move=diff*torch.minimum(torch.ones_like(dist),.009/dist.clamp_min(1e-6))[:,None]
  loaded=contact&(f>=4.5)&(f<10.5)
  delta[loaded,:2]=move[loaded]
  self.phase[clean]=2
  finish=self.phase==2
  delta[finish,:2]=0;delta[finish,2]=torch.clamp(top+.02+.055-p[:,2],-.006,.006)[finish]
  if t<10:delta[:]=0
  rootrot=quaternion_to_matrix(b.agent.robot.pose.q);local=torch.einsum('bji,bj->bi',rootrot,delta)
  action=torch.zeros((self.n,7),device=self.dev);action[:,:3]=local/.01;action[:,-1]=-1
  self.last_f=f
  return action.clamp(-1,1)

def rollout(env,seeds,blind=False,video=None,options=None):
 obs,info=env.reset(seed=seeds,options=options or {});b=env.unwrapped;e=Expert(env,blind);rows=[]
 writer=None
 if video:
  import imageio.v2 as imageio
  writer=imageio.get_writer(str(video),fps=20)
 for t in range(300):
  act=e.action(obs,info,t)
  row={'rgb':obs['rgb'].cpu().numpy().copy(),'state':obs['state'].cpu().numpy().copy(),'force':obs['force'].reshape(b.num_envs,-1,6)[:,-1].cpu().numpy().copy(),'action':act.cpu().numpy().copy(),'phase':e.phase.cpu().numpy().copy(),'sensor':e.last_f.cpu().numpy().copy()}
  obs,_,_,_,info=env.step(act)
  for k in ['success','damaged','clean_cell_fraction','normal_force','lift_height','tool_attached','overload_dose_ns']:row[k]=info[k].cpu().numpy().copy()
  row['post_force']=obs['force'].reshape(b.num_envs,-1,6)[:,-1].cpu().numpy().copy();row['normal_substeps']=torch.stack(b._substep_forces,dim=1).cpu().numpy().copy();row['eraser_pos']=b.eraser.pose.p.cpu().numpy().copy();row['eraser_quat']=b.eraser.pose.q.cpu().numpy().copy();row['tangential_speed']=b.last_tangential_speed.cpu().numpy().copy();row['cell_concentration']=b.cell_concentration.cpu().numpy().copy();rows.append(row)
  if writer:writer.append_data(b.render_rgb_array()[0].cpu().numpy())
  if t%60==59:print(json.dumps({'step':t+1,'clean':info['clean_cell_fraction'].tolist(),'damage':info['damaged'].tolist(),'force':info['normal_force'].tolist(),'sensor':e.last_f.tolist(),'phase':e.phase.tolist()}),flush=True)
 if writer:writer.close()
 return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
def atomic(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
def spec(index,attempt,split):
 variant=index%8;pair=index//8
 rng=np.random.default_rng(np.random.SeedSequence([index,attempt,17,1 if split=='train' else 2]))
 edges=np.geomspace(600,18000,5)
 return dict(index=index,attempt=attempt,split=split,variant=variant,pair_id=f'{split}_{pair:06d}',seed=(9100000 if split=='train' else 9200000)+pair*100+attempt,
  mount_stiffness_npm=float(np.exp(rng.uniform(np.log(edges[variant%4]),np.log(edges[variant%4+1])))),support_sway_amplitude=float(rng.uniform(.003,.006)),support_sway_frequency=float(rng.uniform(.7,1.3)),support_sway_phase=float((variant//4)*np.pi+rng.uniform(-.3,.3)))
def save_episode(path,a,r):
 import h5py
 n=len(a['action']);assert a['state'].shape==(n,18);assert a['force'].shape==(n,6)
 assert np.allclose(a['force'][1:],a['post_force'][:-1],atol=1e-5)
 assert a['success'].any() and not a['damaged'].any()
 first=int(np.flatnonzero(a['success'])[0]);valid=np.arange(n)<=first+6
 tmp=path.with_suffix('.tmp.h5')
 with h5py.File(tmp,'w') as f:
  g=f.create_group('traj_0')
  def put(k,x):g.create_dataset(k,data=x,compression='gzip',compression_opts=1,chunks=(1,224,224,3) if k.endswith('/rgb') else None)
  put('actions',a['action']);put('action_loss_mask',valid);put('recovery_sample_weight',np.ones(n,np.float32))
  put('force_feedback_required',a['phase']==1)
  put('obs/agent/qpos',a['state'][:,:9]);put('obs/agent/qvel',a['state'][:,9:]);put('obs/sensor_data/base_camera/rgb',a['rgb'])
  put('obs/extra/force_sensor_force',a['force'][:,:3]);put('obs/extra/force_sensor_moment',a['force'][:,3:])
  put('obs/extra/phase_id',np.where(a['phase']==1,2,0).astype(np.int8))
  for k in a:
   if k not in ['rgb','state','force','action']:put('diagnostics/'+k,a[k])
  g.attrs['episode_metadata']=json.dumps(r);g.attrs['success_once']=True
 tmp.replace(path)
def production(args):
 out=args.output;out.mkdir(parents=True,exist_ok=True);mp=out/'manifest.json'
 saved=json.loads(mp.read_text()) if mp.exists() else {'records':[],'attempts':[]}
 completed={r['index'] for r in saved['records']};pending=[i for i in range(args.offset,args.offset+args.count) if i not in completed]
 attempts={i:1+max([r['attempt'] for r in saved['attempts'] if r['index']==i],default=-1) for i in pending}
 start=time.time();envs={}
 try:
  while pending:
   ids=pending[:args.envs];n=len(ids)
   if n not in envs:
    for env in envs.values():env.close()
    envs={n:make_env(n)}
   specs=[spec(i,attempts[i],args.split) for i in ids]
   opts={k:[s[k] for s in specs] for k in ['mount_stiffness_npm','support_sway_amplitude','support_sway_frequency','support_sway_phase']}
   data=rollout(envs[n],[s['seed'] for s in specs],options=opts)
   for j,r in enumerate(specs):
    a={k:v[:,j] for k,v in data.items()};r.update(success_once=bool(a['success'].any()),damaged=bool(a['damaged'].any()),final_clean=float(a['clean_cell_fraction'][-1]),steps=len(a['action']))
    saved['attempts'].append(r.copy())
    if r['success_once'] and not r['damaged']:
     r['shard']=f'episode_{r["index"]:06d}.h5';save_episode(out/r['shard'],a,r);saved['records'].append(r);pending.remove(r['index'])
    elif args.save_failed_traces:
     np.savez_compressed(out/f'failed_{r["index"]:06d}_{r["attempt"]:02d}.npz',**{k:v for k,v in a.items() if k!='rgb'})
    attempts[r['index']]+=1
   saved.update(requested=args.count,elapsed_seconds=time.time()-start,complete=not pending)
   atomic(mp,saved)
   atomic(out/'dataset_summary.json',dict(env_id='PlanarErasing',control_mode='pd_ee_delta_pose',force_torque_source='incoming_joint',force_torque_timing='pre_action_causal',force_torque_aggregation='previous_control_interval_physx_substep_mean',force_torque_first_frame='zero',episodes=len(saved['records']),attempts=len(saved['attempts'])))
   print('COLLECT_PROGRESS',len(saved['records']),args.count,'attempts',len(saved['attempts']),'elapsed',time.time()-start,flush=True)
   if any(attempts[i]>=64 for i in pending):raise RuntimeError('exceeded 64 failed attempts for an episode slot')
 finally:
  for env in envs.values():env.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--output','--output-dir',dest='output',type=Path,required=True);p.add_argument('--envs',type=int,default=4);p.add_argument('--blind',action='store_true');p.add_argument('--seed',type=int,default=850000);p.add_argument('--collect',action='store_true');p.add_argument('--count','--num-episodes',dest='count',type=int,default=8);p.add_argument('--offset',type=int,default=0);p.add_argument('--split',choices=['train','validation'],default='train');p.add_argument('--save-failed-traces',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 if a.collect:return production(a)
 env=make_env(a.envs);start=time.time()
 try:
  data=rollout(env,list(range(a.seed,a.seed+a.envs)),a.blind,a.output/'episode0.mp4');np.savez_compressed(a.output/'trace.npz',**{k:v for k,v in data.items() if k!='rgb'});atomic(a.output/'summary.json',{'success':data['success'].any(0).tolist(),'damage':data['damaged'].any(0).tolist(),'seconds':time.time()-start,'final_clean':data['clean_cell_fraction'][-1].tolist()})
 finally:env.close()
if __name__=='__main__':main()
