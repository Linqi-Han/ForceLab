# SPDX-FileCopyrightText: Copyright (c) 2026 ForceLab Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import hashlib
import numpy as np
import torch
from task_force.registry import resolve_task
from .diagnostics import compute_episode_diagnostic


def array(x):
    return x.detach().cpu().numpy().copy() if isinstance(x,torch.Tensor) else np.asarray(x).copy()


def select_lanes(value, lanes):
    if lanes is None:return value
    if isinstance(value,torch.Tensor):
        return value.index_select(0,torch.as_tensor(lanes,device=value.device,dtype=torch.long))
    return np.asarray(value)[lanes]


def quaternion_matrix(q):
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=-1).reshape(-1,3,3)


def board_geometry(b):
    offsets=torch.linspace(-.010,.010,b.cells_per_mark,device=b.device)
    local=b.mark_local_xy[:,:,None,:].expand(-1,-1,b.cells_per_mark,-1).clone();local[...,0]+=offsets
    yaw=b._board_world_yaw();c,s=np.cos(yaw),np.sin(yaw)
    delta=torch.zeros((*local.shape[:-1],3),device=b.device)
    delta[...,0]=b.board.pose.p[:,None,None,0]+c*local[...,0]-s*local[...,1]-b.eraser.pose.p[:,None,None,0]
    delta[...,1]=b.board.pose.p[:,None,None,1]+s*local[...,0]+c*local[...,1]-b.eraser.pose.p[:,None,None,1]
    delta[...,2]=b.board.pose.p[:,None,None,2]+float(b.board_half_size[2])-b.eraser.pose.p[:,None,None,2]
    rot=quaternion_matrix(b.eraser.pose.q)
    ex=(delta*rot[:,None,None,:,0]).sum(-1);ey=(delta*rot[:,None,None,:,1]).sum(-1)
    coverage=((float(b.eraser_half_size[0])-ex.abs())/.003).clamp(0,1)*((float(b.eraser_half_size[1])-ey.abs())/.003).clamp(0,1)
    gap=(delta*rot[:,None,None,:,2]).sum(-1)+float(b.eraser_half_size[2])
    coverage=coverage*(gap.abs()<.004)*(b.cell_concentration>.10)
    tilt=torch.acos(rot[:,2,2].abs().clamp(0,1))
    weight=coverage.mean((1,2))*(tilt<.35)*b._mount_integrity()[0]
    return weight,torch.linalg.norm(b.eraser.linear_velocity[:,:2],dim=1)


def make_recording_wrapper(base_wrapper, force_reader):
    class RecordingWrapper(base_wrapper):
        def __init__(self, env, *, task, horizon, on_episode, record_video=False,
                     stop_recording_on_success=False, lane_offset=0, total_lanes=None, **kwargs):
            self.task=resolve_task(task)['task_key'];self.horizon=horizon;self.on_episode=on_episode
            self.active=False;self.seed=None;self.batch_index=0;self.frames=[];self.initial={}
            self.record_video=record_video;self.video_frames=[];self.video_steps=[]
            self.stop_recording_on_success=bool(stop_recording_on_success)
            self.lane_offset=int(lane_offset);self.total_lanes=total_lanes
            self._capture_steps=0
            super().__init__(env,**kwargs)

        def arm(self,seed):
            if self.frames or self._capture_steps:raise RuntimeError('Cannot arm mid-episode')
            self.active=True;self.seed=int(seed);self.batch_index=0

        def reset(self,**kwargs):
            if self.active and (self.frames or self._capture_steps):raise RuntimeError('Unexpected partial/reset before horizon')
            obs,info=super().reset(**kwargs)
            b=self.base_env
            self.initial={'qpos':array(b.agent.robot.get_qpos()),'qvel':array(b.agent.robot.get_qvel())}
            for name in ('cube','peg','can','stamp','eraser','usb','port','paper','receptacle','board','curved_surface'):
                obj=getattr(b,name,None)
                if obj is not None:self.initial[name+'_pose']=array(obj.pose.raw_pose)
            for name in ('guide_params','guide_stratum','gate_offsets_xy_m','carrier_offset_xy_m',
                         'carrier_seat_depth_m','carrier_stratum','pad_params','pad_stratum','weight_index',
                         'mark_local_xy','mount_stiffness','support_sway_amplitude','support_sway_frequency','support_sway_phase'):
                if hasattr(b,name):self.initial[name]=array(getattr(b,name))
            if self.task=='cylindrical_peg_insertion':self.initial['depth']=array(info['insertion_depth'])
            if self.task=='usb_insertion':
                c=b.agent.controller.controllers['arm']
                np.testing.assert_allclose(array(c.action_space_high),[.005]*3+[.05]*3,atol=1e-8)
                np.testing.assert_allclose(array(c.action_space_low),[-.005]*3+[-.05]*3,atol=1e-8)
            if self.stop_recording_on_success:
                self._capture_steps=0
                self._recording_live=np.ones(b.num_envs,dtype=bool)
                self._lane_frames=[[] for _ in range(b.num_envs)]
                self._lane_video_frames=[[] for _ in range(b.num_envs)]
                self._lane_video_steps=[[] for _ in range(b.num_envs)]
                self._native_success_once=np.zeros(b.num_envs,dtype=bool)
                self._native_success_at_end=np.zeros(b.num_envs,dtype=bool)
                self._native_fail_once=np.zeros(b.num_envs,dtype=bool)
                self._native_first_fail=np.zeros(b.num_envs,dtype=np.int64)
            return obs,info

        def physics_sample(self, lanes=None):
            b=self.base_env
            if b.gpu_sim_enabled:b.scene._gpu_fetch_all()
            n=b.num_envs;norm=lambda x:torch.linalg.vector_norm(x,dim=-1)
            pair=lambda a,c:b.scene.get_pairwise_contact_forces(a,c)
            result={'wrench':force_reader({},n,b.device,b,force_torque_source=self.force_torque_source)}
            if self.task=='can_uprighting':
                result.update(guide_load=b.guide_load,guide_exposure=b.guide_exposure,
                              impact_load=b.impact_load,ever_airborne=b.ever_airborne,
                              released=b.released,damaged=b.damaged)
            elif self.task=='stamping':
                normal=quaternion_matrix(b.paper.pose.q)[:,:,2]
                result['normal_force']=(pair(b.stamp,b.paper)*normal).sum(-1).abs()
            elif self.task=='cylindrical_peg_insertion':
                result['ring_force']=torch.stack([pair(b.peg,a) for a in [b.receptacle,*b.internal_gates]],dim=1)
            elif self.task=='planar_erasing':
                weight,speed=board_geometry(b)
                result.update(normal_force=pair(b.eraser,b.board)[:,2].abs(),
                              coverage_weight=weight,wipe_distance=(speed-.001).clamp(0,.15)/float(b.sim_freq))
            elif self.task=='usb_insertion':
                result.update(carrier_force=b.carrier_force_local,carrier_overload_s=b.carrier_overload_s)
            elif self.task =='occluded_grasping':
                walls=[b.wall_back,b.wall_front,b.wall_left,b.wall_right]
                result['wall_pair_force']=torch.stack([pair(a,c) for a in [*b.agent.robot.get_links(),b.cube] for c in walls],dim=1)
            elif self.task =='weight_sorting':
                result['finger_force']=torch.stack([norm(pair(a,b.peg)) for a in (b.agent.finger1_link,b.agent.finger2_link)],dim=1)
                links=[b.agent.robot.links_map[k] for k in ('panda_hand','panda_hand_tcp','panda_link7','panda_link8') if k in b.agent.robot.links_map]
                if not links:raise RuntimeError('No non-finger gripper links')
                result['nonfinger_force']=torch.stack([norm(pair(a,b.peg)) for a in links],dim=1).max(dim=1).values
            return {k:select_lanes(v,lanes).detach().clone() for k,v in result.items()}

        def control_sample(self,obs,info,action,reward,lanes=None):
            b=self.base_env;n=b.num_envs;dev=b.device
            val=lambda k:info[k]
            zero=torch.zeros(n,device=dev,dtype=torch.bool)
            if action is None:
                act=np.empty((n,0),dtype=np.float32)
            else:
                act=array(action)
                if n==1 and act.ndim==1:
                    act=act[None,:]
            x=dict(wrench=obs['force'],success=val('success'),fail=info.get('fail',zero),
                   action=act,reward=reward,qpos=b.agent.robot.get_qpos(),qvel=b.agent.robot.get_qvel(),tcp_pose=b.agent.tcp.pose.raw_pose)
            for k,v in info.items():
                if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==n:x['info__'+k]=v
            if self.task=='can_uprighting':
                for k in ('released','damaged','damage_reason','guide_peak_n'):x[k]=val(k)
                x['grasped']=b.agent.is_grasping(b.can)
            elif self.task=='stamping':
                for k in ('press_force','planning_force_certified','print_contact_steps','planning_post_print_force_steps'):x[k]=val(k)
                x['damaged']=val('stamp_damaged')
                height=val('stamp_to_press_target_xyz')[:,2].abs()<b.contact_height_thresh
                axis=val('press_axis_align')>=np.cos(b.press_axis_print_thresh)
                yaw=val('stamp_yaw_align')>=np.cos(b.stamp_yaw_print_thresh)
                x['press_eligible']=val('task_grasped')&val('stamp_xy_ok')&val('stamp_face_contact_ok')&height&axis&yaw
            elif self.task=='cylindrical_peg_insertion':
                x['insertion_depth']=val('insertion_depth')
                x['initial_depth']=torch.as_tensor(self.initial['depth'],device=dev)
                rot=quaternion_matrix(b.peg.pose.q);axis=rot[:,:,0]
                trailing_z=b.peg.pose.p[:,2]+.0375*axis[:,2]+.015*torch.sqrt((1-axis[:,2]**2).clamp(min=0))
                grasp=b.agent.is_grasping(b.peg,max_angle=35)
                x['ring_cleared']=torch.stack([(trailing_z<a.pose.p[:,2]-b.gate_thickness_m/2)&grasp for a in b.internal_gates],dim=1)
            elif self.task=='planar_erasing':
                for k in ('damaged','clean_cell_fraction','overload_dose_ns'):x[k]=val(k)
                weight,speed=board_geometry(b)
                x.update(normal_force=b.last_normal_force,wipe_eligible=weight>0,
                         concentration=b.cell_concentration,tangent_speed=speed,coverage_weight=weight)
            elif self.task=='usb_insertion':
                for k in ('carrier_seating_force_n','carrier_error_m','cos_align','cos_cross_section_align','carrier_hold_count'):x[k]=val(k)
                geom=b._usb_insertion_geometry()
                xy=torch.linalg.vector_norm(geom['usb_tip_in_port'][:,:2],dim=1)
                x.update(damaged=val('carrier_damaged'),carrier_engaged=(geom['tip_depth']>.001)&(xy<.0025),tip_depth=geom['tip_depth'])
            elif self.task =='occluded_grasping':
                grasp=val('is_grasped');z_above=b.cube.pose.p[:,2]-float(b.table_height);clear=z_above>=.16
                x.update(is_grasped=grasp,grasped=grasp,cube_height_above_table=z_above,clears_physical_wall=clear,cube_clear=clear,
                         cube_pos=b.cube.pose.p,cube_pose=b.cube.pose.raw_pose,goal_pos=b.goal_site.pose.p,
                         is_wall_collision=b._check_wall_collision(),phase_code=torch.where(clear,2,torch.where(grasp,1,0)))
            elif self.task=='curved_surface_erasing':
                for k in ('damaged','pad_damage','pad_force_n'):x[k]=val(k)
                normal=b._surface_radial_normal(b.eraser.pose.p);vel=b.eraser.linear_velocity
                speed=torch.linalg.vector_norm(vel-(vel*normal).sum(1,keepdim=True)*normal,dim=1)
                patch=b._get_eraser_stain_patch_metrics();covered=patch['covered']&(patch['patch_dist']<.025)
                _,arc=b._world_to_surface_batch(b.eraser.pose.p,b.curved_surface.pose.p)
                pressure=torch.exp(-.5*((b.mark_local_xy[:,:,1]-arc[:,None])/b.contact_pressure_sigma_m)**2)
                weight=(covered*pressure*(b.mark_concentration>.18)).mean(dim=1)
                valid=b._mount_integrity()[0]&(b.last_eraser_tilt_angle<.55)
                x.update(concentration=b.mark_concentration,tangent_speed=speed,coverage_weight=weight*valid,wipe_eligible=(weight>0)&valid)
            elif self.task =='weight_sorting':
                for k in ('in_correct_zone','in_wrong_zone','is_lifted','object_static','weight_index'):x[k]=val(k)
                x.update(grasped=val('is_grasped'),peg_relative_tcp_z=b.peg.pose.p[:,2]-b.agent.tcp.pose.p[:,2],peg_pose=b.peg.pose.raw_pose)
            return {k:array(select_lanes(v,lanes)) for k,v in x.items()}

        def _step_until_success(self,action):
            b=self.base_env;lanes=np.flatnonzero(self._recording_live);samples=[]
            original=b._after_simulation_step
            def observe():
                original();samples.append(self.physics_sample(lanes))
            if len(lanes):b._after_simulation_step=observe
            try:obs,reward,terminated,truncated,info=super().step(action)
            finally:
                if len(lanes):b._after_simulation_step=original
            self._capture_steps+=1
            success=array(info['success']).astype(bool).reshape(b.num_envs)
            fail=array(info.get('fail',np.zeros(b.num_envs,bool))).astype(bool).reshape(b.num_envs)
            self._native_success_once|=success
            self._native_success_at_end=success.copy()
            self._native_first_fail[(self._native_first_fail==0)&fail]=self._capture_steps
            self._native_fail_once|=fail
            if len(lanes):
                if len(samples)!=int(b._sim_steps_per_control):raise RuntimeError('Incomplete physics capture')
                frame=self.control_sample(obs,info,action,reward,lanes=lanes)
                for k in samples[0]:frame['sub_'+k]=array(torch.stack([s[k] for s in samples],dim=1))
                for local,lane in enumerate(lanes):
                    self._lane_frames[lane].append({k:v[local].copy() for k,v in frame.items()})
                    terminal=bool(success[lane]) or self._capture_steps==self.horizon
                    if self.record_video and ((self._capture_steps-1)%5==0 or terminal):
                        self._lane_video_frames[lane].append(array(obs['rgb'][lane]).astype(np.uint8))
                        self._lane_video_steps[lane].append(self._capture_steps)
                self._recording_live[lanes[success[lanes]]]=False
            if self._capture_steps==self.horizon:
                self._flush_success_prefixes()
            return obs,reward,terminated,truncated,info

        def _flush_success_prefixes(self):
            import json
            b=self.base_env
            for lane,frames in enumerate(self._lane_frames):
                keys=set(frames[0])
                if any(set(f)!=keys for f in frames):raise RuntimeError('Telemetry schema changed mid-episode')
                trace={k:np.stack([f[k] for f in frames]) for k in sorted(keys)}
                initial={k:v[lane].tolist() for k,v in self.initial.items()}
                first_fail=int(self._native_first_fail[lane]) or None
                native=dict(success_once=bool(self._native_success_once[lane]),
                            success_at_end=bool(self._native_success_at_end[lane]),
                            fail_once=bool(self._native_fail_once[lane]),first_fail_step=first_fail)
                n_lanes=int(self.total_lanes if self.total_lanes is not None else b.num_envs)
                global_lane=self.lane_offset+lane
                row=dict(seed=self.seed,episode_index=self.batch_index*n_lanes+global_lane,
                    batch=self.batch_index,lane=global_lane,initial_state=initial,
                    initial_state_sha256=hashlib.sha256(json.dumps(initial,sort_keys=True).encode()).hexdigest(),
                    sampling=dict(control_hz=float(b.control_freq),sim_hz=float(b.sim_freq)),
                    native_episode_metrics=native,
                    recording=dict(stop_recording_on_success=True,steps=len(frames),
                        end_reason='first_success' if trace['success'][-1] else 'horizon',
                        first_success_included=bool(trace['success'][-1]),
                        success_at_recording_end=bool(trace['success'][-1]),
                        last_control_step=len(frames),evaluation_horizon_steps=self.horizon,
                        force_metric_scope='recorded_prefix',native_outcome_scope='full_evaluation_horizon'))
                if self.record_video:
                    row['_video_frames']=np.stack(self._lane_video_frames[lane])
                    row['video_control_steps']=self._lane_video_steps[lane].copy()
                    row['video_fps']=float(b.control_freq)/5
                    row['video_sampling']='every 5 control steps plus exact recording-end frame; video_control_steps are authoritative'
                try:
                    metrics=compute_episode_diagnostic(self.task,trace,control_hz=b.control_freq,sim_hz=b.sim_freq)
                    metrics['recording_success_at_end']=metrics['success_at_end']
                    metrics.update(native)
                    metrics['outcome_scope']='full_evaluation_horizon'
                    metrics['force_metric_scope']='recorded_prefix'
                    row['metrics']=metrics
                except Exception as error:
                    row['metrics_error']=repr(error);self.on_episode(row,trace);raise
                self.on_episode(row,trace)
            self._lane_frames=[];self._lane_video_frames=[];self._lane_video_steps=[]
            self._capture_steps=0;self.batch_index+=1

        def step(self,action):
            if not self.active:return super().step(action)
            if self.stop_recording_on_success:return self._step_until_success(action)
            samples=[];b=self.base_env;original=b._after_simulation_step
            def observe():
                original();samples.append(self.physics_sample())
            b._after_simulation_step=observe
            try:obs,reward,terminated,truncated,info=super().step(action)
            finally:b._after_simulation_step=original
            if len(samples)!=int(b._sim_steps_per_control):raise RuntimeError('Incomplete physics capture')
            frame=self.control_sample(obs,info,action,reward)
            if self.record_video and len(self.frames)%5==0:
                self.video_frames.append(array(obs['rgb']).astype(np.uint8));self.video_steps.append(len(self.frames)+1)
            for k in samples[0]:frame['sub_'+k]=array(torch.stack([s[k] for s in samples],dim=1))
            self.frames.append(frame)
            if len(self.frames)==self.horizon:
                keys=set(self.frames[0])
                if any(set(f)!=keys for f in self.frames):raise RuntimeError('Telemetry schema changed mid-episode')
                for lane in range(b.num_envs):
                    trace={k:np.stack([f[k][lane] for f in self.frames]) for k in sorted(keys)}
                    initial={k:v[lane].tolist() for k,v in self.initial.items()}
                    import json
                    digest=hashlib.sha256(json.dumps(initial,sort_keys=True).encode()).hexdigest()
                    n_lanes=int(self.total_lanes if self.total_lanes is not None else b.num_envs)
                    global_lane=self.lane_offset+lane
                    row=dict(seed=self.seed,episode_index=self.batch_index*n_lanes+global_lane,
                        batch=self.batch_index,lane=global_lane,initial_state=initial,initial_state_sha256=digest,
                        sampling=dict(control_hz=float(b.control_freq),sim_hz=float(b.sim_freq)))
                    if self.record_video:
                        row['_video_frames']=np.stack([f[lane] for f in self.video_frames])
                        row['video_control_steps']=self.video_steps.copy();row['video_fps']=float(b.control_freq)/5
                    try:row['metrics']=compute_episode_diagnostic(self.task,trace,control_hz=b.control_freq,sim_hz=b.sim_freq)
                    except Exception as error:
                        row['metrics_error']=repr(error)
                        self.on_episode(row,trace)
                        raise
                    self.on_episode(row,trace)
                self.frames=[];self.video_frames=[];self.video_steps=[];self.batch_index+=1
            return obs,reward,terminated,truncated,info
    return RecordingWrapper
