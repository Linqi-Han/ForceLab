from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_DC_DIR = _Path(__file__).resolve().parent
_REPO_ROOT = _DC_DIR.parents[1]
_UTILS_DIR = _DC_DIR / "utils"
for _p in (_REPO_ROOT, _REPO_ROOT / "ManiSkill", _UTILS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'ManiSkill'), str(ROOT), str(ROOT/'task_force/data_collection/utils')]
ENV_ID = 'USBInsertion'


def arr(x):
    return x.detach().cpu().numpy().copy() if hasattr(x, 'detach') else np.asarray(x)


def scalar(x):
    return float(arr(x).reshape(-1)[0])


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def pose(x):
    return x.sp if hasattr(x, 'sp') else x


def servo(base, target, max_translation=.003):
    import sapien
    from mani_skill.trajectory.utils.actions.conversion import delta_pose_to_pd_ee_delta
    current = pose(base.agent.tcp.pose)
    dp = np.asarray(target.p-current.p)
    norm = np.linalg.norm(dp)
    if norm > max_translation:
        dp *= max_translation/norm
    ri = pose(base.agent.robot.pose).inv()
    c0 = ri*current
    c1 = ri*sapien.Pose(current.p+dp, target.q)
    delta = sapien.Pose(c1.p-c0.p, (c0*c1.inv()).q)
    arm = arr(delta_pose_to_pd_ee_delta(base.agent.controller.controllers['arm'], delta)).reshape(6)
    grip = base._normalized_panda_gripper_action(base.planning_grasp_hold_width)
    return np.r_[np.clip(arm, -1., 1.), grip].astype(np.float32)


def target_pose(base, depth):
    import sapien
    mount = sapien.Pose(arr(base._planning_mount_local_p), arr(base._planning_mount_local_q))
    plug = pose(base.port.pose)*sapien.Pose([0, 0, base.port_outer_half[2]-depth+base.usb_half_size[2]])
    return plug*mount.inv()


def rotation(p):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(p.q)[[1, 2, 3, 0]]).as_matrix()


def tick(env, action):
    import torch
    from trajectory_recorder import capture_control_step_wrench_sources
    b = env.unwrapped
    with capture_control_step_wrench_sources(b, b.agent, 'usb_insertion',
            ['incoming_joint'], 'parent_to_child') as (samples, _):
        obs, _, terminated, truncated, info = env.step(torch.tensor(action[None], device=b.device))
    sub = np.stack(samples['incoming_joint']['wrench']).astype(np.float32)
    if sub.shape != (b._sim_steps_per_control, 6) or not np.isfinite(sub).all():
        raise RuntimeError(f'invalid substep wrench: {sub.shape}')
    return obs, info, sub, bool(scalar(terminated)), bool(scalar(truncated))


def make_env(max_steps=320, rgb=True):
    import torch
    import gymnasium as gym
    import task_force; task_force.register_all_forcelab_tasks()
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    return gym.make(ENV_ID, num_envs=1, obs_mode='rgb' if rgb else 'state_dict',
        control_mode='pd_ee_delta_pose', reward_mode='none', render_mode='rgb_array',
        sim_backend='physx_cuda', render_backend='sapien_cuda', max_episode_steps=max_steps)


def calibrate(out):
    import torch
    env = make_env(800, rgb=False)
    env.reset(seed=710001)
    b = env.unwrapped
    target = target_pose(b, -.005)
    for _ in range(130):
        tick(env, servo(b, target))
    if np.linalg.norm(pose(b.agent.tcp.pose).p-target.p) > .001:
        raise RuntimeError('instrument calibration failed to reach free-space pose')
    load = np.zeros(3)
    original = b._before_simulation_step
    def known_load():
        original()
        world = rotation(pose(b.agent.tcp.pose))@load
        b.usb.apply_force(torch.tensor(world[None], device=b.device, dtype=torch.float32)
                          if b.gpu_sim_enabled else world.astype(np.float32))
    b._before_simulation_step = known_load
    rows = []
    for cmd in [[0,0,0], [2,0,0], [-2,0,0], [0,2,0], [0,-2,0], [0,0,2], [0,0,-2],
                [1,-1,1], [-1,1,-1]]:
        load = np.asarray(cmd, dtype=float)
        values = []
        for i in range(30):
            _, _, sub, _, _ = tick(env, servo(b, target))
            if i >= 20:
                values.append(sub.mean(0))
        rows.append(dict(applied_tcp=load.tolist(), sensor=np.mean(values, axis=0).tolist()))
    w = np.asarray([r['sensor'] for r in rows])
    f = np.asarray([r['applied_tcp'] for r in rows])
    fit = np.linalg.lstsq(np.c_[f[:7], np.ones(7)], w[:7], rcond=None)[0]
    response = fit[:3]
    inverse = np.linalg.pinv(response, rcond=1e-4)
    predicted = (w-fit[3])@inverse
    rmse = float(np.sqrt(np.mean((predicted[7:]-f[7:])**2)))
    result = dict(matrix=inverse.tolist(), intercept=fit[3].tolist(), rows=rows,
        predictions=predicted.tolist(), heldout_rmse_n=rmse,
        rank=int(np.linalg.matrix_rank(response)), condition=float(np.linalg.cond(response)))
    write_json(out, result)
    env.close()
    if result['rank'] != 3 or result['condition'] > 100 or rmse > .30:
        raise RuntimeError(f'wrench calibration failed: {result}')


def rollout(env, seed, cell, calibration, gains=(.00035, .00022), save_rgb=True):
    import sapien
    obs, info = env.reset(seed=int(seed), options={'carrier_stratum':int(cell)})
    b = env.unwrapped
    rng = np.random.default_rng(seed+4781)
    waypoints = [target_pose(b, -.040), target_pose(b, -.003)]
    if seed % 4 == 0:
        p = waypoints[0]
        waypoints[0] = sapien.Pose(p.p+np.r_[rng.uniform(-.003,.003,2),0], p.q)
    stage = 0
    dwell = 0
    tare = []
    baseline = np.zeros(6)
    previous = np.zeros(6, dtype=np.float32)
    filtered = np.zeros(3)
    settled = 0
    admittance_target = None
    records = {k:[] for k in ['qpos','qvel','rgb','actions','wrench','substeps','stage','external',
        'success','damaged','depth','xy_error','seat_force','hold_count','tcp_pose']}
    begin = time.monotonic()
    for t in range(320):
        current = pose(b.agent.tcp.pose)
        action_stage = stage
        local_external = np.zeros(3)
        if stage < 2:
            target = waypoints[stage]
            action = servo(b, target, max_translation=float(rng.uniform(.0024,.0032)))
            angular = 2*np.arccos(np.clip(abs(np.dot(current.q, target.q)),0,1))
            if np.linalg.norm(current.p-target.p)<.0007 and angular<.025:
                dwell += 1
            else:
                dwell = 0
            if dwell >= 4:
                stage += 1; dwell = 0
        elif stage == 2:
            action = servo(b, waypoints[1])
            dwell += 1
            if dwell > 6:
                tare.append(previous.copy())
            if dwell >= 20:
                baseline = np.median(tare, axis=0)
                admittance_target = current.p.copy()
                stage = 3
        else:
            tcp_force = (previous-baseline)@calibration
            local_external = rotation(pose(b.port.pose)).T@rotation(current)@tcp_force
            filtered = .45*filtered+.55*local_external
            delta = np.r_[np.clip(gains[0]*filtered[:2],-.00035,.00035),
                           np.clip(gains[1]*(filtered[2]-2.1),-.00030,.00030)]
            admittance_target += rotation(pose(b.port.pose))@delta
            displacement = admittance_target-current.p
            displacement = np.clip(displacement, -.004, .004)
            admittance_target = current.p+displacement
            target = sapien.Pose(admittance_target, waypoints[1].q)
            action = servo(b, target, max_translation=.004)
            if np.linalg.norm(filtered[:2])<.22 and 1.65<filtered[2]<2.65:
                settled += 1
            else:
                settled = 0
        records['qpos'].append(arr(b.agent.robot.get_qpos())[0])
        records['qvel'].append(arr(b.agent.robot.get_qvel())[0])
        if save_rgb:
            records['rgb'].append(arr(obs['sensor_data']['base_camera']['rgb'])[0,...,:3].astype(np.uint8))
        records['actions'].append(action)
        records['wrench'].append(previous.copy())
        records['stage'].append(action_stage)
        records['external'].append(local_external)
        records['tcp_pose'].append(np.r_[current.p,current.q])
        obs, info, sub, terminated, truncated = tick(env, action)
        records['substeps'].append(sub)
        previous = sub.mean(0, dtype=np.float32)
        for name,key in [('success','success'),('damaged','carrier_damaged'),('depth','tip_depth'),
                         ('xy_error','carrier_error_m'),('seat_force','carrier_seating_force_n'),
                         ('hold_count','carrier_hold_count')]:
            records[name].append(scalar(info[key]))
        if settled >= 30 or truncated or scalar(info['carrier_damaged']):
            break
    data = {k:np.asarray(v) for k,v in records.items()}
    n = len(data['actions'])
    success = n>=10 and bool(data['success'][-10:].all()) and not data['damaged'].any()
    meta = dict(seed=int(seed),carrier_stratum=int(cell),num_steps=n,success=success,
        success_once=bool(data['success'].any()),duration_s=time.monotonic()-begin,
        final_xy_error_m=float(data['xy_error'][-1]),final_depth_m=float(data['depth'][-1]),
        final_seating_force_n=float(data['seat_force'][-1]),
        carrier_offset_xy_m=arr(b.carrier_offset_xy_m)[0].tolist(),
        carrier_seat_depth_m=scalar(b.carrier_seat_depth_m),gains=list(gains))
    return data, meta


def save_episode(path, data, meta):
    import h5py
    tmp = path.with_suffix('.h5.tmp')
    with h5py.File(tmp,'w') as f:
        g = f.create_group('traj_0')
        def put(key, value):
            value = np.asarray(value)
            opts = dict(compression='gzip',compression_opts=1,shuffle=True)
            if value.ndim == 4:
                opts['chunks'] = (1,*value.shape[1:])
            g.create_dataset(key,data=value,**opts)
        for k in ['qpos','qvel']:
            put('obs/agent/'+k,data[k].astype(np.float32))
        put('obs/sensor_data/base_camera/rgb',data['rgb'])
        put('obs/extra/force_sensor_force',data['wrench'][:,:3])
        put('obs/extra/force_sensor_moment',data['wrench'][:,3:])
        put('obs/extra/phase_id',np.where(data['stage']<2,0,np.where(data['stage']==2,1,2)).astype(np.int8))
        put('actions',data['actions'])
        put('action_loss_mask',np.ones(len(data['actions']),bool))
        put('recovery_sample_weight',np.ones(len(data['actions']),np.float32))
        for k in ['substeps','stage','external','success','damaged','depth','xy_error','seat_force','hold_count','tcp_pose']:
            put('audit/'+k,data[k])
        g.attrs['episode_metadata'] = json.dumps(meta)
        f.flush()
    with tmp.open('rb') as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description="Collect USBInsertion demonstrations.")
    p.add_argument('--calibrate',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--worker',type=int,default=0)
    p.add_argument('--num-workers',type=int,default=1)
    p.add_argument('--num-episodes',type=int,default=1000)
    p.add_argument('--seed-base',type=int,default=720000000)
    p.add_argument('--max-attempts',type=int,default=3000)
    p.add_argument('--save-failed-traces',action='store_true')
    a = p.parse_args()
    if a.calibrate:
        calibrate(a.calibrate);return
    if a.output_dir is None or a.calibration is None:
        p.error('--output-dir and --calibration are required unless --calibrate is set')
    out = a.output_dir;out.mkdir(parents=True,exist_ok=True)
    calibration = np.asarray(json.loads(a.calibration.read_text())['matrix'])
    gains_path = a.calibration.parent/'expert_gains.json'
    gains = tuple(json.loads(gains_path.read_text())['gains']) if gains_path.exists() else (.00035,.00022)
    env = make_env()
    accepted = sorted(out.glob('episode_*.h5'))
    identity = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
        Path(__file__).resolve(),ROOT/'task_force/envs/usb_insertion.py',
        ROOT/'task_force/envs/base_env.py']}
    calibration_sha = hashlib.sha256(a.calibration.read_bytes()).hexdigest()
    import h5py
    for i,path in enumerate(accepted):
        assert path.name == f'episode_{i:04d}.h5', 'noncontiguous episode journal'
        with h5py.File(path) as f:
            prior = json.loads(f['traj_0'].attrs['episode_metadata'])
            assert prior['source_sha256']==identity and prior['calibration_sha256']==calibration_sha
            assert prior['gains']==list(gains), 'resume expert configuration differs'
    journal = out/'attempts.jsonl'
    attempts = sum(1 for _ in journal.open()) if journal.exists() else 0
    try:
        while len(accepted)<a.num_episodes:
            if attempts>=a.max_attempts:
                raise RuntimeError('attempt budget exhausted')
            index = len(accepted)*a.num_workers+a.worker
            cell = index%32
            seed = a.seed_base+a.worker*1000000+attempts
            data, meta = rollout(env,seed,cell,calibration,gains=gains)
            meta.update(source_sha256=identity,calibration_sha256=calibration_sha)
            with journal.open('a') as f:
                f.write(json.dumps(meta)+'\n');f.flush();os.fsync(f.fileno())
            attempts += 1
            if meta['success']:
                path = out/f'episode_{len(accepted):04d}.h5'
                save_episode(path,data,meta);accepted.append(path)
            elif a.save_failed_traces and attempts % 10 == 0:
                np.savez_compressed(out/'last_failure.npz',**{k:v for k,v in data.items() if k!='rgb'})
            write_json(out/'status.json',dict(accepted=len(accepted),target=a.num_episodes,
                attempts=attempts,last=meta,time=time.time()))
            print(json.dumps(dict(accepted=len(accepted),attempt=attempts,**meta)),flush=True)
        write_json(out/'completed.json',dict(episodes=len(accepted),attempts=attempts,gains=list(gains)))
        write_json(out/'dataset_summary.json',dict(
            env_id=ENV_ID,
            control_mode='pd_ee_delta_pose',
            force_torque_source='incoming_joint',
            force_torque_timing='pre_action_causal',
            force_torque_aggregation='previous_control_interval_physx_substep_mean',
            force_torque_first_frame='zero',
            episodes=len(accepted),
            attempts=attempts,
        ))
    finally:
        env.close()


if __name__ == '__main__':
    main()
