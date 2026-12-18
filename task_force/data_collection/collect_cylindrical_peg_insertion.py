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
from dataclasses import asdict, dataclass
import json
import hashlib
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "ManiSkill"), str(ROOT / "task_force/data_collection/utils")]
ENV_ID = "CylindricalPegInsertion"
VERSION = "cylindrical_peg_insertion"


@dataclass
class ExpertConfig:
    tare_steps: int = 12
    target_travel_m: float = .032
    abort_force_n: float = 20.
    gripper: float = -.45
    hold_steps: int = 12
    force_sign: float = -1.
    force_enabled: bool = True
    probe_steps: int = 5
    lateral_target_m: float = .0024
    max_lateral_command_m: float = .0012

class ContactExpert:

    def __init__(self, config: ExpertConfig):
        self.c = config
        self.tare = []
        self.baseline_world = np.zeros(6, np.float32)
        self.start_tcp = None
        self.start_quaternion = None
        self.hold_tcp = None
        self.xy_target = None
        self.success_hold = 0
        self.stage = 0
        self.external = np.zeros(6, np.float32)
        self.ema = np.zeros(6, np.float32)
        self.unloading = False

    def action(self,env,wrench_world,step,success=False):
        import sapien
        from planning_pd_ee_delta_pose import delta_pose_to_pd_ee_delta
        c=self.c;p=np.asarray(env.agent.tcp.pose.sp.p)
        if self.start_tcp is None:
            self.start_tcp=p.copy();self.start_quaternion=env.agent.tcp.pose.sp.q.copy()
            self.xy_target=p[:2].copy();self.mode='approach';self.contact_z=None
            self.probe_count=0;self.probe_moments=[];self.probe_x_moments=[];self.passed=0
        dp=np.zeros(3)
        if step<c.tare_steps:
            self.stage=0
            if step>=c.tare_steps//2:
                self.tare.append(wrench_world.copy());self.baseline_world=np.median(self.tare,0).astype(np.float32)
            dp=self.start_tcp-p
        else:
            self.external=c.force_sign*(wrench_world-self.baseline_world)
            if not c.force_enabled:self.external[:]=0
            self.ema=.5*self.ema+.5*self.external
            f=self.ema[:3];tau=self.ema[3:];axial=max(0.,float(f[2]))
            moment=tau[0]-.054*f[1]
            self.stage=1
            if self.mode=='approach':
                dp[2]=-.0008
                if axial>.45:
                    self.mode='probe';self.contact_z=p[2]
                    self.probe_count=0;self.probe_moments=[];self.probe_x_moments=[]
            if self.mode=='probe':
                self.stage=2;dp[2]=np.clip(self.contact_z-.0007-p[2],-.0007,.0002)
                self.probe_count+=1
                if self.probe_count>=1:
                    self.probe_moments.append(float(moment))
                    self.probe_x_moments.append(float(tau[1]+.054*f[0]))
                if self.probe_count>=c.probe_steps:
                    direction=-np.sign(np.mean(self.probe_moments[:2]))
                    if direction==0:direction=1.
                    mx=float(np.median(self.probe_moments));my=float(np.median(self.probe_x_moments))
                    xratio=np.clip(-.6*my/max(abs(mx),.0001),-.36,.36)
                    self.search_direction=np.array([xratio,direction]);self.search_direction/=np.linalg.norm(self.search_direction)
                    self.xy_target=self.start_tcp[:2]+[np.clip(xratio*.002,-.0006,.0006),direction*.002]
                    self.search_center=self.xy_target.copy()
                    self.mode='align';self.align_count=0
            if self.mode=='align':
                self.stage=2;self.align_count+=1
                dp[2]=np.clip(.0003*(axial-2.),-.0006,.0003)
                if p[2]<self.contact_z-.001:
                    self.mode='pass';self.xy_target=p[:2].copy()
                elif self.align_count>=44:
                    self.search_center[1]=self.start_tcp[1]-(self.search_center[1]-self.start_tcp[1])
                    self.xy_target=self.search_center.copy();self.align_count=0
                elif self.align_count>=8:
                    j=min((self.align_count-8)//6,5)
                    xsign=1. if self.search_direction[0]>=0 else -1.
                    candidates=[(0.,.002),(xsign*.00065,.002),(-xsign*.00065,.002),
                                (0.,.0017),(xsign*.0005,.0017),(-xsign*.0005,.0017)]
                    dx,dy=candidates[j]
                    direction=np.sign(self.search_center[1]-self.start_tcp[1])
                    self.xy_target=self.start_tcp[:2]+[dx,direction*dy]
            if self.mode=='pass':
                self.stage=3;dp[2]=-.0008
                if p[2]<self.contact_z-.005:
                    self.mode='recenter';self.center_z=p[2]
                    self.xy_target=self.start_tcp[:2].copy()
            if self.mode=='recenter':
                self.stage=3;dp[2]=np.clip(self.center_z-p[2],-.0004,.0004)
                if np.linalg.norm(self.xy_target-p[:2])<.0002:
                    self.passed+=1;self.mode='finish' if self.passed==3 else 'approach'
            if self.mode=='finish':
                self.stage=3;dp[2]=-.0006
                if self.start_tcp[2]-p[2]>=c.target_travel_m:
                    self.mode='hold';self.hold_tcp=p.copy()
            dp[:2]=self.xy_target-p[:2]
            norm=np.linalg.norm(dp[:2])
            if norm>c.max_lateral_command_m:dp[:2]*=c.max_lateral_command_m/norm
            if self.mode=='hold':self.stage=4;dp=self.hold_tcp-p
            self.success_hold=self.success_hold+1 if success else 0
        self.unloading=bool(dp[2]>0)
        arm=env.agent.controller.controllers['arm'];tcp=env.agent.tcp.pose.sp
        root=env.agent.robot.pose.sp;local=root.to_transformation_matrix()[:3,:3].T@dp
        current=root.inv()*tcp;target=root.inv()*sapien.Pose(tcp.p,self.start_quaternion)
        rotation=(current*target.inv()).q
        action=np.asarray(delta_pose_to_pd_ee_delta(arm,sapien.Pose(local,rotation)),dtype=np.float32)
        return np.r_[np.clip(action,-1,1),c.gripper].astype(np.float32)


def array(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().copy()
    return np.asarray(x).copy()


def scalar(x):
    return float(array(x).reshape(-1)[0])


def rollout(env, seed, config, max_steps, reset_options=None):
    import torch
    from trajectory_recorder import capture_control_step_wrench_sources
    obs, info = env.reset(seed=seed, options=reset_options)
    base = env.unwrapped
    expert = ContactExpert(config)
    previous = np.zeros(6, np.float32)
    previous_world = previous.copy()
    data = {k: [] for k in ("qpos", "qvel", "tcp_pose", "rgb", "actions", "wrench", "world_wrench", "substeps", "world_substeps", "stage", "success", "depth", "xy", "external", "unloading", "socket_contact_force")}
    for key in ("peg_linear_speed", "peg_angular_speed", "peg_linear_speed_instantaneous", "peg_angular_speed_instantaneous"):
        data[key] = []
    data["peg_pose"] = []
    data["qpos_raw"] = []
    data["qvel_raw"] = []
    data["expert_mode"] = []
    mode_names=["approach","probe","align","pass","recenter","finish","hold"]
    error = None
    begin = time.perf_counter()
    fixed_hold_steps = 0
    for t in range(max_steps):
        action = expert.action(base, previous_world, t, bool(scalar(info.get("success", False))))
        fixed_hold_steps = fixed_hold_steps+1 if expert.stage == 4 else 0
        data["qpos_raw"].append(array(base.agent.robot.get_qpos())[0])
        data["qvel_raw"].append(array(base.agent.robot.get_qvel())[0])
        data["expert_mode"].append(mode_names.index(expert.mode))
        data["qpos"].append(array(obs["agent"]["qpos"])[0])
        data["qvel"].append(array(obs["agent"]["qvel"])[0])
        data["peg_pose"].append(array(base.peg.pose.raw_pose)[0])
        data["tcp_pose"].append(array(base.agent.tcp.pose.raw_pose)[0])
        camera = obs["sensor_data"]["base_camera"]["rgb"]
        data["rgb"].append(array(camera)[0, ..., :3].astype(np.uint8))
        data["actions"].append(action)
        data["wrench"].append(previous.copy())
        data["world_wrench"].append(previous_world.copy())
        data["external"].append(expert.external.copy())
        data["stage"].append(expert.stage)
        data["unloading"].append(expert.unloading)
        with capture_control_step_wrench_sources(base, base.agent, "cylindrical_peg_insertion", ["incoming_joint"], "parent_to_child") as (samples, _):
            obs, reward, terminated, truncated, info = env.step(torch.as_tensor(action[None], device=base.device))
        sub = np.stack(samples["incoming_joint"]["wrench"]).astype(np.float32)
        world_sub = np.stack(samples["incoming_joint"]["wrench_world"]).astype(np.float32)
        assert sub.shape == (int(base._sim_steps_per_control), 6), sub.shape
        data["substeps"].append(sub)
        data["world_substeps"].append(world_sub)
        previous = sub.mean(axis=0, dtype=np.float32)
        previous_world = world_sub.mean(axis=0, dtype=np.float32)
        data["success"].append(bool(scalar(info["success"])))
        for key in ("peg_linear_speed", "peg_angular_speed", "peg_linear_speed_instantaneous", "peg_angular_speed_instantaneous"):
            data[key].append(scalar(info[key]))
        geom = base._peg_insertion_geometry()
        data["depth"].append(scalar(geom["insertion_depth"]))
        data["xy"].append(scalar(geom["xy_distance"]))
        data["socket_contact_force"].append(sum((array(base.scene.get_pairwise_contact_forces(base.peg, actor))[0] for actor in [base.receptacle,*base.internal_gates]), np.zeros(3,np.float32)))
        if np.linalg.norm(previous[:3]) > config.abort_force_n:
            error = "force_abort"
            break
        if expert.success_hold >= config.hold_steps and fixed_hold_steps >= config.hold_steps:
            break
        if bool(scalar(truncated)):
            break
    data = {k: np.asarray(v) for k, v in data.items()}
    assert np.allclose(data["wrench"][1:], data["substeps"][:-1].mean(axis=1), atol=1e-5)
    peak = float(np.linalg.norm(data["substeps"].mean(axis=1)[:, :3], axis=1).max())
    passed = bool(data["success"].any() and data["success"][-config.hold_steps:].all() and len(data["success"]) >= config.hold_steps and (data["stage"][-config.hold_steps:] == 4).all() and error is None)
    meta = dict(seed=seed, success=passed, success_once=bool(data["success"].any()), num_steps=len(data["actions"]), duration_s=time.perf_counter()-begin, force_peak_n=peak, socket_contact_force_last_substep_peak_n=float(np.linalg.norm(data["socket_contact_force"],axis=1).max()), socket_offset_xy_m=array(base.socket_offset_xy_m)[0].tolist(), final_depth_mm=float(data["depth"][-1])*1000, final_xy_mm=float(data["xy"][-1])*1000, error=error, stage_counts={str(int(k)):int(v) for k,v in zip(*np.unique(data["stage"], return_counts=True))}, baseline_world=expert.baseline_world.tolist())
    meta["gate_offsets_xy_m"] = array(base.gate_offsets_xy_m)[0].tolist()
    return data, meta


def write_trajectory(h5, index, data, meta):
    g = h5.create_group(f"traj_{index}")
    def put(name, value):
        value = np.asarray(value)
        opts = dict(compression="gzip", compression_opts=1, shuffle=True)
        if value.ndim == 4:
            opts["chunks"] = (1, *value.shape[1:])
        g.create_dataset(name, data=value, **opts)
    for name in ("qpos", "qvel"):
        put(f"obs/agent/{name}", data[name].astype(np.float32))
    put("obs/sensor_data/base_camera/rgb", data["rgb"])
    put("obs/extra/force_sensor_force", data["wrench"][:, :3])
    put("obs/extra/force_sensor_moment", data["wrench"][:, 3:])
    phase = np.where(data["stage"] == 0, 0, np.where(data["stage"] == 1, 1, 2)).astype(np.int8)
    put("obs/extra/phase_id", phase)
    put("actions", data["actions"])
    put("action_loss_mask", np.ones(len(phase), dtype=bool))
    put("recovery_sample_weight", np.ones(len(phase), dtype=np.float32))
    put("stage_id", data["stage"].astype(np.int8))
    for name in ("substeps", "world_substeps", "world_wrench", "external", "depth", "xy", "success", "peg_pose", "qpos_raw", "qvel_raw", "expert_mode", "tcp_pose", "unloading", "socket_contact_force"):
        put(f"audit/{name}", data[name])
    for name in ("peg_linear_speed", "peg_angular_speed", "peg_linear_speed_instantaneous", "peg_angular_speed_instantaneous"):
        put(f"audit/{name}", data[name])
    g.attrs["episode_metadata"] = json.dumps(meta)
    h5.flush()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")
    temporary.replace(path)


def gate_sector_targets(count,worker):
    targets=np.full(8,count//8,dtype=int)
    targets[(np.arange(count%8)+worker)%8]+=1
    return targets


def sample_gates(seed,records,targets):
    rng=np.random.default_rng(seed)
    observed=np.bincount([r['gate_pattern'] for r in records],minlength=8)
    remaining=targets-observed
    pattern=int(rng.choice(8,p=remaining/remaining.sum()))
    signs=np.array([1. if pattern&(1<<gate) else -1. for gate in range(3)])
    radius=np.sqrt(rng.uniform(.0016**2,.0024**2,3))
    angle=rng.uniform(-np.deg2rad(20.),np.deg2rad(20.),3)
    offsets=np.stack([radius*np.sin(angle),signs*radius*np.cos(angle)],axis=-1)
    return pattern,offsets.tolist()


def main():
    p = argparse.ArgumentParser(description="Collect CylindricalPegInsertion demonstrations.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-episodes", type=int, default=10)
    p.add_argument("--seed-base", type=int, default=2026120000)
    p.add_argument("--sampler-worker-index", type=int, default=0)
    p.add_argument("--max-attempts", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--deadline-seconds", type=float, default=7.5*3600)
    p.add_argument("--min-free-gb", type=float, default=5.)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-force", action="store_true", help="Run force-blind expert ablation without force feedback")
    p.add_argument("--force-sign", type=float, default=-1.)
    p.add_argument("--socket-offset-xy-mm", type=float, nargs=2)
    p.add_argument("--save-failed-traces", type=int, default=0)
    args = p.parse_args()
    if args.num_episodes <= 0 or args.deadline_seconds <= 0 or args.max_steps < 20:
        p.error("positive episode/deadline budget and max_steps >=20 required")
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    args.gpu=0
    for idx, token in enumerate(sys.argv):
        if token == "--gpu" and idx + 1 < len(sys.argv):
            sys.argv[idx + 1] = "0"
        elif token.startswith("--gpu="):
            sys.argv[idx] = "--gpu=0"
    import h5py
    import torch
    import gymnasium as gym
    import task_force; task_force.register_all_forcelab_tasks()
    torch.cuda.set_device(args.gpu)
    torch.set_num_threads(2)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    h5path = out / "trajectory_rgb.h5"
    jsonpath = out / "trajectory_rgb.json"
    if h5path.exists() and not args.resume:
        raise FileExistsError(h5path)
    config = ExpertConfig(force_enabled=not args.no_force, force_sign=args.force_sign)
    records = []
    attempt_records = []
    if args.resume:
        prior = json.loads(jsonpath.read_text())
        if prior["metadata"]["expert_config"] != asdict(config):
            raise ValueError("resume expert differs")
        records = prior["episodes"]
        attempt_records = prior["attempts"]
    task_config = dict(start_mode="pregrasped", radial_clearance_m=.0005, gate_angle_max_deg=20., chamfer_width_m=.0001, chamfer_depth_m=.00015, fixture_offset_min_m=0., fixture_offset_max_m=0., easy_fraction=0., gate_offset_min_m=.0016, gate_offset_max_m=.0024, initial_inserted_depth_m=.006, gate_layout="lateral", gate_tilt_rad=0., encoder_position_resolution_rad=.0001, encoder_velocity_resolution_radps=.002, encoder_zero_error_rad=.0001, initial_gap_m=.004, ee_position_action_scale_m=.005, ee_rotation_action_scale_rad=.02, success_xy_numerical_tolerance_m=.00001)
    env = gym.make(ENV_ID, num_envs=1, obs_mode="rgb", control_mode="pd_ee_delta_pose", reward_mode="sparse", render_mode="rgb_array", max_episode_steps=args.max_steps, sim_backend=f"physx_cuda:{args.gpu}", render_backend=f"sapien_cuda:{args.gpu}", **task_config)
    source_paths = [
        "task_force/data_collection/collect_cylindrical_peg_insertion.py",
        "task_force/envs/cylindrical_peg_insertion.py",
        "task_force/envs/base_env.py",
        "task_force/data_collection/utils/trajectory_recorder.py",
        "task_force/data_collection/utils/planning_pd_ee_delta_pose.py",
        "ManiSkill/mani_skill/agents/robots/panda/panda.py",
        "ManiSkill/mani_skill/agents/base_agent.py",
        "ManiSkill/mani_skill/agents/controllers/base_controller.py",
        "ManiSkill/mani_skill/agents/controllers/pd_ee_pose.py",
        "ManiSkill/mani_skill/agents/controllers/pd_joint_pos.py",
        "ManiSkill/mani_skill/agents/controllers/utils/kinematics.py",
        "ManiSkill/mani_skill/envs/sapien_env.py",
    ]
    sources = [ROOT / relative for relative in source_paths]
    source_hashes = {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    if args.resume and prior["metadata"].get("source_sha256") != source_hashes:
        raise ValueError("resume source snapshot differs")
    start = time.monotonic()
    max_attempts = args.max_attempts or args.num_episodes*4
    reset_options = None if args.socket_offset_xy_mm is None else {"socket_offset_xy_m": (np.asarray(args.socket_offset_xy_mm)*0.001).tolist()}
    if args.resume:
        for key, value in dict(seed_base=args.seed_base, max_steps=args.max_steps, reset_options=reset_options, task_config=task_config, sampler_worker_index=args.sampler_worker_index).items():
            if prior["metadata"].get(key) != value:
                raise ValueError(f"resume {key} differs")
    previous_elapsed = float(prior["metadata"].get("elapsed_s", 0)) if args.resume else 0.
    def save_metadata(status):
        elapsed = previous_elapsed+time.monotonic()-start
        metadata = dict(collector_version=VERSION, num_episodes=len(records), target_num_episodes=args.num_episodes, max_steps=args.max_steps, seed_base=args.seed_base, reset_options=reset_options, source_sha256=source_hashes, task_config=task_config, status=status, elapsed_s=elapsed, expert_config=asdict(config), agent_state_mode="qpos_qvel", agent_state_dim=18, force_torque_source="incoming_joint", force_torque_aggregation="previous_control_interval_physx_substep_mean", force_torque_substeps_per_control=10, force_torque_timing="pre_action_causal", first_force_frame="zero", force_torque_first_frame="zero", phase_timing="pre_action", audit_geometry_timing="post_action", phase_contact_semantics="contact_history_including_unload_and_hold", include_failures=False, environment_start_mode="pregrasped")
        metadata["stage_labels"] = {"0":"tare", "1":"approach", "2":"contact_correction", "3":"recovery", "4":"hold"}
        metadata["audit_unloading_timing"] = "pre_action"
        metadata["success_velocity_source"] = "actual_peg_pose_delta_per_control_interval"
        metadata["terminal_fixed_target_hold_required"] = True
        metadata["sampling_mode"] = "balanced_2d_sign_patterns"
        metadata["gate_pattern_target_counts"] = gate_sector_targets(args.num_episodes,args.sampler_worker_index).tolist()
        metadata["sampler_worker_index"] = args.sampler_worker_index
        atomic_json(jsonpath, dict(env_info=dict(env_id=ENV_ID, env_kwargs=dict(control_mode="pd_ee_delta_pose", obs_mode="rgb", start_mode="pregrasped")), metadata=metadata, episodes=records, attempts=attempt_records))
    def stop_collection(signum, frame):
        raise KeyboardInterrupt(f"collection interrupted by signal {signum}")

    previous_sigterm = signal.signal(signal.SIGTERM, stop_collection)
    try:
        with h5py.File(h5path, "a") as h5:
            if len(h5)!=len(records):
                raise RuntimeError("H5/JSON count mismatch; inspect interrupted write before resuming")
            save_metadata("running")
            while len(records)<args.num_episodes and len(attempt_records)<max_attempts:
                if time.monotonic()-start > args.deadline_seconds:
                    break
                if shutil.disk_usage(out).free < args.min_free_gb*1024**3:
                    raise RuntimeError("disk reserve reached")
                seed=args.seed_base+len(attempt_records)
                targets=gate_sector_targets(args.num_episodes,args.sampler_worker_index)
                pattern, offsets=sample_gates(seed,records,targets)
                episode_options={**(reset_options or {}), "gate_offsets_xy_m":offsets}
                data, meta=rollout(env,seed,config,args.max_steps,episode_options)
                meta["gate_pattern"]=pattern
                meta["requested_gate_offsets_xy_m"]=offsets
                attempt_records.append(meta)
                if meta["success"]:
                    meta.update(episode_id=len(records), original_episode_id=seed)
                    write_trajectory(h5, len(records), data, meta)
                    records.append(meta)
                elif sum(not x["success"] for x in attempt_records)<=args.save_failed_traces:
                    np.savez_compressed(out/f"failed_{seed}.npz", **{k:v for k,v in data.items() if k!="rgb"})
                    from PIL import Image
                    Image.fromarray(data["rgb"][-1]).save(out/f"failed_{seed}.png")
                save_metadata("running")
                print(json.dumps(dict(attempt=len(attempt_records), accepted=len(records), **meta)), flush=True)
            save_metadata("complete" if len(records)==args.num_episodes else "incomplete")
    except BaseException:
        save_metadata("incomplete")
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        env.close()
    if len(records)!=args.num_episodes:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
