# ForceLab Expert Demonstration Collection & Phase Annotation

Each of the 8 ForceLab tasks provides **1,000 successful motion-planning demonstrations** at **20 Hz** control frequency (`pd_ee_delta_pose`), recording $224 \times 224 \times 3$ RGB, 18-D `qpos+qvel`, causal PhysX-substep-averaged 6-D TCP wrench, and discrete phase labels `phase_id` $\in \{0, 1, 2\}$.

| Task | Canonical `task_key` | Gym `env_id` | Collector Script |
|---|---|---|---|
| **Can Uprighting** | `can_uprighting` | `CanUprighting` | `task_force/data_collection/collect_can_uprighting.py` |
| **Occluded Grasping** | `occluded_grasping` | `OccludedGrasping` | `task_force/data_collection/collect_occluded_grasping.py` |
| **Stamping** | `stamping` | `Stamping` | `task_force/data_collection/collect_stamping.py` |
| **Weight Sorting** | `weight_sorting` | `WeightSorting` | `task_force/data_collection/collect_weight_sorting.py` |
| **Cylindrical Peg Insertion** | `cylindrical_peg_insertion` | `CylindricalPegInsertion` | `task_force/data_collection/collect_cylindrical_peg_insertion.py` |
| **USB Insertion** | `usb_insertion` | `USBInsertion` | `task_force/data_collection/collect_usb_insertion.py` |
| **Planar Erasing** | `planar_erasing` | `PlanarErasing` | `task_force/data_collection/collect_planar_erasing.py` |
| **Curved-Surface Erasing** | `curved_surface_erasing` | `CurvedSurfaceErasing` | `task_force/data_collection/collect_curved_surface_erasing.py` |
