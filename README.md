# 3D Rotation Representations

A visualization tool for 3D rotations. Drive a rigid body with Euler, Axis-Angle, or Quaternion, watch the local frame and gimbal follow, and play the motion between two captured poses.

<p align="center">
  <img src="docs/images/viewer.png" alt="Open3D viewer with Suzanne, RGB gimbal rings, and the control panel" width="920" />
</p>

Change Mode and the current pose is converted into Euler, Axis-Angle, or Quaternion parameters. The gimbal and interpolation method update with that choice.

## Gimbal lock

Euler angles lose a degree of freedom when two gimbal axes line up. In XYZ, that happens at pitch \(Y = \pm 90^\circ\): the outer and inner rings coincide, and yaw and roll turn the body about the same axis.

<p align="center">
  <img src="docs/images/gimbal-lock.png" alt="Euler XYZ gimbal lock at Y = 90 degrees, with aligned rings" width="920" />
</p>

## Interpolation

Capture a start pose and an end pose, then play Euler lerp, axis-angle lerp, or quaternion slerp. The viewer traces the path of the body axes through the clip.

<p align="center">
  <img src="docs/images/interpolation-path.png" alt="Euler lerp clip with RGB traces of the body-axis tips" width="920" />
</p>

The evaluation compares Euler ZYX lerp with quaternion slerp. Slerp follows the shortest rotation at constant angular speed. Euler lerp can wander and speed up or slow down along the way.

<p align="center">
  <img src="docs/images/body-axis-path.png" alt="Body +X axis path for Euler ZYX lerp and quaternion slerp" width="440" />
  <img src="docs/images/angular-velocity.png" alt="Angular velocity profiles for Euler ZYX lerp and quaternion slerp" width="440" />
</p>

## Evaluation

Round-trip conversion tests run on 1000 Haar-uniform rotations and report the maximum geodesic error. The same command writes the interpolation figures above.

```bash
python src/eval
```

## Run

Set up a virtual environment from `pyproject.toml` first. With uv:

```bash
uv sync
source .venv/bin/activate
```

```bash
python src/main.py
```
