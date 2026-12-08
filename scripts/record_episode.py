"""Record one deterministic episode of a trained SAC policy as an mp4 video.

The policy acts with deterministic=True (the mean action, no sampling), and the episode is
drawn from --seed, so the same checkpoint and seed always give the same video.

One frame is rendered per policy step. A policy step lasts 33 control cycles of 1 ms, about
30 steps per second, so the video plays at roughly real time at 30 fps.

Run with the same environment as training (ROS and kinova-adapter sourced):
  PYTHONPATH=src:$PYTHONPATH KINOVA_SIM_MODELS_DIR=$KA/install/kinova_sim/share/kinova_sim/models \\
    ~/venvs/kinova_sim/bin/python scripts/record_episode.py \\
    --ckpt ~/kinova_learning/runs/train/<run>/final_model.zip --seed 0 \\
    --out ~/kinova_learning/runs/videos/<name>.mp4
"""

# MuJoCo picks its rendering back end when it is first imported, so the choice must be made
# before any import below. EGL renders on the GPU without a window or display.
import os
os.environ.setdefault('MUJOCO_GL', 'egl')

# Standard-library modules: command-line parsing and a temporary folder for the scene files.
import argparse
import tempfile

# Rendering, video writing, and the SAC algorithm that loads the checkpoint.
import imageio
import mujoco
import numpy as np
from stable_baselines3 import SAC

# This package: the list of available robot bodies and the insertion environment.
from portable_force_skill.bodies import BODIES
from portable_force_skill.envs.insertion import InsertionEnv

# Video frame rate. One frame per policy step (33 ms), so 30 fps is close to real time.
FPS = 30

# The camera. It looks at a point a little above the TRUE socket face, so the plug tip and the
# socket opening are both in view from the start height down to the seated position.
# Distance [m] from that point, and the viewing direction in degrees: azimuth is the turn
# around the world vertical axis, elevation is negative when looking down.
CAM_LOOKAT_ABOVE_FACE_M = 0.015
CAM_DISTANCE_M = 0.22
CAM_AZIMUTH_DEG = 120.0
CAM_ELEVATION_DEG = -15.0


# Reads the command-line options.
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    # The saved SAC model to run, e.g. final_model.zip or a checkpoint.
    p.add_argument('--ckpt', required=True)
    # The episode seed: it fixes the plug, the clearance, the start pose and all frame errors.
    p.add_argument('--seed', type=int, default=0)
    # Where the mp4 goes.
    p.add_argument('--out', required=True, help='output mp4 path')
    # Frame size in pixels. The scene's offscreen buffer is 640 x 480, so larger sizes fail.
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    # Which robot body to run on; only names registered in bodies.py are accepted.
    p.add_argument('--body', default='kinova_gen3_7dof', choices=sorted(BODIES))
    # Folder holding the simulation model files; read from the environment variable by default.
    p.add_argument('--models-dir', default=os.environ.get('KINOVA_SIM_MODELS_DIR'))
    return p.parse_args()


# Builds a free camera (not attached to any body) aimed at the socket.
# socket_origin: the TRUE socket face centre [m], BASE frame (the MuJoCo world frame here).
def make_camera(socket_origin):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(socket_origin) + np.array([0.0, 0.0, CAM_LOOKAT_ABOVE_FACE_M])
    cam.distance = CAM_DISTANCE_M
    cam.azimuth = CAM_AZIMUTH_DEG
    cam.elevation = CAM_ELEVATION_DEG
    return cam


# Draws the current simulation state from the camera and returns one RGB image.
def grab(renderer, data, cam):
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def main():
    args = parse_args()
    out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # The scene files for the episode go to a temporary folder that is removed at the end.
    with tempfile.TemporaryDirectory(prefix='record_episode_') as work_dir:
        env = InsertionEnv(body=args.body, models_dir=args.models_dir, work_dir=work_dir)
        model = SAC.load(os.path.expanduser(args.ckpt))
        renderer = None
        try:
            obs, _ = env.reset(seed=args.seed)

            # The body builds a new MuJoCo model on every reset, so the renderer is made after
            # the reset, on that model.
            renderer = mujoco.Renderer(env.body.arm.model, height=args.height, width=args.width)
            cam = make_camera(env.o_true)
            frames = [grab(renderer, env.body.arm.data, cam)]

            # Run the policy until the episode ends (success, abort or the time limit),
            # rendering one frame after every policy step.
            summary = None
            while summary is None:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                frames.append(grab(renderer, env.body.arm.data, cam))
                if terminated or truncated:
                    summary = info['episode_summary']

            imageio.mimsave(out, frames, fps=FPS)
        finally:
            # Release the GPU context before the interpreter exits, then the environment.
            if renderer is not None:
                renderer.close()
            env.close()

    print(f"plug_type     {summary['plug_type']}")
    print(f"clearance_m   {summary['clearance_m']:.6f}")
    print(f"termination   {summary['termination']}")
    print(f"length_steps  {summary['length_steps']}")
    print(f"max_phase     {summary['max_phase']}")
    print(f"final_lateral {summary['final_lateral_mm']:.3f} mm")
    print(f"final_fn      {summary['final_fn_N']:.3f} N")
    print(f"frames        {len(frames)} at {FPS} fps")
    print(f"video         {out}")


# Runs main() only when this file is run as a script, not when it is imported.
if __name__ == '__main__':
    main()
