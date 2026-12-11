"""Headless MP4 recorder for OmniContact runs.

Loaded automatically by Python when this folder is on PYTHONPATH
(Python imports `sitecustomize` at startup). It does nothing unless the
OMNI_VIDEO environment variable is set, so it is safe to leave on PYTHONPATH.

Usage (from OmniContact_sim2sim/):
    export OMNI_RECORDER_DIR="$PWD/tools/omni_recorder"
    PYTHONPATH="$OMNI_RECORDER_DIR${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl \
    OMNI_VIDEO="$PWD/out.mp4" python deploy_omnicontact/run_skill_omnicontact.py ... --headless

Optional environment variables:
    OMNI_VIDEO_FPS     frames per second of the video          (default 25)
    OMNI_VIDEO_SIZE    WIDTHxHEIGHT                            (default 960x544)
    OMNI_VIDEO_CAM     lookat_x,lookat_y,lookat_z,distance,azimuth,elevation
                       (default 1,0,0.9,6,90,-20 = the interactive viewer's camera)

How it works: wraps mujoco.mj_step so that every N physics steps the scene
is rendered off-screen and appended to the MP4. The runner code is untouched.
"""
import atexit
import os
import sys

_VIDEO_PATH = os.environ.get("OMNI_VIDEO")


def _install():
    import mujoco
    import numpy as np
    import imageio

    fps = float(os.environ.get("OMNI_VIDEO_FPS", "25"))
    width, height = (int(v) for v in os.environ.get("OMNI_VIDEO_SIZE", "960x544").lower().split("x"))
    cam_vals = [float(v) for v in os.environ.get("OMNI_VIDEO_CAM", "1,0,0.9,6,90,-20").split(",")]

    state = {"renderer": None, "writer": None, "cam": None, "stride": None, "count": 0, "frames": 0}
    orig_step = mujoco.mj_step

    def _setup(m):
        # The off-screen buffer must be at least as large as the video frame.
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        state["renderer"] = mujoco.Renderer(m, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = np.array(cam_vals[0:3])
        cam.distance, cam.azimuth, cam.elevation = cam_vals[3:6]
        state["cam"] = cam
        state["stride"] = max(1, round(1.0 / (fps * m.opt.timestep)))
        os.makedirs(os.path.dirname(os.path.abspath(_VIDEO_PATH)), exist_ok=True)
        state["writer"] = imageio.get_writer(_VIDEO_PATH, fps=fps, codec="libx264", quality=7, macro_block_size=16)
        print(f"[omni_recorder] recording to {_VIDEO_PATH} | {width}x{height} @ {fps:g} fps, "
              f"every {state['stride']} sim steps", flush=True)

    def mj_step_recording(m, d, *args, **kwargs):
        orig_step(m, d, *args, **kwargs)
        try:
            if state["renderer"] is None:
                _setup(m)
            if state["count"] % state["stride"] == 0:
                state["renderer"].update_scene(d, camera=state["cam"])
                state["writer"].append_data(state["renderer"].render())
                state["frames"] += 1
        except Exception as exc:  # never break the simulation because of the recorder
            print(f"[omni_recorder] recording disabled after error: {exc!r}", file=sys.stderr, flush=True)
            state["failed"] = True
            mujoco.mj_step = orig_step
        state["count"] += 1

    def _finish():
        if state["writer"] is None:
            return
        try:
            state["writer"].close()
        except Exception:
            state["failed"] = True
        if state.get("failed"):
            print(f"[omni_recorder] FAILED: video at {_VIDEO_PATH} is incomplete/corrupt "
                  f"(check free disk space / quota)", file=sys.stderr, flush=True)
        else:
            print(f"[omni_recorder] saved {state['frames']} frames -> {_VIDEO_PATH}", flush=True)

    mujoco.mj_step = mj_step_recording
    atexit.register(_finish)


if _VIDEO_PATH:
    try:
        _install()
    except Exception as exc:
        print(f"[omni_recorder] not active: {exc!r}", file=sys.stderr, flush=True)
