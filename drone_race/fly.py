"""Fly each stage of your drone round the track."""

import argparse
import warnings
from pathlib import Path

import track

import gymnasium
import lsy_drone_racing.envs  # noqa: F401  adds the race to gymnasium
import mujoco
import numpy as np
import torch
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy
from lsy_drone_racing.utils import load_config, load_controller
from PIL import Image
from scipy.spatial.transform import Rotation

CAMERA = {"distance": 3.7, "azimuth": 125.0, "elevation": -30.0, "lookat": np.array([0.0, 0.0, 0.55])}
GOLD = (1.0, 0.75, 0.0)
EVERY = 2  # film every second step, which is 25 pictures a second
LONGEST = 1000


def open_track(level: int):
    config = load_config(track.SIMULATOR / f"config/level{level}.toml")
    config.sim.render = False
    env = gymnasium.make(
        config.env.id, freq=config.env.freq, sim_config=config.sim, sensor_range=config.env.sensor_range,
        control_mode="attitude", track=config.env.track, disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"), seed=1,
    )  # fmt: skip
    return config, JaxToNumpy(env)


def pilot(config, obs, info, brain: Path | None, speed: float):
    flyer = load_controller(track.SIMULATOR / "lsy_drone_racing/control/attitude_rl.py")(obs, info, config)
    if brain:
        flyer.agent.load_state_dict(torch.load(brain, map_location="cpu", weights_only=True))
    route = flyer.trajectory
    flyer.trajectory = route[np.linspace(0, len(route) - 1, int(len(route) / speed)).astype(int)]
    return flyer


def draw_trail(sim, path: list, reach: int = 110) -> None:
    """A tube behind the drone, thinner and fainter the older it is."""
    points = np.array(path[-reach::2])
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        length, fresh = np.linalg.norm(b - a), (i + 1) / len(points)
        if length < 1e-5:
            continue
        turn = Rotation.align_vectors([(b - a) / length], [[0, 0, 1]])[0].as_matrix().ravel()
        thick = 0.004 + 0.009 * fresh
        sim.viewer.viewer.add_marker(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=(a + b) / 2, mat=turn, emission=0.6,
            size=np.array([thick, thick, length / 2]), rgba=np.array([*GOLD, 0.15 + 0.85 * fresh]),
        )  # fmt: skip


def picture(env, path: list, size: tuple[int, int]) -> np.ndarray:
    race = env.unwrapped
    race.data, race.sim.mjx_data = race._render_sync(race.data, race.sim.mjx_data)
    race.sim.data = race.data.sim_data
    look = lambda: race.sim.render(mode="rgb_array", cam_config=CAMERA, width=size[0], height=size[1])
    if race.sim.viewer is None:
        look()  # the trail can only be drawn once the camera exists
    draw_trail(race.sim, path)
    return look()


def fly(config, env, brain: Path | None, speed: float = 1.0, size: tuple[int, int] | None = None) -> dict:
    """One flight. Give it a size to get pictures back as well."""
    obs, info = env.reset()
    flyer, path, film = pilot(config, obs, info, brain, speed), [np.array(obs["pos"])], []
    for step in range(1, LONGEST):
        action = flyer.compute_control(obs, info)
        obs, reward, crashed, stopped, info = env.step(action)
        over = crashed or stopped or flyer.step_callback(action, obs, reward, crashed, stopped, info)
        if over:
            break
        path.append(np.array(obs["pos"]))
        if size and step % EVERY == 0:
            film.append(picture(env, path, size))
    gates, total = int(obs["n_gates_passed"]), len(obs["gate_sequence"])
    return {"seconds": step / config.env.freq, "gates": gates, "total": total, "film": film}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=range(4), default=0, help="harder levels move things around")
    parser.add_argument("--speed", type=float, default=1.0, help="2 asks it to fly the route twice as fast")
    parser.add_argument("--save", type=Path, metavar="FOLDER", help="save a gif of every flight")
    args = parser.parse_args()
    if not 0.2 <= args.speed <= 5:
        raise SystemExit("--speed has to be between 0.2 and 5")
    stages = sorted(track.STAGES.glob("round_*.ckpt"))
    if not stages:
        raise SystemExit("Nothing trained yet. Run train.py first.")
    warnings.filterwarnings("ignore")
    config, env = open_track(args.level)
    for stage in stages:
        flight = fly(config, env, stage, args.speed, (540, 450) if args.save else None)
        ending = "finished" if flight["gates"] == flight["total"] else "crashed"
        print(f"{stage.stem.replace('_', ' ')}: {flight['gates']} of {flight['total']} gates, {ending} at {flight['seconds']:.1f} s")
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            first, *rest = [Image.fromarray(f) for f in flight["film"]]
            first.save(args.save / f"{stage.stem}.gif", save_all=True, append_images=rest, duration=40, loop=0)


if __name__ == "__main__":
    main()
