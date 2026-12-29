"""Train a racing drone from nothing, keeping a copy at each stage so you can watch it improve."""

import argparse

import track

import torch
from lsy_drone_racing.control import train_rl as trainer

ROUND = 8192  # steps of practice in one round
KEEP = (0, 3, 8, 15, 25, 40, 60, 90, 130)


def keep_copies(updates_per_round: int) -> None:
    """Saves the drone's brain during training, by watching how often it learns."""
    brains = []

    class Brain(trainer.Agent):
        def __init__(self, *sizes):
            super().__init__(*sizes)
            brains.append(self)
            save(self, 0)

    class Learner(torch.optim.AdamW):
        updates = 0

        def step(self, *args, **options):
            result = super().step(*args, **options)
            Learner.updates += 1
            rounds, left = divmod(Learner.updates, updates_per_round)
            if left == 0 and rounds in KEEP:
                save(brains[0], rounds)
            return result

    trainer.Agent, trainer.optim.AdamW = Brain, Learner


def save(brain, rounds: int) -> None:
    torch.save(brain.state_dict(), track.STAGES / f"round_{rounds:03d}.ckpt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=183, help="how long to practise")
    parser.add_argument("--smooth", type=float, default=1.0, help="how much it's punished for jerky flying")
    parser.add_argument("--luck", type=int, default=42, help="a different number gives a different run")
    args = parser.parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds has to be at least 1")
    track.STAGES.mkdir(exist_ok=True)
    for old in track.STAGES.glob("round_*.ckpt"):  # so a shorter run doesn't leave the last drone's stages behind
        old.unlink()
    track.fix_trainer(trainer)
    settings = trainer.Args.create(total_timesteps=args.rounds * ROUND, d_act_xy_coef=args.smooth, seed=args.luck)
    keep_copies(settings.update_epochs * settings.num_minibatches)
    trainer.train_ppo(settings, track.STAGES / f"round_{args.rounds:03d}.ckpt", torch.device("cpu"), "cpu", False)
    print("Now watch it: drone_race/.venv/bin/python drone_race/fly.py")


if __name__ == "__main__":
    main()
