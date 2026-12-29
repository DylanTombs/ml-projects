"""Shared bits: where things are, and two small fixes so the simulator's own trainer runs."""

import os
from pathlib import Path

os.environ.setdefault("SCIPY_ARRAY_API", "1")

HERE = Path(__file__).parent
SIMULATOR = Path(os.environ.get("DRONE_SIMULATOR", HERE / "simulator"))
STAGES = HERE / "stages"


def fix_trainer(trainer) -> None:
    """The trainer was written for an older crazyflow, which has since renamed a step and changed a function."""
    insert, build = trainer.insert_fn_before, trainer.RandTrajEnv.build_reset_randomization_fn

    def insert_renamed(pipeline, step, *rest, **options):
        return insert(pipeline, "integration" if step == "integrate" else step, *rest, **options)

    def build_reset(self, dynamics):
        theirs = build(self, dynamics)
        return lambda data, _default, mask: theirs(data, mask)

    trainer.insert_fn_before = insert_renamed
    trainer.RandTrajEnv.build_reset_randomization_fn = build_reset
