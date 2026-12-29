# ML projects you can run and change

Find a tumour in a brain scan, or teach a drone to race. Change the settings and see what breaks. The guide: [dylantombs.github.io/guides/ml-projects](https://dylantombs.github.io/guides/ml-projects/).

| | Project | What you can change |
|---|---|---|
| 1 | [`brain_scan/`](brain_scan/) | The patient, how noisy or blurry the scan is, and how sure the model has to be |
| 2 | [`drone_race/`](drone_race/) | How long it practises, how smoothly it has to fly, and how hard the track is |

The chess AI has its own repo: [chess-ladder](https://github.com/DylanTombs/chess-ladder).

## Start with the brain scan

Needs Python 3.10+.

```bash
git clone https://github.com/DylanTombs/ml-projects
cd ml-projects
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m brain_scan
```

Every slider is also an option, like `python -m brain_scan --patient 2 --noise 0.5`. Add `--help` to see them all, or `--save scan.png` to keep a picture.

## Brain scan checker

![The model going through a brain scan slice by slice and outlining the tumour](img/brain_scan.gif)

A neural network goes through an MRI scan slice by slice and outlines the tumour in red. A doctor's outline is in green, so you can see how close it got. On the right, the tumour builds up in 3D.

The 10 patients are ones the model never saw in training. Each scan is about 14 MB and downloads the first time you open it.

- **Open patient 2 and turn off "Keep only the biggest area":** the model marks healthy tissue near the top of the head.
- **Add noise or blur:** find the point where a scan you can still read stops working for the model.
- **Move "How sure it has to be":** low catches more of the tumour but also more healthy tissue. That trade-off is the hard part of medical AI.

**This is for learning, not for diagnosing anyone.**

To go further, train it yourself with the [original code](https://github.com/mateuszbuda/brain-segmentation-pytorch), or swap in a different scan dataset.

## Drone racing

![Drones from different stages of one training run, all flying the same track](img/drone_race.gif)

A drone learns to fly through gates by trial and error. It gets points for staying close to the route and loses them for crashing. The clip puts drones from the whole of one training run on the track together, red for the first rounds and green for the last.

It has its own setup, because the simulator needs Python 3.12 or 3.13 and about 1.7 GB. Tested on an Apple Silicon Mac.

```bash
./drone_race/setup.sh
drone_race/.venv/bin/python drone_race/train.py              # about a minute or two on a laptop
drone_race/.venv/bin/python drone_race/fly.py --save flights  # a gif of every stage
```

`train.py` keeps a copy of the drone at each stage, so you can watch it go from crashing straight away to finishing the track. `fly.py` shows them one at a time, with a gold line behind each.

- **Stop early:** `train.py --rounds 60`. See how little practice it can get away with.
- **Change the reward:** `train.py --smooth 0` stops punishing jerky flying, and `--smooth 5` punishes it a lot.
- **Ask for more speed:** `fly.py --speed 1.5` flies the route faster than it practised.
- **Make it harder:** `fly.py --level 2` moves the gates from where it expects them. Mine crashes after two. **Can you train one that finishes?**

Each training run replaces the last one, so copy `drone_race/stages/` if you want to keep it.

## Credits

- The brain scan model and its trained weights are by [Mateusz Buda](https://github.com/mateuszbuda/brain-segmentation-pytorch) (MIT, licence in [`weights/`](weights/)), from [this paper](https://doi.org/10.1016/j.compbiomed.2019.05.002).
- The scans are from The Cancer Imaging Archive's TCGA-LGG collection, with outlines by the same authors, downloaded from [this copy](https://huggingface.co/datasets/Ehsan-rmz/lgg-mri-segmentation-research) (CC BY-NC-SA 4.0). They aren't stored in this repo.
- The drone simulator, track and training method are from [lsy_drone_racing](https://github.com/learnsyslab/lsy_drone_racing) by the Learning Systems Lab at TU Munich (MIT). `setup.sh` downloads it.

MIT licence.
