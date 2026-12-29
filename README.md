# ML projects you can run and change

Find a tumour in a brain scan, teach a drone to race, or train your own chess AI. Change the settings and see what breaks. The guide: [dylantombs.github.io/guides/ml-projects](https://dylantombs.github.io/guides/ml-projects/).

| | Project | What you can change |
|---|---|---|
| 1 | [`brain_scan/`](brain_scan/) | The patient, how noisy or blurry the scan is, and how sure the model has to be |
| 2 | [`drone_race/`](drone_race/) | How long it practises, how smoothly it has to fly, and how hard the track is |
| 3 | [`chess_ai/`](chess_ai/) | How long it thinks, how big its network is, and how long it trains |

## Start

Needs Python 3.10+.

```bash
git clone https://github.com/DylanTombs/ml-projects
cd ml-projects
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m brain_scan      # the brain scan checker
python -m chess_ai.play   # play the chess AI in your browser
```

The drones have [their own setup](#drone-racing).

Every brain scan slider is also an option, like `python -m brain_scan --patient 2 --noise 0.5`. Add `--help` to see them all, or `--save scan.png` to keep a picture.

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

## Chess AI

![The AI playing itself, with an arrow for each move it's considering](img/chess_ai.gif)

A small neural network trained on a laptop, plus a search that looks ahead before it moves. The green arrows are the moves it's considering, and thicker means it spent longer on that one.

- **Set the thoughts to 0:** it plays on instinct, with no looking ahead. See how much worse it gets.
- **Press AI vs AI** and watch it play itself.

### See how far up Stockfish it gets

Stockfish is one of the strongest chess programs there is, and it has a setting that makes it play weaker. Get [Stockfish](https://stockfishchess.org/download/), then:

```bash
python -m chess_ai.ladder
```

It plays 10 games at each level and moves up when it scores more than half.

The included model, after 40 minutes of training on a laptop, looking at 200 positions before each move:

| Stockfish level | Score | |
|---|---|---|
| 1320 | 9.5 / 10 | Beaten |
| 1470 | 8 / 10 | Beaten |
| 1620 | 7 / 10 | Beaten |
| 1770 | 6.5 / 10 | Beaten |
| 1920 | 4.5 / 10 | Not beaten |

Stockfish only gets 0.05 seconds a move here, and 10 games is a small sample, so your scores will move around a bit. Its full strength is far above the top of this ladder.

**Can you get yours higher?** Open an issue with your ladder and what you changed.

### Train your own

```bash
python -m chess_ai.data                 # 2 million positions Stockfish has already scored, from Lichess
python -m chess_ai.train --minutes 40   # works on a laptop
```

Things to try:

- **More positions:** `python -m chess_ai.data --positions 10000000`. Lichess has over a billion.
- **A bigger network:** `--width 128 --layers 12`. It learns more, but it's slower to train and slower to think.
- **More thinking:** `python -m chess_ai.ladder --thoughts 800`.
- **Let it learn from itself:** save the games it plays, and train it on the moves it settled on after thinking.

### How it works

1. [`board.py`](chess_ai/board.py) turns the board into 64 numbers, always seen from the side about to move.
2. [`model.py`](chess_ai/model.py) looks at them and gives two answers: which move looks best, and who is winning.
3. [`search.py`](chess_ai/search.py) uses those answers to look ahead, spending its time on the lines that seem promising. This is the idea behind AlphaZero.

## Credits

- The brain scan model and its trained weights are by [Mateusz Buda](https://github.com/mateuszbuda/brain-segmentation-pytorch) (MIT, licence in [`weights/`](weights/)), from [this paper](https://doi.org/10.1016/j.compbiomed.2019.05.002).
- The scans are from The Cancer Imaging Archive's TCGA-LGG collection, with outlines by the same authors, downloaded from [this copy](https://huggingface.co/datasets/Ehsan-rmz/lgg-mri-segmentation-research) (CC BY-NC-SA 4.0). They aren't stored in this repo.
- The drone simulator, track and training method are from [lsy_drone_racing](https://github.com/learnsyslab/lsy_drone_racing) by the Learning Systems Lab at TU Munich (MIT). `setup.sh` downloads it.
- Chess: positions from the [Lichess database](https://database.lichess.org/#evals) (CC0), scored by [Stockfish](https://github.com/official-stockfish/Stockfish). Chess rules by [python-chess](https://github.com/niklasf/python-chess). Inspired by DeepMind's [searchless_chess](https://github.com/google-deepmind/searchless_chess) and [tinypawn](https://github.com/Xtardy/tinypawn).

The code is MIT. The chess AI uses python-chess, which is GPL-3.0.
