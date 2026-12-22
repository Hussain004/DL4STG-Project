# Ambiguity or Lost Belief? Memory Failure After Occlusion

CS434 DL4STG project by Muhammad Bin Tariq and Muhammad Hussain Habib.

## The question

A ball rolls behind a wall, and a model must guess where it will come out. When the guess is wrong, there are two possible reasons:

1. **Ambiguity:** nobody could have known. The ball can go on or turn back while hidden.
2. **Memory failure:** the model saw enough, but forgot it.

A better model can fix the second, never the first. We build simple worlds where we can work out the best possible guess, so we can measure the two separately.

## What we found

- With one ball that may turn back, about 80 to 90% of the error of the best models comes from ambiguity.
- A transformer that only sees the last few frames loses a ball hidden longer than that.
- In the CARLA driving simulator, no model with memory hit the pedestrian. Weak memory showed up as extra stops.

[Watch the CARLA driving test](https://youtu.be/CBg9iwngv94) (49 seconds).

## What is here

| Folder | Contents |
|---|---|
| `src/` | The two worlds, the best possible guess and the models |
| `scripts/main/` | Training and evaluation |
| `scripts/checks/` | Tests that the best possible guess is correct |
| `scripts/plot/` | Figures and tables |
| `scripts/carla/` | The driving test in CARLA |
| `results3/`, `results6/` | Results for one ball and two balls |
| `logs3/` | Training logs |
| `presentation/figs/` | Generated figures |

## Running it

Run everything from the repo root, after `export PYTHONPATH=$PWD/src:$PWD/scripts/main`. You need Python with PyTorch, NumPy and Matplotlib. Training needs a GPU, and trained weights are not included. The driving test also needs CARLA 0.9.16. The figures use the Google Sans font, which is not included.
