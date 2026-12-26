# APEX-DRIVING-LAB
Python driving simulator that uses neuroevolution to train neural networks to steer, accelerate, and brake. Includes a browser dashboard for comparing drivers on held-out tracks and replaying their laps.


## Run locally

With Python 3.10 or later, run `python3 serve.py` from this folder and open `http://127.0.0.1:3000` in your browser. Select **Train drivers**. Start with a small run to see how the experiment works. More generations and drivers take longer. Select an outcome in the trial table to watch that driver.

## Reproduce a small experiment

The dashboard runs with the Python standard library; no third-party packages are needed. After starting `python3 serve.py`, enter these settings and select **Train drivers**:

| Setting | Value |
| --- | ---: |
| Training seed | 808 |
| Generations | 4 |
| Drivers | 16 |
| Traffic cars | 0 |

On the current Python implementation, the reference run completes **0/6** held-out laps for the generation-one champion and **6/6** for the final champion. Repeating the same settings returns the same trial results. The six rows cover Pine Ridge, Copper Mesa and Glacier Pass, each with variants 2001 and 2002.

### Read the results

- **Generation 1** is the best driver selected in the first generation; **Champion** is the best driver retained across the training run, not necessarily the last generation's best driver.
- Each cell reports the trial outcome and rounded percentage of lap progress. `Finished` means the driver completed the lap; `Off track`, `Collision` and `Timeout` are different failures. Select a cell to replay that exact driver on the same trial.
- The two columns use the same held-out variants, separate from the scenarios used to select drivers during training. This makes them a useful controlled comparison, but one seed with zero traffic and six trials is not evidence of general driving ability. Keep the seed, traffic setting and evaluation conditions fixed when comparing configurations, and use additional seeds for a broader comparison.

If port 3000 is in use, start `python3 serve.py --port 3001` and open `http://127.0.0.1:3001` instead. Stop the server with Ctrl+C when finished.

## Follow the code

- `apex.py` defines the road geometry, neural network, vehicle simulation, training and evaluation. Start with `policy()`, then follow one lap in `evaluate()` and one generation in `train()`.
- `routes.json` contains the three track outlines from Apex.
- `serve.py` serves the dashboard and passes training and replay requests to Python.
- `web/` contains the browser interface.

Training uses neuroevolution. Apex evaluates a population of neural networks, selects promising drivers using the main track and six practice scenarios, and mutates their weights to create the next population. The generation-one champion and final champion drive the same six held-out trials. A seed makes repeated runs reproducible within this Python version of Apex. The Python random generator and initialization differ from the previous JavaScript implementation, so its benchmark figures do not carry over.

The dashboard runs one experiment at a time and keeps its results in memory for the current page. This is an educational driving simulation.
