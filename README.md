# Apex Driving Lab

Apex trains a neural network to steer, accelerate and brake on a simulated road. The policy sees lane position, heading, speed, upcoming curvature and traffic proximity. The simulator runs entirely in Python. The browser displays trial results and animates replay coordinates returned by Python.

## Run locally

With Python 3.10 or later, run `python3 serve.py` from this folder and open `http://127.0.0.1:3000` in your browser. Select **Train drivers**. Start with a small run to see how the experiment works. More generations and drivers take longer. Select an outcome in the trial table to watch that driver.

## Follow the code

- `apex.py` defines the road geometry, neural network, vehicle simulation, training and evaluation. Start with `policy()`, then follow one lap in `evaluate()` and one generation in `train()`.
- `routes.json` contains the three track outlines from Apex.
- `serve.py` serves the dashboard and passes training and replay requests to Python.
- `web/` contains the browser interface.

Training uses neuroevolution. Apex evaluates a population of neural networks, selects promising drivers using the main track and six practice scenarios, and mutates their weights to create the next population. The generation-one champion and final champion drive the same six held-out trials. A seed makes repeated runs reproducible within this Python version of Apex. The Python random generator and initialization differ from the previous JavaScript implementation, so its benchmark figures do not carry over.

The dashboard runs one experiment at a time and keeps its results in memory for the current page. This is an educational driving simulation.
