"""Train and evaluate neural driving policies in the Apex simulator."""
from dataclasses import dataclass
from functools import lru_cache
import json
from math import atan2, ceil, cos, floor, hypot, sin, tanh
from pathlib import Path
from random import Random

DT = 1 / 30
MAX_TICKS = 52 * 30
EDGE = 38
WEIGHTS = 126
ROUTES = json.loads(Path(__file__).with_name("routes.json").read_text())
PRACTICE = (23, 36, 47, 52, 63, 78)


@dataclass
class Point:
    x: float
    y: float
    angle: float = 0
    curvature: float = 0
    near: float = 0
    middle: float = 0
    far: float = 0


@lru_cache(maxsize=32)
def track(route, variant=0):
    rng = Random(1027 * variant + route)
    points = ROUTES[route]["points"]
    if variant:
        points = [(x + rng.uniform(-10, 10), y + rng.uniform(-10, 10)) for x, y in points]
    samples = []
    for index in range(len(points)):
        a, b, c, d = (points[(index + offset) % len(points)] for offset in (-1, 0, 1, 2))
        for step in range(100):
            t = step / 100
            samples.append(tuple(
                q + .5 * t * (r - p + t * (2*p - 5*q + 4*r - s + t * (3*(q-r) + s-p)))
                for p, q, r, s in zip(a, b, c, d)
            ))
    samples.append(samples[0])
    path = []
    distance = 0
    for (x, y), (next_x, next_y) in zip(samples, samples[1:]):
        segment = hypot(next_x - x, next_y - y)
        if not segment:
            continue
        while len(path) < distance + segment:
            ratio = (len(path) - distance) / segment
            path.append(Point(x + ratio*(next_x-x), y + ratio*(next_y-y)))
        distance += segment
    path = path[:floor(distance + .5)]
    length = len(path)
    for index, point in enumerate(path):
        a, b = path[(index-3) % length], path[(index+3) % length]
        point.angle = atan2(b.y-a.y, b.x-a.x)

    def bend(index, radius):
        angle = path[(index+radius) % length].angle - path[(index-radius) % length].angle
        return atan2(sin(angle), cos(angle)) / (2*radius)

    for index, point in enumerate(path):
        point.curvature = bend(index, 4)
        point.near = bend(index+8, 17) * 65
        point.middle = bend(index+50, 32) * 65
        point.far = bend(index+103, 42) * 65
    return path


def traffic_for(length, route, variant, count):
    rng = Random(variant*7143 + route)
    speed = rng.uniform(39, 50) if variant else 44
    return [
        (length*(index+.47+(rng.uniform(-.135, .135) if variant else 0))/count,
         (1 if (index+variant) % 2 else -1)*(rng.uniform(12, 17) if variant else 15), speed)
        for index in range(count)
    ]


def policy(weights, inputs):
    """A tanh hidden layer plus direct input connections to each output."""
    def activation(start):
        total = weights[start]
        for index, value in enumerate(inputs, start+1):
            total += weights[index]*value
        return total

    hidden = [tanh(activation(start)) for start in range(0, 88, 11)]
    outputs = []
    for start in (88, 107):
        total = activation(start)
        for index, value in enumerate(hidden, start+11):
            total += weights[index]*value
        outputs.append(tanh(total))
    return outputs


def evaluate(weights, route, variant, traffic_count, replay=False):
    path = track(route, variant)
    length = len(path)
    traffic = traffic_for(length, route, variant, traffic_count)
    distance = offset = heading = 0
    speed = 66
    frames = []

    def frame(tick):
        point = path[floor(distance+.5) % length]
        vehicles = [[point.x-sin(point.angle)*offset, point.y+cos(point.angle)*offset,
                     point.angle+heading]]
        for start, lane, pace in traffic:
            point = path[floor(start+pace*DT*tick+.5) % length]
            vehicles.append([point.x-sin(point.angle)*lane, point.y+cos(point.angle)*lane, point.angle])
        frames.append(vehicles)

    if replay:
        frame(0)
    for tick in range(1, MAX_TICKS+1):
        point = path[floor(distance+.5) % length]
        proximity = [0, 0]
        for start, lane, pace in traffic:
            gap = (start+pace*DT*(tick-1)-distance+24) % length - 24
            side = int(lane >= 0)
            proximity[side] = max(proximity[side], min(1, (145-gap)/100))
        steering, pedal = policy(weights, (
            offset/30, heading*2.5, point.near, point.middle, point.far,
            (speed-80)/60, *proximity, abs(point.middle), abs(point.far)
        ))
        speed = max(0, min(155, speed+DT*(pedal*(34 if pedal > 0 else 58)-.00072*speed**2-2)))
        curvature = steering*min(.032, 145/max(1, speed**2))
        step = speed*cos(heading)*DT/max(.35, 1-point.curvature*offset)
        offset += speed*sin(heading)*DT
        heading += speed*curvature*DT - point.curvature*step
        distance += step
        extent = 5.5*abs(cos(heading)) + 11*abs(sin(heading))
        collision = any(
            abs((start+pace*DT*tick-distance+length/2) % length-length/2) < 22
            and abs(offset-lane) < 5.5+extent for start, lane, pace in traffic
        )
        outcome = ""
        if collision:
            outcome = "Collision"
        elif abs(offset)+extent > EDGE or abs(heading) > 1.35:
            outcome = "Off track"
        elif distance >= length:
            outcome = "Finished"
        elif speed < 1 or tick == MAX_TICKS:
            outcome = "Timeout"
        if replay and (tick % 3 == 0 or outcome):
            frame(tick)
        if outcome:
            break
    progress = min(1, distance/length)
    score = (1+.50*(1-tick/MAX_TICKS) if outcome == "Finished"
             else min(.999, progress)*(1-.23*tick/MAX_TICKS))
    result = {"outcome": outcome, "progress": progress, "seconds": tick*DT, "score": score}
    if replay:
        result["frames"] = frames
    return result


def train(generations, seed, population=64, route=0, traffic=4):
    rng = Random(seed)
    drivers = [[rng.uniform(-.45, .45) for _ in range(WEIGHTS)] for _ in range(population)]
    parents_count = ceil(population / 8)
    champion = None
    history = []
    for generation in range(1, generations+1):
        results = [(weights, evaluate(weights, route, 0, traffic)) for weights in drivers]
        results.sort(key=lambda pair: pair[1]["score"], reverse=True)
        finalists = []
        for weights, primary in results[:parents_count*2]:
            scores = [evaluate(weights, (route+i) % len(ROUTES), variant, traffic)["score"]
                      for i, variant in enumerate(PRACTICE)]
            fitness = .25*primary["score"] + .60*sum(scores)/len(scores) + .15*min(*scores, primary["score"])
            finalists.append((fitness, weights))
        finalists.sort(key=lambda pair: pair[0], reverse=True)
        fitness, weights = finalists[0]
        if champion is None or fitness > champion["fitness"]:
            champion = {"weights": weights, "fitness": fitness, "generation": generation}
        if generation == 1:
            initial = champion
        history.append({
            "generation": generation,
            "mean_progress": sum(result["progress"] for _, result in results)/population,
            "finished": sum(result["outcome"] == "Finished" for _, result in results),
        })
        parents = [champion["weights"]]
        for _, candidate in finalists + [(0, results[0][0])]:
            if len(parents) == parents_count:
                break
            if candidate not in parents:
                parents.append(candidate)
        drivers = list(parents)
        while len(drivers) < population:
            parent = parents[floor(rng.random()**2*len(parents))]
            rate = rng.uniform(.12, .78)
            scale = (.04, .11, .18, .36)[len(drivers) % 4]
            drivers.append([
                max(-5, min(5, value+(rng.random()+rng.random()-1)*scale*2))
                if rng.random() < rate else value for value in parent
            ])
    trials = []
    for variant in (2001, 2002):
        for route_id, details in enumerate(ROUTES):
            trials.append({
                "route": details["name"], "route_id": route_id, "variant": variant,
                "initial": evaluate(initial["weights"], route_id, variant, traffic),
                "champion": evaluate(champion["weights"], route_id, variant, traffic),
            })
    return {"seed": seed, "population": population, "traffic": traffic, "history": history,
            "initial": initial, "champion": champion, "trials": trials}
