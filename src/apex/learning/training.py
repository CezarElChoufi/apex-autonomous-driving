"""Trains the network: show it pictures, compare its answers with the truth, adjust it a little."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from apex.learning.network import CarNetwork
from apex.learning.pictures import change, load, open_up, wanted_answer

AT_ONCE = 16  # pictures per adjustment
FASTEST = 3e-3  # largest learning rate


def mistakes(answer: torch.Tensor, wanted: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    """One number for how wrong the answers are; training makes it smaller."""
    is_car = wanted[:, 7]
    count = is_car.sum().clamp(min=1)

    # Car or not? Almost every patch is "not", so easy patches count very little. This is
    # known as focal loss.
    p, goal = answer[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4), wanted[:, 0]
    found = -torch.where(goal >= 0.999, (1 - p) ** 2 * p.log(),
                         (1 - goal) ** 4 * p**2 * (1 - p).log()).sum() / count

    def average(error: torch.Tensor) -> torch.Tensor:
        return (is_car * error).sum() / count  # only where there is a car

    place = average((answer[:, 1:3] - wanted[:, 1:3]).abs().clamp(max=4.0).sum(dim=1))
    # Distance: the network also says how wrong it expects to be. Claiming too much certainty
    # is punished, and so is claiming none.
    doubt = answer[:, 4].clamp(-6, 2)
    distance = average((answer[:, 3] - wanted[:, 3]).abs() * torch.exp(-doubt) + doubt)
    heading = average((answer[:, 5:7] - wanted[:, 5:7]).abs().sum(dim=1))
    parts = [found, place, distance, heading]
    return sum(parts), [part.item() for part in parts]


def train(folder: Path, model: Path, rounds: int, minutes: float, seed: int = 0) -> None:
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    pictures, cars = load(folder)
    network = CarNetwork()
    size = sum(parameter.numel() for parameter in network.parameters())
    print(f"{len(pictures)} pictures with {sum(map(len, cars))} cars, "
          f"a network with {size:,} numbers", flush=True)
    optimizer = torch.optim.AdamW(network.parameters(), weight_decay=1e-3)
    per_round = max(1, len(pictures) // AT_ONCE)
    started, step, total = time.perf_counter(), 0, rounds * per_round
    network.train()
    for number in range(1, rounds + 1):
        errors = []
        order = random.permutation(len(pictures))
        for batch in order[:per_round * AT_ONCE].reshape(per_round, -1):
            spent = (time.perf_counter() - started) / 60
            # Learn carefully at first, then fast, then ever more finely until the end. If
            # time is short, the plan is squeezed so that it still ends finely.
            progress = max(step / total, spent / minutes)
            for group in optimizer.param_groups:
                group["lr"] = _learning_rate(min(progress, 1.0))
            mirrored = random.random(len(batch)) < 0.5
            shown = np.stack([change(open_up(pictures[i]), m, random)
                              for i, m in zip(batch, mirrored)])
            wanted = np.stack([wanted_answer(cars[i], m) for i, m in zip(batch, mirrored)])
            loss, parts = mistakes(network(_as_input(shown)), torch.from_numpy(wanted))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
            errors.append(parts)
            step += 1
        found, place, distance, heading = np.mean(errors, axis=0)
        spent = (time.perf_counter() - started) / 60
        print(f"round {number}/{rounds} after {spent:.0f} min: mistakes in finding {found:.2f}, "
              f"place {place:.2f}, distance {distance:.2f}, heading {heading:.2f}", flush=True)
        save(network, model)
        if spent >= minutes:
            print("The planned time is over.")
            break


def _learning_rate(progress: float) -> float:
    if progress < 0.15:
        return FASTEST * (0.05 + 0.95 * progress / 0.15)
    return FASTEST * max(0.002, 0.5 * (1 + math.cos(math.pi * (progress - 0.15) / 0.85)))


def _as_input(pictures: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(pictures.astype(np.float32).transpose(0, 3, 1, 2) / 255 - 0.5)


def save(network: CarNetwork, model: Path) -> None:
    """Write the network in a format that OpenCV can run without PyTorch."""
    from apex.carfinder import HEIGHT, WIDTH
    model.parent.mkdir(parents=True, exist_ok=True)
    network.eval()
    torch.onnx.export(network, torch.zeros(1, 3, HEIGHT, WIDTH), str(model), opset_version=17,
                      input_names=["picture"], output_names=["cars"], dynamo=False)
    network.train()
