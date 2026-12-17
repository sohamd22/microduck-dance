"""Count how often he falls."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

from duck_dance.paths import load_dance
from duck_dance.performers import perform

TRIES = 24


def falls(name, seed):
    """Whether he falls. Every seed gives the servos other delays."""
    return any(dancer.duck.fallen for dancer in perform(load_dance(name), seed))


def check(names):
    """Do every dance many times. Returns whether he never fell."""
    steady = True
    with ProcessPoolExecutor() as pool:
        for name in names:
            fell = sum(pool.map(partial(falls, name), range(TRIES)))
            steady &= not fell
            print(f"{name}: fell in {fell} of {TRIES} tries", flush=True)
    return steady
