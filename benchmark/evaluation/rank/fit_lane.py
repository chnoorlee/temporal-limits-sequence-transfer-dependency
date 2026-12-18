"""Schedule disjoint fit jobs on one accelerator without changing the archived fit function."""
import itertools
import os
import inner_fit

lane = int(os.environ["LANE"])
lanes = int(os.environ["LANES"])
sequence = itertools.count()


def assigned(items, size):
    for pair in itertools.combinations(items, size):
        if next(sequence) % lanes == lane:
            yield pair


if __name__ == "__main__":
    inner_fit.combinations = assigned
    inner_fit.main()

