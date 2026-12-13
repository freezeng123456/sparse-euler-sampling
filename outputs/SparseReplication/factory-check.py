"""Run with Python 3.9+ without -O. No third-party dependencies."""

from math import sqrt
from random import Random

from doubling import _draw, _threshold, _walk, double_coin


def check_prefixes():
    # Every unresolved prefix accounts for exactly one residual interval.
    for a, b in [(0, 1), (1, 1), (2, 3), (3, 4), (6, 7), (7, 9),
                 (1, 2**1074), (2**1075 - 2, 2**1075 - 1)]:
        threshold = _threshold(a, b)
        yes = pending = 0
        for j in range(65536):
            try:
                yes += _draw(iter(j.to_bytes(2, 'big')), threshold)
            except StopIteration:
                pending += 1
        count, remainder = divmod(65536 * a, b)
        assert (yes, pending) == (count, int(bool(remainder)))

    for final in [169, 171]:
        assert _draw(iter([170] * 2048 + [final]), _threshold(2, 3)) == (final < 170)
    # The first boundary coin at the least positive binary64 margin.
    b = _threshold(2**1075 - 2, 2**1075 - 1)
    assert _draw(iter([255] * 134 + [222]), b)
    assert not _draw(iter([255] * 134 + [224]), b)


def path(eps, digits, flips, answer):
    digits = iter(digits)
    flips = iter(flips)
    assert _walk(lambda: next(flips), *eps.as_integer_ratio(), digits) is answer
    assert next(digits, None) is next(flips, None) is None


def check_paths():
    path(1 / 3, [255] * 19, [], False)  # exact ceil(6/eps)=19
    path(0.5, [255] * 11 + [0] * 11 + [255], [], False)
    stage1 = [255] * 11 + [0] * 12
    # Exact base-256 tie at q_1=3/4 is a rejection, then a hold and 13 downs.
    path(0.5, stage1 + [192] + [191] * 14, [False] + [True] * 13, True)
    at24 = stage1 + [192] * 12
    path(0.5, at24 + [219, 110], [], False)
    path(0.5, at24 + [219, 108] * 24 + [199, 0] * 24, [True] * 24, True)

    class Zeros:
        def bytes(self, n):
            return bytes(n)

    assert double_coin(lambda: True, 2.0**-1074, Zeros()) is True
    for eps in [0.0, -0.1, 0.5000000000000001, float('nan'), float('inf')]:
        try:
            double_coin(lambda: True, eps, Zeros())
        except ValueError:
            continue
        raise AssertionError(eps)


def check_probabilities():
    class Stream:
        def __init__(self):
            self.bytes = Random(4201).randbytes

    stream = Stream()
    bits = Random(3122).getrandbits
    n = 20000
    for m, eps in [(0, .5), (4, .5), (16, .5), (28, .125), (31, .03125)]:
        def flip():
            return bits(6) < m
        y = sum(double_coin(flip, eps, stream) for _ in range(n))
        q = 2 * m / 64
        deviation = y - n * q
        sd = sqrt(n * q * (1 - q))
        assert abs(deviation) <= 6 * sd
        print(f'p={m}/64 eps={eps} true={y}/{n} expected={n*q:g} z={deviation/sd if sd else 0:.3f}')


if __name__ == '__main__':
    check_prefixes()
    check_paths()
    check_probabilities()
    print('OK')
