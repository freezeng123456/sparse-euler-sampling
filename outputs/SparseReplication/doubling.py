"""Bernoulli doubling via a staged random walk with exact rational choices."""


def _octets(rng):
    while True:
        yield from rng.bytes(32)


def _threshold(n, d):
    # Reusable first base-256 digit of n/d and the remaining fraction.
    digit, rest = divmod(n << 8, d)
    return digit, rest, d


def _draw(octets, threshold):
    digit, rest, d = threshold
    while True:
        x = next(octets)
        if x != digit:
            return x < digit
        if not rest:
            return False
        digit, rest = divmod(rest << 8, d)


def _walk(flip, a, d, octets):
    # eps = a/d exactly. At stage j, D = 2**j * d and h = 2**j * (d-a).
    D, h = d, d - a
    k = (6 * d + a - 1) // a
    i = 1
    while True:
        num = 2 * (D - a)
        choose = _threshold(num, num + h)
        while i < k:
            if not _draw(octets, choose):
                i += 1
            elif flip():
                i -= 1
                if i == 0:
                    return True

        keep = _threshold(num, num + a)
        for _ in range(k):
            if not _draw(octets, keep):
                return False
        D *= 2
        h *= 2
        k *= 2


def double_coin(flip, eps, rng):
    """Return a bool of probability 2p for independent p-coin calls to flip().

    Requires 2p <= 1 - eps for the actual binary value of eps, and independent
    uniform bytes from rng.bytes(n). The caller is responsible for the bound.
    """
    if not 0 < eps <= 0.5:
        raise ValueError("eps must be in (0, 1/2]")
    a, d = eps.as_integer_ratio()
    return _walk(flip, a, d, _octets(rng))
