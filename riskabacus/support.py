"""Report the smallest and largest count with positive probability."""


def endpoints(snapshot):
    minimum = sum(e.probability == 1 for e in snapshot.events)
    maximum = sum(e.probability > 0 for e in snapshot.events)
    return minimum, maximum
