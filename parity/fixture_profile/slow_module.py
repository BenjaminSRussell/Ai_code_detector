def slow_function():
    total = 0
    for i in range(300):
        for j in range(300):
            total += i * j
    return total


def untouched(items):
    out = 0
    for a in items:
        for b in items:
            out += a * b
    return out
