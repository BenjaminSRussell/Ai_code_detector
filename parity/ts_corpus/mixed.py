import os, sys as system
from collections import OrderedDict as OD, defaultdict
from . import sibling
from .pkg import thing
import a.b.c


# comment above helper
def helper(x, y=2, *args, **kw):
    """Help.

    More text here.
    """
    if x and y or kw:
        return 1
    try:
        pass
    except (ValueError, TypeError):
        return 2
    return 3
    print("dead")


@decorator
async def fetch(url: str) -> bytes:
    'single quoted doc'
    async for chunk in stream(url):
        yield chunk
    with open(url) as f:
        data = f.read()
    return data


class Thing(Base):
    """Class doc."""

    def method(self, a, b):
        def inner():
            return 1
        return [i for i in range(a) if i > b]

    @staticmethod
    def static():
        x = 1
        while x < 10:
            x += 1
            continue
            x -= 1
        return x

    class Nested:
        def deep(self):
            raise ValueError("x")
            return 0


lam = lambda q: q if q else None
