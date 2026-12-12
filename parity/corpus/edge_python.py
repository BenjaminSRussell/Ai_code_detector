"""Edge-case module: exercises the AST-derived metrics."""
import os
import sys as system
from collections import OrderedDict, defaultdict
from . import sibling
from .pkg import thing as other


def plain(a, b):
    """Add numbers.

    Args:
        a: first
        b: second
    Returns:
        the sum
    """
    result = a + b
    return result


async def not_toplevel_func(x):
    for i in x:
        pass
    async for j in x:
        pass
    return x


def nested_outer(data):
    def inner(value):
        if value and data or value is None:
            return value
        return None
    try:
        return [inner(v) for v in data if v]
    except Exception as e:
        print(f"An error occurred: {e}")
    except:
        pass
    finally:
        handle = open("x")
    return data
    print("unreachable")


@staticmethod
@lru_cache(maxsize=2)
def fib(n):
    return fib(n - 1) + fib(n - 2) if n > 1 else n


class Manager(Base, metaclass=Meta):
    """Manager class.

    This class manages things.
    """

    def __init__(self):
        self.data = []

    @property
    def helper(self):
        for a in self.data:
            for b in self.data:
                while a < b:
                    helper(a)
                    helper(b)
                    helper(a)
                    self.helper(b)
                    self.helper(a)
                    self.helper(b)
        return 1

    async def process(self, item):
        if item:
            return item
        elif not item:
            return None
        else:
            return 0

    class Nested:
        def method(self):
            pass


x = 1
y, z = 2, 3
w = v = 4
tab_indented = """
	text with tab
"""
