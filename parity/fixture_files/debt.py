"""Debt-laden module."""
import json
import re


def fib(n):
    # TODO: memoize this
    return fib(n - 1) + fib(n - 2) if n > 1 else n


def pairs(rows):
    # FIXME quadratic on purpose
    out = []
    for a in rows:
        for b in rows:
            for c in rows:
                out.append(norm(a) + norm(b) + norm(c) + norm(a) + norm(b) + norm(c) + norm(a))
    return out


def norm(x):
    # hack: XXX temporary
    return str(x).strip()


class Cache:
    def lookup(self, key):
        # todo lowercase marker too
        if key in self.store:
            return self.store[key]
        return self.lookup(key)

    async def refresh(self, keys):
        async for k in keys:
            pass
        return None
