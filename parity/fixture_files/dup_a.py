import os


def load_settings(path):
    settings = {}
    with open(path) as handle:
        for raw_line in handle:
            stripped_line = raw_line.strip()
            if not stripped_line or stripped_line.startswith("#"):
                continue
            key, _, value = stripped_line.partition("=")
            settings[key.strip()] = value.strip()
    return settings


def only_in_a(items):
    total_cost = sum(item.price for item in items)
    return total_cost
