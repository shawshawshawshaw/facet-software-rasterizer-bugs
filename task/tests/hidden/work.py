"""The work of a call and its limit (contract, 7.3), written from the contract alone."""

import gc
import sys
import tracemalloc

import model
import numpy as np


def work(call):
    """The function of the contract."""
    monitoring, events = sys.monitoring, sys.monitoring.events
    count = total = before = 0

    def step(code, offset):
        nonlocal count, total, before
        count += 1
        peak = tracemalloc.get_traced_memory()[1]
        if peak - before >= 512:  # allocated by the previous instruction, at most at the same time
            total += peak - before
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]

    monitoring.use_tool_id(4, "work")
    monitoring.register_callback(4, events.INSTRUCTION, step)
    gc.collect()
    gc.disable()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    monitoring.set_events(4, events.INSTRUCTION)
    try:
        call()
    finally:
        monitoring.set_events(4, 0)
        step(None, 0)
        tracemalloc.stop()
        gc.enable()
        monitoring.register_callback(4, events.INSTRUCTION, None)
        monitoring.free_tool_id(4)
    return count + total // 32


def _meets(box, rect):
    return (
        box[0] <= 256 * rect[2]
        and box[2] >= 256 * rect[0]
        and box[1] <= 256 * rect[3]
        and box[3] >= 256 * rect[1]
    )


def _around(points):
    return tuple(pick(p[k] for p in points) for pick in (min, max) for k in (0, 1))


class Sizes:
    """What the visible objects of a scene look like now: for each its rectangle and its triangles."""

    def __init__(self, scene, camera, width, height, tile):
        self.size = (width, height)
        self.rects = [
            (x, y, min(x + tile, width), min(y + tile, height))
            for y in range(0, height, tile)
            for x in range(0, width, tile)
        ]
        self.objects = {}
        for item in scene.objects:
            if item.visible:
                triangles = model._geometry(item, camera, width, height)[1]
                snapped = [t.snapped for t in triangles if t.snapped]
                if snapped:
                    around = _around([p for points in snapped for p in points])
                    self.objects[item.id] = (around, snapped, len(triangles))

    def touched(self, number):
        if number not in self.objects:
            return set()
        return {k for k, rect in enumerate(self.rects) if _meets(self.objects[number][0], rect)}

    def tile(self, k):
        """The last item of the sum for one tile."""
        x0, y0, x1, y1 = rect = self.rects[k]
        total = 15_000 + 400 * (x1 - x0) * (y1 - y0)
        columns, rows = 256 * np.arange(x0, x1) + 128, 256 * np.arange(y0, y1) + 128
        for around, snapped, count in self.objects.values():
            if not _meets(around, rect):
                continue
            total += 100 + 4 * count
            for points in snapped:
                box = _around(points)
                if not _meets(box, rect):
                    continue
                across = ((columns >= box[0]) & (columns <= box[2])).sum()
                down = ((rows >= box[1]) & (rows <= box[3])).sum()
                total += 2_000 + 4 * int(across * down)
                if across and down:
                    moved = [(p[0] - 256 * x0, p[1] - 256 * y0) for p in points]
                    mask = model._cover(*moved[:3], x1 - x0, y1 - y0)
                    if len(moved) == 4:
                        mask |= model._cover(moved[0], moved[2], moved[3], x1 - x0, y1 - y0)
                    total += 400 * int(mask.sum())
        return total


def limit(before, now, changed, values):
    """``changed`` maps the ids of the changed objects to their numbers of triangles; ``values``: 7.5."""
    affected = set()
    for number in changed:
        affected |= before.touched(number) | now.touched(number)
    total = 40_000 + 4 * now.size[0] * now.size[1] + 40 * values
    total += sum(5_000 + 5_000 * count for count in changed.values())
    return total + sum(now.tile(k) for k in affected)
