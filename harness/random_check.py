"""Compare a facet with the independent model on many random scenes (same checks as hidden test 15).

usage: PYTHONPATH=<project with facet/>:task/tests/hidden python harness/random_check.py FIRST_SEED COUNT [PROCESSES]

Every seed is one random scene and eight random edits, nine frames. Checked in each frame: the picture
(contract 1.5, 1.6, 6.1), the lookups (7.5, 7.6) and the listed tiles (7.2). The seeds are not those of the test.
"""

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scenes import random_scene
from test_hidden import Watch, model


def one(seed):
    rng, total, problems = np.random.default_rng([2736, seed]), Counter(), []
    world = random_scene(rng)
    watch = Watch(world.scene, world.camera, world.width, world.height, world.tile, world.textures)
    note = "first frame"
    for step in range(9):
        if step:
            note = world.edit(rng)
            watch.renderer.camera = world.camera
        before = watch.last
        try:
            frame = watch.step(note)
        except Exception as error:  # the later frames would only repeat it
            kind = "unsuitable" if "unsuitable" in str(error) else "problem"
            total[kind] += 1
            problems.append(f"{kind}: seed {seed} step {step} ({note}): {type(error).__name__}: {error}")
            break
        shown = watch.shown or model.render(world.scene, world.camera, world.width, world.height)
        total["frames"] += 1
        total["samples"] += frame.owner.size
        total["undecided samples"] += int((~shown.certain).sum())
        total["lookups"] += sum(t.count for t in world.textures)
        total["lookups allowed"] += sum(watch.allowed.values()) if world.textures else 0
        total["edit " + note.split()[0].rstrip(":")] += 1
        if before is not None:
            tiles = len(model.tiles_allowed(before, watch.last, world.width, world.height, world.tile))
            total["tiles listed"] += len(frame.tiles)
            total["tiles allowed"] += tiles
        for name, count in {**shown.info, **shown.kept}.items():  # the model leaves its counts in ``kept``
            if isinstance(name, str):
                total["frames with " + name] += bool(count)
    return total, problems


def main():
    first, count = int(sys.argv[1]), int(sys.argv[2])
    total = Counter()
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else None) as pool:
        for part, problems in pool.map(one, range(first, first + count)):
            total.update(part)
            print(*problems, sep="\n", end="\n" if problems else "")
    print(f"scenes {count}, problems {total.pop('problem', 0)}, scenes cut short as unsuitable {total.pop('unsuitable', 0)}")
    for name in sorted(total):
        print(f"  {name}: {total[name]}")


if __name__ == "__main__":
    main()
