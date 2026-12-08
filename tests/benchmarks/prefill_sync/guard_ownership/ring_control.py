# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Compare task prerequisites for one private table and hypothetical bounded rings."""

import json
from itertools import product


def dependencies(active, slots, *, publish=True, wait_before_wrap=True):
    """Return ancestor sets over publish, reader pickup and reader completion."""
    ancestors = {}
    previous = {}
    for generation, reads in enumerate(active):
        slot = generation % slots
        old_publish, old_read = previous.get(slot, (None, None))
        prereqs = {old_publish}
        if wait_before_wrap:
            prereqs.add(old_read)
        writer = ("publish", generation)
        ancestors[writer] = set()
        for task in prereqs - {None}:
            ancestors[writer].update(ancestors[task] | {task})
        if reads:
            pickup, finish = ("pickup", generation), ("finish", generation)
            ancestors[pickup] = ancestors[writer] | {writer} if publish else set()
            ancestors[finish] = ancestors[pickup] | {pickup}
            old_read = finish
        previous[slot] = writer, old_read
    return ancestors


def missing_edges(active, slots, order):
    missing = []
    for i, reads in enumerate(active):
        if not reads:
            continue
        if ("publish", i) not in order["pickup", i]:
            missing.append("publication")
        if i + slots < len(active) and ("finish", i) not in order["publish", i + slots]:
            missing.append("reuse")
    return set(missing)


def main():
    rows = []
    for slots in (1, 2, 4):
        paths = 0
        for visits in range(7):
            for active in product((False, True), repeat=visits):
                assert not missing_edges(active, slots, dependencies(active, slots))
                paths += 1
        active = [True] * 6
        graph = dependencies(active, slots)
        assert missing_edges(active, slots, dependencies(active, slots, publish=False)) == {"publication"}
        assert missing_edges(active, slots, dependencies(active, slots, wait_before_wrap=False)) == {"reuse"}
        rows.append(
            {
                "slots": slots,
                "table_bytes": slots * 512,
                "checked_reader_presence_paths": paths,
                "consecutive_writers_before_first_blocked_reuse": next(
                    i for i in range(len(active)) if ("finish", 0) in graph["publish", i]
                ),
                "first_writer_requiring_reader_zero_completion": slots,
                "adjacent_reader_to_next_writer_edges_in_six_active_visits": sum(
                    ("finish", i) in graph["publish", i + 1] for i in range(len(active) - 1)
                ),
            }
        )
    print(
        json.dumps(
            {"scope": "task DAG only, six active visits for overlap counts", "variants": rows}, indent=2
        )
    )


if __name__ == "__main__":
    main()
