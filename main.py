"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles (Latin square plus inequality clues)
and writes the unique solved grid of each puzzle.

Method: every cell keeps a bitmask of its still-possible values.
A work queue propagates each shrink immediately:
  * a cell reduced to one value removes that value from its row/column;
  * for a clue a < b, b keeps only values above a's smallest possible
    value and a keeps only values below b's largest possible value,
    so bounds travel through chains of empty cells.
Search then branches on the open cell with the fewest candidates (MRV),
breaking ties towards the cell touched by the most inequality clues.
Before branching, a bit-parallel sweep of every row and column also
settles hidden singles: a value that fits in only one cell of a unit
must go there, which prunes most of the search tree.
"""

import os
import sys

sys.setrecursionlimit(10000)

# LOW[t]: bits of values strictly below t.  HIGH[t]: bits of values
# strictly above t (within the 8 value bits; masks never hold others).
LOW = [0, 0, 1, 3, 7, 15, 31, 63, 127, 255]
HIGH = [255, 254, 252, 248, 240, 224, 192, 128, 0, 0]

# Per-mask tables over all 256 candidate masks (values 1..8), so the
# hot loops use list lookups instead of bit_length()/bit_count() calls:
# ABOVE[m] keeps values above m's smallest, BELOW[m] values below m's
# largest, POPCOUNT[m] is the candidate count, VALUE_TEXT[m] the digit
# of a settled mask.
ABOVE = [HIGH[(m & -m).bit_length()] if m else 255 for m in range(256)]
BELOW = [LOW[m.bit_length()] for m in range(256)]
POPCOUNT = [m.bit_count() for m in range(256)]
VALUE_TEXT = [str(m.bit_length()) for m in range(256)]

# Per-size peer/unit tables, built once and reused across the batch.
_PEERS = {}
_UNITS = {}


def peers_for(n):
    """Row/column peer cell indices for every cell of an n x n grid."""
    peers = _PEERS.get(n)
    if peers is None:
        peers = []
        for r in range(n):
            base = r * n
            for c in range(n):
                cell_peers = [base + j for j in range(n) if j != c]
                cell_peers += [i * n + c for i in range(n) if i != r]
                peers.append(tuple(cell_peers))
        _PEERS[n] = peers
    return peers


def units_for(n):
    """All rows then all columns of an n x n grid, as index tuples."""
    units = _UNITS.get(n)
    if units is None:
        units = [tuple(r * n + c for c in range(n)) for r in range(n)]
        units += [tuple(r * n + c for r in range(n)) for c in range(n)]
        _UNITS[n] = units
    return units


def propagate(masks, stack, peers, greater, smaller):
    """Propagate all queued cell shrinks to a fixed point.

    masks[i] is the candidate bitmask of cell i.  greater[i] holds the
    cells that must exceed i, smaller[i] the cells i must exceed.
    Returns False as soon as some cell runs out of candidates.
    """
    queued = bytearray(len(masks))
    for i in stack:
        queued[i] = 1
    push = stack.append
    pop = stack.pop
    above = ABOVE
    below = BELOW
    while stack:
        i = pop()
        queued[i] = 0
        mi = masks[i]
        if mi == 0:
            return False
        if mi & (mi - 1) == 0:
            # Settled cell: its value leaves the whole row and column.
            for p in peers[i]:
                mp = masks[p]
                if mp & mi:
                    mp ^= mi
                    if mp == 0:
                        return False
                    masks[p] = mp
                    if not queued[p]:
                        queued[p] = 1
                        push(p)
        # Inequality bounds: neighbours above i must beat i's smallest
        # possible value, neighbours below i must stay under i's
        # largest possible value.
        keep_above = above[mi]
        for j in greater[i]:
            mj = masks[j]
            narrowed = mj & keep_above
            if narrowed != mj:
                if narrowed == 0:
                    return False
                masks[j] = narrowed
                if not queued[j]:
                    queued[j] = 1
                    push(j)
        keep_below = below[mi]
        for j in smaller[i]:
            mj = masks[j]
            narrowed = mj & keep_below
            if narrowed != mj:
                if narrowed == 0:
                    return False
                masks[j] = narrowed
                if not queued[j]:
                    queued[j] = 1
                    push(j)
    return True


def hidden_singles(masks, units, full, peers, greater, smaller):
    """Settle values that fit in only one cell of some row or column.

    For each unit, two bit-parallel counters find the values occurring
    in exactly one cell: ones holds values seen an odd number of times,
    twos values seen at least twice, so ones & ~twos is exactly-once.
    Assigning those cells is propagated, then the sweep repeats until
    no unit yields a new single.  Returns False on a contradiction
    (a value with no cell left in some unit).
    """
    while True:
        stack = []
        for unit in units:
            ones = 0
            twos = 0
            union = 0
            for i in unit:
                m = masks[i]
                union |= m
                twos |= ones & m
                ones ^= m
            if union != full:
                return False
            once = ones & ~twos
            while once:
                bit = once & -once
                once ^= bit
                for i in unit:
                    if masks[i] & bit:
                        if masks[i] != bit:
                            masks[i] = bit
                            stack.append(i)
                        break
                else:
                    # The only cell that held this value was just
                    # settled on another one: no solution down here.
                    return False
        if not stack:
            return True
        if not propagate(masks, stack, peers, greater, smaller):
            return False


def search(masks, peers, greater, smaller, degree, units, full):
    """Depth-first search over propagated masks; returns solved masks."""
    if not hidden_singles(masks, units, full, peers, greater, smaller):
        return None
    best = -1
    best_count = 99
    best_degree = -1
    best_mask = 0
    for i, m in enumerate(masks):
        count = POPCOUNT[m]
        if 1 < count < best_count or (
            count == best_count and degree[i] > best_degree
        ):
            best = i
            best_count = count
            best_degree = degree[i]
            best_mask = m
            if count == 2 and degree[i] >= 4:
                # A binary cell with several clues is hard to beat;
                # stop scanning and branch on it.
                break
    if best < 0:
        return masks
    # Least-constraining value first: prefer the value fewest peers
    # still allow (inequality neighbours count double, as a wrong
    # bound there cascades).  This cuts the hard puzzles' trees.
    scored = []
    remaining = best_mask
    while remaining:
        bit = remaining & -remaining
        remaining ^= bit
        cost = 0
        for p in peers[best]:
            if masks[p] & bit:
                cost += 1
        for j in greater[best]:
            if masks[j] & bit:
                cost += 2
        for j in smaller[best]:
            if masks[j] & bit:
                cost += 2
        scored.append((cost, bit))
    scored.sort()
    for _, bit in scored:
        child = masks[:]
        child[best] = bit
        if propagate(child, [best], peers, greater, smaller):
            solved = search(child, peers, greater, smaller, degree,
                            units, full)
            if solved is not None:
                return solved
    return None


def solve_puzzle(n, givens, clues):
    """Solve one puzzle; givens is a flat list, clues index pairs a < b."""
    full = (1 << n) - 1
    masks = [full] * (n * n)
    for i, value in enumerate(givens):
        if value:
            masks[i] = 1 << (value - 1)
    greater = [[] for _ in range(n * n)]
    smaller = [[] for _ in range(n * n)]
    for a, b in clues:
        greater[a].append(b)
        smaller[b].append(a)
    greater = [tuple(g) for g in greater]
    smaller = [tuple(s) for s in smaller]
    degree = [len(greater[i]) + len(smaller[i]) for i in range(n * n)]
    peers = peers_for(n)
    if not propagate(masks, list(range(n * n)), peers, greater, smaller):
        return masks
    solved = search(masks, peers, greater, smaller, degree,
                    units_for(n), full)
    return solved if solved is not None else masks


def solve_batch(data):
    """Solve every puzzle in the input bytes; return output text."""
    numbers = list(map(int, data.split()))
    if not numbers:
        return ""
    pos = 0
    total = numbers[pos]
    pos += 1
    lines = []
    append = lines.append
    for _ in range(total):
        n = numbers[pos]
        k = numbers[pos + 1]
        pos += 2
        cells = n * n
        givens = numbers[pos:pos + cells]
        pos += cells
        clues = []
        for _ in range(k):
            r1 = numbers[pos]
            c1 = numbers[pos + 1]
            r2 = numbers[pos + 2]
            c2 = numbers[pos + 3]
            pos += 4
            clues.append((r1 * n + c1, r2 * n + c2))
        masks = solve_puzzle(n, givens, clues)
        for r in range(n):
            base = r * n
            row = masks[base:base + n]
            append(" ".join(map(VALUE_TEXT.__getitem__, row)))
    return "\n".join(lines) + "\n"


def main():
    # Grading runs read the single file in /input and write the matching
    # file in /output; stdin is closed there and stdout is not read.
    # When run by hand without /input, fall back to stdin -> stdout so
    # the brief's sample command works locally.
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    names = [name for name in names if name.endswith(".in")]
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
        result = solve_batch(data)
        out_name = name[:-3] + ".out"
        with open("/output/" + out_name, "w") as handle:
            handle.write(result)
    else:
        data = sys.stdin.buffer.read()
        sys.stdout.write(solve_batch(data))


if __name__ == "__main__":
    main()
