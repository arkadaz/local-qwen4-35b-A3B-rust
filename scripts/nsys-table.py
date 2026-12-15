import sqlite3
import sys
from collections import defaultdict

FIRST_KERNEL = "delta_net_step"
LAST_KERNEL = "attend"
GAP_NS = 1_000_000
TOP_API = 8
KERNEL_SQL = (
    "select shortName, gridX, blockX, start, end from CUPTI_ACTIVITY_KIND_KERNEL"
)
BUSY_SQL = (
    "select start, end from CUPTI_ACTIVITY_KIND_KERNEL "
    "union all select start, end from CUPTI_ACTIVITY_KIND_MEMCPY "
    "union all select start, end from CUPTI_ACTIVITY_KIND_MEMSET"
)


def kernel_table(con, names, tokens):
    totals = defaultdict(lambda: [0, 0])
    for short, grid, block, start, end in con.execute(KERNEL_SQL):
        total = totals[(names[short], grid, block)]
        total[0] += 1
        total[1] += end - start
    ranked = sorted(totals.items(), key=lambda item: -item[1][1])
    for (name, grid, block), (calls, ns) in ranked:
        print(f"{name:<26} {grid:>6}x{block:<5} {calls / tokens:8.1f} calls {ns / 1e6 / tokens:8.3f} ms {ns / 1e3 / calls:9.1f} us a call")


def api_table(con, names, tokens, first, last):
    totals = defaultdict(lambda: [0, 0])
    for name_id, start, end in con.execute(
        "select nameId, start, end from CUPTI_ACTIVITY_KIND_RUNTIME where start >= ? and start <= ?",
        (first, last),
    ):
        total = totals[names[name_id]]
        total[0] += 1
        total[1] += end - start
    ranked = sorted(totals.items(), key=lambda item: -item[1][1])
    for name, (calls, ns) in ranked[:TOP_API]:
        print(f"{name:<26} {calls / tokens:8.1f} calls {ns / 1e6 / tokens:8.3f} ms")


def window(con):
    first = con.execute(
        "select min(k.start) from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id = k.shortName where s.value = ?",
        (FIRST_KERNEL,),
    ).fetchone()[0]
    last = con.execute(
        "select max(k.end) from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id = k.shortName where s.value = ?",
        (LAST_KERNEL,),
    ).fetchone()[0]
    return first, last


def merged(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def clipped(intervals, first, last):
    out = []
    for start, end in intervals:
        start, end = max(start, first), min(end, last)
        if start < end:
            out.append((start, end))
    return out


def gpu_time(con, tokens, first, last):
    parts = clipped(merged(con.execute(BUSY_SQL)), first, last)
    busy = sum(end - start for start, end in parts)
    gaps = [b[0] - a[1] for a, b in zip(parts, parts[1:]) if b[0] - a[1] > GAP_NS]
    print(f"GPU busy {busy / 1e6 / tokens:.3f} ms a token")
    print(f"GPU idle {(last - first - busy) / 1e6 / tokens:.3f} ms a token, from the first {FIRST_KERNEL} to the last {LAST_KERNEL}")
    print(f"gaps over 1 ms: {len(gaps) / tokens:.2f} a token, {sum(gaps) / 1e6 / tokens:.3f} ms a token")


def main():
    path, tokens = sys.argv[1], int(sys.argv[2])
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(con.execute("select id, value from StringIds"))
    first, last = window(con)
    kernel_table(con, names, tokens)
    api_table(con, names, tokens, first, last)
    gpu_time(con, tokens, first, last)


if __name__ == "__main__":
    main()
