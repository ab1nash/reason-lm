"""Per-kernel GPU time inside each captured graph of a gpu_bench nsys profile (one row per graph and kernel)."""
import sqlite3
import sys

database = sqlite3.connect(sys.argv[1] if len(sys.argv) > 1 else "profiles/bench.sqlite")
graph_rows = database.execute(
    "SELECT graphId, COUNT(*), SUM(end - start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId IS NOT NULL AND graphId != 0 GROUP BY graphId"
).fetchall()
for graph_id, kernel_count, total_nanoseconds in graph_rows:
    launch_count = database.execute(
        "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
        "WHERE s.value LIKE 'cuGraphLaunch%' AND r.correlationId IN "
        "(SELECT correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId = ?)", (graph_id,)
    ).fetchone()[0]
    replays = max(launch_count, 1)
    print(f"\ngraph {graph_id}: {replays} replays, {kernel_count // replays} kernels per replay, "
          f"{total_nanoseconds / replays / 1e3:.1f} µs GPU time per replay")
    kernel_rows = database.execute(
        "SELECT s.value, COUNT(*), SUM(k.end - k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id "
        "WHERE k.graphId = ? GROUP BY s.value ORDER BY SUM(k.end - k.start) DESC", (graph_id,)
    ).fetchall()
    print(f"  {'kernel':<60} {'calls/replay':>12} {'µs/replay':>10} {'share':>6}")
    for kernel_name, call_count, kernel_nanoseconds in kernel_rows:
        print(f"  {kernel_name[:60]:<60} {call_count / replays:>12.0f} {kernel_nanoseconds / replays / 1e3:>10.1f} "
              f"{100 * kernel_nanoseconds / total_nanoseconds:>5.1f}%")
