import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle

INK = "#1f2933"
BLUE = "#2f6fdb"
GREEN = "#2e9e5b"
RED = "#d64545"
GREY = "#e4e7eb"
AMBER = "#f0a020"
PURPLE = "#7b5ea7"
MUTED = "#52606d"
TILE_COLORS = ["#cfe0fb", "#d3efdd", "#fbe3b8", "#ecd9f5", "#f9d4d4", "#d4eef2"]

page = None
figure = None


def start_page():
    global page, figure
    figure = plt.figure(figsize=(8.5, 11))
    page = figure.add_axes([0, 0, 1, 1])
    page.set_xlim(0, 100)
    page.set_ylim(0, 130)
    page.axis("off")


def page_header(title, subtitle):
    page.text(4, 126, title, fontsize=22, fontweight="bold", color=INK, va="top")
    page.text(4, 120.5, subtitle, fontsize=10.5, color=MUTED, va="top")
    page.plot([4, 96], [118, 118], color=INK, lw=1.2)


def panel_title(x, y, text):
    page.text(x, y, text, fontsize=11, fontweight="bold", color=INK, va="top")


def box(x, y, width, height, face, edge=INK, lw=1.0):
    page.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.6",
                                  facecolor=face, edgecolor=edge, linewidth=lw))


def arrow(start, end, color=INK, lw=1.3, style="->"):
    page.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle=style, color=color, lw=lw))


# ---------------------------------------------------------------- page 1: what it does
def page_what_it_does():
    start_page()
    page_header("DisjointSlice<T>", "The output type of a GPU kernel: every thread owns exactly one element.")

    panel_title(4, 116, "1. One thread, one element")
    cell_count = 8
    cell_width = 8.5
    left = 8
    threads_y = 103
    cells_y = 92
    for index in range(cell_count + 2):
        x = left + index * cell_width
        live = index < cell_count
        box(x, threads_y, cell_width - 1, 4.5, "#dbe7fb" if live else GREY, BLUE if live else "#9aa5b1")
        page.text(x + (cell_width - 1) / 2, threads_y + 2.25, f"t{index}", ha="center", va="center", fontsize=9,
                  color=INK)
        if live:
            box(x, cells_y, cell_width - 1, 4.5, "#d9f2e3", GREEN)
            page.text(x + (cell_width - 1) / 2, cells_y + 2.25, f"[{index}]", ha="center", va="center",
                      fontsize=9, color=INK)
            arrow((x + (cell_width - 1) / 2, threads_y), (x + (cell_width - 1) / 2, cells_y + 4.5), GREEN)
        else:
            page.text(x + (cell_width - 1) / 2, cells_y + 2.25, "None", ha="center", va="center", fontsize=9,
                      color=RED, fontweight="bold")
            page.annotate("", xy=(x + (cell_width - 1) / 2, cells_y + 5.2),
                          xytext=(x + (cell_width - 1) / 2, threads_y),
                          arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2, linestyle=":"))
    page.text(4, threads_y + 2.25, "threads", fontsize=8, color=MUTED, va="center", rotation=90, ha="center")
    page.text(4, cells_y + 2.25, "output", fontsize=8, color=MUTED, va="center", rotation=90, ha="center")
    page.text(50, 88.5,
              "get_mut(thread::index_1d()) -> Some(&mut element) inside the slice, None past the end (t8, t9 idle).",
              fontsize=8.5, color=INK, ha="center", va="top")

    panel_title(4, 83, "2. Why it exists: no data race")
    half_width = 43
    for x0, label, color, shared in [
        (4, "Plain &mut [T] shared by threads", RED, True),
        (53, "DisjointSlice<T>", GREEN, False),
    ]:
        box(x0, 59, half_width, 21, "white", color, 1.6)
        page.text(x0 + half_width / 2, 78.2, label, ha="center", va="top", fontsize=9.5, fontweight="bold",
                  color=color)
        for index in range(4):
            cx = x0 + 6 + index * 9.5
            box(cx, 62, 8, 4, GREY, "#9aa5b1")
            page.text(cx + 4, 64, f"[{index}]", ha="center", va="center", fontsize=8.5)
        thread_cells = [0, 1, 1, 3] if shared else [0, 1, 2, 3]
        for thread_index, cell_index in enumerate(thread_cells):
            tx = x0 + 6 + thread_index * 9.5 + 4
            page.text(tx, 72.5, f"t{thread_index}", ha="center", va="center", fontsize=8.5,
                      bbox=dict(boxstyle="round,pad=0.25", fc="#dbe7fb", ec=BLUE, lw=0.8))
            target_x = x0 + 6 + cell_index * 9.5 + 4
            arrow((tx, 70.8), (target_x, 66.2), RED if shared and cell_index == 1 else GREEN)
        verdict = ("t1 and t2 both write [1]: race, undefined result" if shared
                   else "each thread has its own cell: safe by construction")
        page.text(x0 + half_width / 2, 60, verdict, ha="center", va="bottom", fontsize=8, color=color)

    panel_title(4, 55, "3. The two ways in")
    box(4, 38, 43, 14.5, "#eef8f2", GREEN, 1.4)
    page.text(6, 51.2, "get_mut(index)", fontsize=10, fontweight="bold", color=GREEN, va="top", family="monospace")
    page.text(6, 47.2, "returns Option<&mut T>\nbounds-checked, no unsafe\nthe normal path", fontsize=8.5,
              color=INK, va="top")
    box(53, 38, 43, 14.5, "#fdf0ee", RED, 1.4)
    page.text(55, 51.2, "get_unchecked_mut(index)", fontsize=10, fontweight="bold", color=RED, va="top",
              family="monospace")
    page.text(55, 47.2, "returns &mut T\nskips the check, needs unsafe\ncomment why the index is valid",
              fontsize=8.5, color=INK, va="top")

    panel_title(4, 34, "4. Where this repo uses it")
    groups = [
        ("In-place update", AMBER, "read then write own element", "residual_add  silu_mul  rope  softmax"),
        ("Single output", GREEN, "one result buffer",
         "copy_f32  rmsnorm  linear*  embed_lookup  attention_online"),
        ("Several outputs", BLUE, "two or three DisjointSlice args",
         "kv_write (k, v)  top_k (values, ids)  attention partials (max, sum, out)"),
        ("Tiny state", PURPLE, "one element, one thread", "argmax  sample_top_p  advance_position"),
    ]
    row_y = 29
    for name, color, role, kernels in groups:
        box(4, row_y - 4.6, 20, 5, color, color)
        page.text(14, row_y - 2.1, name, color="white", fontsize=9, fontweight="bold", ha="center", va="center")
        page.text(26, row_y - 1.2, role, fontsize=8, color=MUTED, va="center", style="italic")
        page.text(26, row_y - 3.7, kernels, fontsize=8.5, color=INK, va="center", family="monospace")
        row_y -= 6.6


# ---------------------------------------------------------------- page 2: where it fits
def page_where_it_fits():
    start_page()
    page_header("Where it fits",
                "From grid, block, warp, lane down to one cell; and who writes and reads each buffer.")

    panel_title(4, 116, "1. From grid to element (residual_add: 896 elements, block 256)")
    block_colors = ["#cfe0fb", "#d3efdd", "#fbe3b8", "#ecd9f5"]
    left = 10
    slot_width = 86 / 1024  # 1024 thread slots across 86 units
    grid_y, warp_y, lane_y, buffer_y = 105, 94, 83, 70

    for index in range(4):
        x = left + index * 256 * slot_width
        box(x, grid_y, 256 * slot_width, 5.5, block_colors[index], INK, 0.8)
        page.text(x + 128 * slot_width, grid_y + 2.75, f"block {index}", ha="center", va="center", fontsize=9)
    page.text(8.5, grid_y + 2.75, "grid", fontsize=8.5, color=MUTED, ha="right", va="center")

    block_x = left + 3 * 256 * slot_width
    block_width = 256 * slot_width
    warp_width = 86 / 8
    page.plot([block_x, left], [grid_y, warp_y + 5.5], color=MUTED, lw=0.7, ls="--")
    page.plot([block_x + block_width, left + 86], [grid_y, warp_y + 5.5], color=MUTED, lw=0.7, ls="--")
    for index in range(8):
        x = left + index * warp_width
        box(x, warp_y, warp_width - 0.5, 5.5, block_colors[3] if index else "#d9c0ee", INK, 0.8)
        page.text(x + (warp_width - 0.5) / 2, warp_y + 2.75, f"warp {index}", ha="center", va="center",
                  fontsize=8.5)
    page.text(8.5, warp_y + 2.75, "block 3", fontsize=8.5, color=MUTED, ha="right", va="center")

    page.plot([left, left], [warp_y, lane_y + 5.5], color=MUTED, lw=0.7, ls="--")
    page.plot([left + warp_width - 0.5, left + 86], [warp_y, lane_y + 5.5], color=MUTED, lw=0.7, ls="--")
    lane_width = 86 / 32
    for index in range(32):
        x = left + index * lane_width
        page.add_patch(Rectangle((x, lane_y), lane_width - 0.25, 5.5, facecolor="#d9c0ee", edgecolor=INK,
                                 linewidth=0.5))
        if index % 4 == 0 or index == 31:
            page.text(x + (lane_width - 0.25) / 2, lane_y + 2.75, str(index), ha="center", va="center",
                      fontsize=6.5)
    page.text(8.5, lane_y + 2.75, "warp 0", fontsize=8.5, color=MUTED, ha="right", va="center")
    page.text(left + 86 / 2, lane_y - 1.2, "32 lanes = 32 consecutive f32 = 128 B = one coalesced load",
              fontsize=7.5, color=MUTED, ha="center", va="top")

    for index in range(4):
        x = left + index * 256 * slot_width
        width = 256 * slot_width if index < 3 else 128 * slot_width
        box(x, buffer_y, width, 5.5, "#d9f2e3", GREEN, 0.8)
        first = index * 256
        last = first + (255 if index < 3 else 127)
        page.text(x + width / 2, buffer_y + 2.75, f"[{first}..{last}]", ha="center", va="center", fontsize=8)
        page.plot([x, x], [grid_y, buffer_y + 5.5], color=MUTED, lw=0.5, ls=":")
    ghost_x = left + 896 * slot_width
    box(ghost_x, buffer_y, 128 * slot_width, 5.5, GREY, RED, 0.8)
    page.text(ghost_x + 64 * slot_width, buffer_y + 2.75, "None", ha="center", va="center", fontsize=8,
              color=RED, fontweight="bold")
    page.plot([left + 86, left + 86], [grid_y, buffer_y + 5.5], color=MUTED, lw=0.5, ls=":")
    page.text(8.5, buffer_y + 2.75, "output", fontsize=8.5, color=MUTED, ha="right", va="center")
    page.text(left + 86 / 2, buffer_y - 1.2,
              "index = blockIdx.x * blockDim.x + threadIdx.x     get_mut(index): Some(&mut cell), or None for "
              "threads 896..1023",
              fontsize=7.8, color=INK, ha="center", va="top", family="monospace")

    panel_title(4, 64, "2. Who calls it, who reads its output")
    caller_y = 49
    box(4, caller_y, 31, 12, "#eef3fd", BLUE, 1.2)
    page.text(5.5, caller_y + 11, "Caller: host, GpuModel::forward", fontsize=8, fontweight="bold", color=BLUE,
              va="top")
    page.text(5.5, caller_y + 7.8, "kernels.reduce.rmsnorm(stream,\n  launch_blocks(1, 256, 0),\n"
                                   "  &state.residual,\n  &mut state.normed)",
              fontsize=6.5, color=INK, va="top", family="monospace")
    box(38, caller_y, 26, 12, "#eef8f2", GREEN, 1.2)
    page.text(39.5, caller_y + 11, "Kernel: #[kernel]", fontsize=8, fontweight="bold", color=GREEN, va="top")
    page.text(39.5, caller_y + 7.8, "fn rmsnorm(input: &[f32],\n  mut output: DisjointSlice<f32>)\n"
                                    "each thread writes\nits own output cell",
              fontsize=6.5, color=INK, va="top", family="monospace")
    box(67, caller_y, 29, 12, "#f6effb", PURPLE, 1.2)
    page.text(68.5, caller_y + 11, "Consumers of the buffer", fontsize=8, fontweight="bold", color=PURPLE,
              va="top")
    page.text(68.5, caller_y + 7.8, "next kernel: reads it as &[f32]\nhost: to_host_vec (logits)\n"
                                    "never another writer in\nthe same launch",
              fontsize=6.5, color=INK, va="top", family="monospace")
    arrow((35.2, caller_y + 6), (37.8, caller_y + 6), INK, 1.5)
    arrow((64.2, caller_y + 6), (66.8, caller_y + 6), INK, 1.5)

    panel_title(4, 46, "3. One decode step: every buffer, its writers (DisjointSlice) and readers (&[T])")
    header_y = 38.5
    box(4, header_y, 16, 4, INK, INK)
    page.text(12, header_y + 2, "buffer", color="white", fontsize=8, fontweight="bold", ha="center", va="center")
    box(21, header_y, 38, 4, GREEN, GREEN)
    page.text(40, header_y + 2, "written through DisjointSlice", color="white", fontsize=8, fontweight="bold",
              ha="center", va="center")
    box(60, header_y, 36, 4, BLUE, BLUE)
    page.text(78, header_y + 2, "read as &[T] by", color="white", fontsize=8, fontweight="bold", ha="center",
              va="center")
    rows = [
        ("residual", "embed_lookup, residual_add (in place)", "rmsnorm, residual_add"),
        ("normed", "rmsnorm", "linear (qkv, gate_up, logits)"),
        ("qkv", "linear, rope (in place)", "kv_write, attention"),
        ("k_cache, v_cache", "kv_write", "attention"),
        ("attn", "attention", "linear (o_proj)"),
        ("block_out", "linear (o_proj, down)", "residual_add"),
        ("gate_up", "linear, silu_mul (first half)", "linear (down)"),
        ("logits", "linear (lm head)", "top_k, argmax, host to_host_vec"),
    ]
    row_height = 4.1
    for index, (buffer_name, writers, readers) in enumerate(rows):
        y = header_y - (index + 1) * row_height
        face = "#f5f7fa" if index % 2 == 0 else "white"
        page.add_patch(Rectangle((4, y), 92, row_height, facecolor=face, edgecolor="none"))
        page.text(5, y + row_height / 2, buffer_name, fontsize=7.8, family="monospace", va="center", color=INK)
        page.text(22, y + row_height / 2, writers, fontsize=7.8, va="center", color=GREEN)
        page.text(61, y + row_height / 2, readers, fontsize=7.8, va="center", color=BLUE)
    bottom = header_y - len(rows) * row_height
    page.plot([4, 96], [bottom, bottom], color=INK, lw=0.8)
    page.text(4, bottom - 1.5,
              "Buffers live in GpuState as DeviceBuffer. A launch takes the output as &mut and inputs as &, so one "
              "buffer is never input and\noutput of the same launch. In-place kernels (rope, silu_mul, "
              "residual_add) take their target as DisjointSlice and read then write\nthe same own cell. The stream "
              "orders launches, so a reader never starts before its writer is done.",
              fontsize=7.2, color=MUTED, va="top")


# ---------------------------------------------------------------- page 3: the family
def grid_cells(x, y, rows, cols, size, colors=None, edge="#7b8794"):
    for row in range(rows):
        for col in range(cols):
            color = "white" if colors is None else colors(row, col)
            page.add_patch(Rectangle((x + col * size, y + (rows - 1 - row) * size), size, size, facecolor=color,
                                     edgecolor=edge, linewidth=0.5))


def thread_dot(x, y, label=None, color=BLUE):
    page.plot([x], [y], marker="o", markersize=3.2, color=color)
    if label:
        page.text(x, y + 0.9, label, fontsize=5.5, ha="center", va="bottom", color=color)


def diagram_index_1d(x, y):
    grid_cells(x, y, 1, 8, 2.1, lambda row, col: "#d9f2e3")
    for col in range(8):
        cx = x + col * 2.1 + 1.05
        thread_dot(cx, y + 5.2, f"t{col}" if col in (0, 7) else None)
        arrow((cx, y + 4.8), (cx, y + 2.3), GREEN, 0.8)


def diagram_index_2d(x, y, runtime=False):
    grid_cells(x, y, 3, 6, 2.4, lambda row, col: TILE_COLORS[(row * 6 + col) % 6])
    for col in range(6):
        page.text(x + col * 2.4 + 1.2, y + 7.4, str(col), fontsize=5.5, ha="center", color=MUTED)
    for row in range(3):
        page.text(x - 0.5, y + (2 - row) * 2.4 + 1.2, str(row), fontsize=5.5, ha="right", va="center", color=MUTED)
    page.text(x + 7.2, y + 9.4, "width from host" if runtime else "row * STRIDE + col", fontsize=6, ha="center",
              color=RED if runtime else INK, style="italic")
    if runtime:
        arrow((x, y - 0.7), (x + 14.4, y - 0.7), RED, 0.9, "<->")


def diagram_warp(x, y):
    for warp in range(2):
        row_y = y + 4.6 - warp * 4.6
        grid_cells(x, row_y, 1, 12, 1.2, lambda row, col: "#d9c0ee" if col == 0 else "white")
        page.text(x - 0.6, row_y + 0.6, f"w{warp}", fontsize=5.5, ha="right", va="center", color=MUTED)
        arrow((x + 0.6, row_y + 0.6), (x + 16.5, y + 5.2 - warp * 4.6), GREEN, 0.9)
        page.add_patch(Rectangle((x + 16.5, y + 4.6 - warp * 4.6), 2.2, 2.2, facecolor="#d9f2e3", edgecolor=GREEN,
                                 linewidth=0.8))
    page.text(x + 9, y + 8.4, "lane 0 writes", fontsize=6, ha="center", color=INK, style="italic")


def diagram_linear_tiles(x, y):
    grid_cells(x, y + 3, 1, 12, 1.5, lambda row, col: TILE_COLORS[col // 3] if col < 11 else "white")
    for run in range(4):
        page.text(x + run * 4.5 + 2.25, y + 6.2, f"t{run}", fontsize=6, ha="center", color=BLUE)
        page.plot([x + run * 4.5 + 0.2, x + run * 4.5 + 4.3], [y + 5.7, y + 5.7], color=BLUE, lw=0.8)
    page.text(x + 9, y + 0.8, "N = 3, tail clipped", fontsize=6, ha="center", color=INK, style="italic")


def diagram_tiles(x, y, runtime=False):
    grid_cells(x, y + 1, 4, 6, 1.9, lambda row, col: TILE_COLORS[(row // 2) * 3 + col // 2])
    page.text(x + 5.7, y + 9.4, "R x C tile per thread", fontsize=6, ha="center", color=INK, style="italic")
    if runtime:
        arrow((x, y + 0.2), (x + 11.4, y + 0.2), RED, 0.9, "<->")
        page.text(x + 5.7, y - 1.6, "n from host", fontsize=6, ha="center", color=RED)


def diagram_scatter(x, y):
    grid_cells(x, y, 1, 8, 2.1, lambda row, col: "#fdf0ee", RED)
    for source, target in [(0, 5), (1, 2), (2, 7), (3, 0)]:
        arrow((x + source * 2.1 + 1.05, y + 5.4), (x + target * 2.1 + 1.05, y + 2.3), RED, 0.8)
        thread_dot(x + source * 2.1 + 1.05, y + 5.8, color=BLUE)
    page.text(x + 8.4, y + 8.2, "any index, caller proves", fontsize=6, ha="center", color=RED, style="italic")


def family_card(x, y, name, tag, tag_color, diagram, text_lines):
    box(x, y, 45, 21, "white", tag_color, 1.4)
    page.text(x + 2, y + 19.6, name, fontsize=9, fontweight="bold", family="monospace", color=tag_color, va="top")
    page.text(x + 43, y + 19.6, tag, fontsize=6.8, ha="right", va="top", color=tag_color, fontweight="bold")
    diagram(x + 3, y + 3.5)
    page.text(x + 22.5, y + 16.2, "\n".join(text_lines), fontsize=6.5, va="top", color=INK, linespacing=1.35)


def page_family():
    start_page()
    page_header("The DisjointSlice family",
                "DisjointSlice<T, IndexSpace>: the IndexSpace type decides which cells a thread may touch.")
    page.text(4, 115.5, "Same pointer and length underneath. Same rule on top: no two threads reach one cell.",
              fontsize=8.5, color=INK, va="top")
    cards = [
        ("Index1D", "DEFAULT, used in guide", GREEN, diagram_index_1d,
         ["One thread, one cell.", "Witness: thread::index_1d()", "Access: get_mut, get_mut_indexed,",
          "element_thread32", "Every kernel in the guide."]),
        ("Index2D<STRIDE>", "not used yet", MUTED, diagram_index_2d,
         ["Row-major grid, stride in the type.", "Witness: index_2d::<STRIDE>()",
          "flat = row * STRIDE + col.", "A wrong stride is a compile", "error."]),
        ("Runtime2DIndex", "not used yet", MUTED, lambda x, y: diagram_index_2d(x, y, True),
         ["Same grid, width set by the host.", "Witness: index_2d_runtime(&slice)",
          "Width rides in the launch packet,", "slice rejects col >= width.", "Packet gets a 3rd word."]),
        ("WarpIndex", "not used yet", MUTED, diagram_warp,
         ["One cell per warp, lane 0 writes.", "Witness: warp_index() is Some", "only for lane 0.",
          "Safe output for warp reductions", "instead of get_unchecked_mut."]),
        ("LinearTiles<N>", "not used yet", MUTED, diagram_linear_tiles,
         ["Each thread owns N contiguous", "cells. tile_thread32: whole", "tile only. thread_run32: clips",
          "the tail. grid_stride_runs32:", "loop over many runs."]),
        ("RowMajorTiles<R,C,STRIDE>", "not used yet", MUTED, diagram_tiles,
         ["Each thread owns an R x C", "rectangle, stride in the type.", "tile_2d32 checks the whole",
          "rectangle once, then views", "need no per-access check."]),
        ("RuntimeRowMajorTiles<R,C>", "not used yet", MUTED, lambda x, y: diagram_tiles(x, y, True),
         ["Same tiles, row width n comes", "from the host (GEMM style).", "tile_2d32_rt reads n from the",
          "slice, so threads cannot", "disagree about it."]),
        ("get_unchecked_mut(idx)", "ESCAPE HATCH, 67 uses", RED, diagram_scatter,
         ["No index space. Caller proves", "bounds and uniqueness.", "Used for computed offsets, e.g.",
          "silu_mul and rope in the", "guide. Needs unsafe."]),
    ]
    for index, (name, tag, color, diagram, lines) in enumerate(cards):
        column = index % 2
        row = index // 2
        family_card(4 + column * 47, 92 - row * 23, name, tag, color, diagram, lines)

    panel_title(4, 21.5, "Shared machinery")
    parts = [
        ("ThreadIndex<'kernel, Space>", "The witness a thread presents. !Copy, !Send, !Clone, built only from "
                                        "hardware ids (threadIdx, blockIdx), so it cannot be forged or shared."),
        ("#[launch_contract(domain)]", "Host proves the launch shape fits the space before running: domain 1 for "
                                       "flat spaces, 2 for 2D tile spaces. Mismatch is an error, not a trap."),
        ("SpaceLayout::Data", "() keeps the slice at { ptr, len }. u32 adds the runtime row width as a third word. "
                              "DisjointSlice is Send, not Sync: each thread holds its own copy."),
    ]
    for index, (name, text) in enumerate(parts):
        x = 4 + index * 31
        box(x, 2.5, 29.5, 16.5, "#f5f7fa", "#9aa5b1", 1.0)
        page.text(x + 1.5, 18, name, fontsize=7.2, fontweight="bold", family="monospace", color=INK, va="top")
        wrapped = []
        line = ""
        for word in text.split():
            if len(line) + len(word) + 1 > 46:
                wrapped.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        wrapped.append(line)
        page.text(x + 1.5, 14.3, "\n".join(wrapped), fontsize=6.3, color=MUTED, va="top", linespacing=1.35)


with PdfPages("disjoint_slice.pdf") as pdf:
    for build_page in (page_what_it_does, page_where_it_fits, page_family):
        build_page()
        pdf.savefig(figure)
        plt.close(figure)
