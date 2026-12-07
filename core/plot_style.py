"""Style biểu đồ dùng chung cho mọi script (màu, nền, lưới), để các hình trong project trông giống nhau.

Cách dùng:
    from core.plot_style import C, figure
    fig, ax = figure(3, (11, 9))          # 3 hàng biểu đồ chung trục x
    ax[0].plot(x, y, color=C['blue'])
    fig.tight_layout(); fig.savefig(path, dpi=110)
"""
C = {
    'blue': '#2a78d6',      # bản đã sửa / đại lượng chính
    'orange': '#eb6834',    # WHAM gốc
    'aqua': '#1baf7a',      # sau sửa
    'red': '#e34948',       # cảnh báo
    'muted': '#52514e',     # chữ, đường tham chiếu
    'grid': '#e4e3df',
    'bg': '#fcfcfb',
    'shade': '#f0efec',     # nền đánh dấu đoạn (pha bay, frame đổi giả thuyết)
}


def figure(rows, figsize):
    """Tạo hình `rows` hàng biểu đồ chung trục x, đã đặt style. Trả (fig, mảng ax)."""
    import matplotlib
    matplotlib.use('Agg')                  # không cần màn hình (chạy trong WSL)
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': C['grid'], 'axes.labelcolor': C['muted'],
                         'xtick.color': C['muted'], 'ytick.color': C['muted'],
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(rows, 1, figsize=figsize, sharex=True, facecolor=C['bg'])
    for a in ax:
        a.set_facecolor(C['bg'])
        a.grid(axis='y', color=C['grid'], lw=0.8)
    return fig, ax


def shade(ax, start, end):
    """Tô nền đoạn frame [start, end] trên mọi biểu đồ trong ax."""
    for a in ax:
        a.axvspan(start - 0.5, end + 0.5, color=C['shade'], lw=0, zorder=0)
