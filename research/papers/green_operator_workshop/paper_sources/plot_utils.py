import os
import sys


def wants_show(argv=None):
    argv = sys.argv if argv is None else argv
    return "--show" in argv


def configure_matplotlib(matplotlib, interactive_backend="TkAgg"):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    if wants_show():
        backend = os.environ.get("MPLBACKEND", interactive_backend)
        matplotlib.use(backend, force=True)
    else:
        matplotlib.use("Agg", force=True)


def add_show_arg(parser):
    parser.add_argument("--show", action="store_true", help="Display saved figures interactively before closing them.")


def close_or_show(plt, fig=None):
    if wants_show():
        print(f"matplotlib backend: {plt.get_backend()}", flush=True)
        plt.show(block=True)
    if fig is not None:
        plt.close(fig)


def close_or_show_all(plt, *figs):
    if wants_show():
        print(f"matplotlib backend: {plt.get_backend()}", flush=True)
        plt.show(block=True)
    for fig in figs:
        if fig is not None:
            plt.close(fig)
