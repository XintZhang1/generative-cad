from .operations import repair_runtime


def main():
    try:
        repair_runtime()
    except (OSError, ValueError) as exc:
        import ctypes
        import sys

        if sys.platform == "win32":
            ctypes.windll.user32.MessageBoxW(0, str(exc), "Forma CAD", 16)
        raise
    from .launch import main as launch

    launch()


if __name__ == "__main__":
    main()
