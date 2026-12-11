import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()      # must run first: background workers start as copies of this program
    from stonemaker.gui.app import main
    sys.exit(main())
