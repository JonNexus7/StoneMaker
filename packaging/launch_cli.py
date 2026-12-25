import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()      # must run first: big models start helpers as copies of this program
    from stonemaker.cli import main
    sys.exit(main())
