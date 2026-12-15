"""Write the numbers and tables of an analysis script to a text file in results/, instead of to the terminal.

Everything printed inside the with block ends up in the file. There is one file per script, overwritten on
every run, and the folder is in git: after a re-run, git diff shows whether any result has changed. The file
is only written when the block finishes, so a script that stops halfway leaves the earlier results as they were.

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Usage:
    from menu_finder.shared.results import write_results

    with write_results("coverage.txt"):
        print("goes to results/coverage.txt")
"""
import io
from contextlib import contextmanager, redirect_stdout

from menu_finder.shared.config import RESULTS_DIR


@contextmanager
def write_results(filename):
    text = io.StringIO()
    with redirect_stdout(text):
        yield
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / filename).write_text(text.getvalue(), encoding="utf-8")
    print(f"Wrote {RESULTS_DIR / filename}")
