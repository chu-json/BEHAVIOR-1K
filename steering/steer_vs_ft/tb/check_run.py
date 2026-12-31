"""Did an eval run finish with every requested episode?  check_run.py RUN -> prints 'got/want', exit 0 if complete."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402


def want(run):
    first = open(A.RUNS / run / "launch.log").readline()
    eps = first.split("eps=")[1].split()[0]
    n = 0
    for p in eps.split(","):
        a, _, b = p.partition("-")
        n += int(b) - int(a) + 1 if b else 1
    return n


def complete(run):
    """True when every part of 'a+b' exists and served all its episodes (analysis must never read a half-finished run)."""
    try:
        return all(len(A.load(p)) >= want(p) for p in run.split("+"))
    except Exception:
        return False


def done(runs):
    return [r for r in runs if complete(r)]


if __name__ == "__main__":
    try:
        w, g = want(sys.argv[1]), len(A.load(sys.argv[1]))
    except Exception as e:
        print(f"0/? ({type(e).__name__})")
        sys.exit(1)
    print(f"{g}/{w}")
    sys.exit(0 if g >= w else 1)
