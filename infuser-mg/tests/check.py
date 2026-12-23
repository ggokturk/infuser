"""CLI regression tests for vertex-major INFuseR-MG."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

exe = Path(__file__).resolve().parents[1] / "build" / "infuser-mg"


def run(graph, *args, threads=1, ok=True):
    result = subprocess.run(
        [exe, *args, graph], text=True, capture_output=True,
        env=dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE"))
    assert (result.returncode == 0) == ok, result
    return result.stdout


def rows(text):
    return [(int(v), float(score), int(tries))
            for v, score, seconds, tries in (line.split() for line in text.splitlines())]


with TemporaryDirectory() as tmp:
    graph = Path(tmp) / "graph.txt"
    output = Path(tmp) / "out.txt"
    # Three components, including a trailing isolated vertex. Root 0 must reach
    # vertex 1 via vertex 2. Covered vertices must have zero marginal gain.
    graph.write_text("6 6\n0 2 1\n1 2 1\n2 0 1\n2 1 1\n3 4 1\n4 3 1\n")
    for r in ("1", "7", "64", "257"):
        args = ("-M", "InFuseR", "-K", "6", "-R", r)
        serial = rows(run(graph, *args))
        assert sorted(v for v, _, _ in serial) == list(range(6))
        assert [score for _, score, _ in serial] == [3, 5, 6, 6, 6, 6]
        assert not run(graph, *args, "-o", output, threads=4)
        assert len(rows(output.read_text())) == 6
        assert not run(graph, *args, "-o", output)
        assert rows(output.read_text()) == serial

    graph.write_text("6 8\n0 1 .3\n1 0 .3\n1 2 .5\n2 1 .5\n"
                     "2 3 .9\n3 2 .9\n3 4 .1\n4 3 .1\n")
    args = ("-K", "6", "-R", "257")
    serial = rows(run(graph, *args))
    assert 1 < serial[0][1] < 5 and serial[-1][1] == 6
    assert len(rows(run(graph, *args, threads=4))) == 6
    assert rows(run(graph, *args, "-s", "0")) == serial
    run(graph, "-K", "7", ok=False)
    run(graph, "-K", "1", "-R", "0", ok=False)
    graph.write_text("3 1\n0 3 1\n")
    run(graph, "-K", "1", ok=False)
print("INFuseR-MG checks passed")
