# InFuseR-MG

Standalone implementation of INFuseR-MG, the fused and restructured
MixGreedy variant from [InFuseR's TPDS paper](https://doi.org/10.1109/TPDS.2020.3038376)
for undirected networks. Build with C++17 and OpenMP. On macOS with Apple
Clang, install Homebrew `libomp` or set `LIBOMP` to its installation prefix.

```sh
make
make check
./build/infuser-mg -K 2 -R 256 graph.txt
```

The checks use Python 3. Set `OMP_NUM_THREADS` to control the worker count.
The defaults are 50 seeds and 256 simulations. Use `1 <= K <= n` and a
positive `R`. Use `-s 0` to disable sorting the simulation seeds or
`-o path` to write results to a file. Both `-M InFuseR` and `-M InFuseR-MG`
select the same implementation.

## Input and output

The header gives the vertex count and arc count. Each remaining row gives
a zero-based source, destination and probability in [0, 1]. Sort rows by
source. Include both directions of every undirected edge in the arc count.
For example, this graph has a three-vertex path and an isolated vertex.

```text
4 4
0 1 1
1 0 1
1 2 1
2 1 1
```

Each tab-separated output row gives the chosen vertex, cumulative average
coverage, elapsed seconds and cumulative number of gain recomputations.

## Label propagation layout

[INFuseR-MG](src/infusermg.cpp) follows the original InFuseR `scc` layout.
Labels are vertex-major: `labels[vertex * R + simulation]`. Propagation runs
over vertices in parallel with active/nactive frontiers, updating each
eight-label block as a unit. As in the original `scc` path, the hash uses the
ordered pair of endpoints. The two directions of an edge can therefore have
different sampling outcomes.

Labels are initialized to each vertex's own ID and the smallest reaching label
is propagated along sampled arcs until no frontier changes remain. Counts are
then accumulated into `counts[label * R + simulation]`, and lazy greedy
selection uses the original `get_s_cc` and `run` helpers. The two main arrays
use `8 * n * R` bytes in total, plus graph and scoring storage.
