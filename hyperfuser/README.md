# HyperFuseR

Standalone CPU implementation of [HyperFuseR](https://doi.org/10.1016/j.ins.2023.119875)
and its influence oracle. Build on x86-64 with C++17, OpenMP, AVX2, SSE4.2
and POPCNT.

```sh
make
./build/hyperfuser -K 2 -R 256 graph.txt
./build/hyperfuser_fillrate -K 2 -R 256 graph.txt
printf '0 3\n' | ./build/hyperfuser -M oracle -R 256 graph.txt
```

Start the graph file with `n m` for vertex count and arc count. Follow it
with exactly `m` rows of `source destination probability`, sorted by source.
Vertex IDs start at zero and probabilities lie in [0, 1]. Include both arcs
for each undirected edge.

| Option | Default | Meaning |
| --- | --- | --- |
| `-K` | 50 | Number of seeds to select, between 1 and n |
| `-R` | 256 | Simulations, positive; rounded up to a multiple of 64 |
| `-M` | HyperFuseR | Use `oracle` to score seed IDs read from stdin until EOF |
| `-s` | 1 | Sort the simulation seeds during selection |
| `-e` | 0.3 | Relative error threshold for rebuilding sketches |
| `-t` | 0.01 | Error as a fraction of total spread for rebuilding sketches |
| `-c` | 0.02 | Active fraction threshold for stopping sketch propagation |
| `-o` | stdout | Output file |

Selection prints the chosen vertex, cumulative simulated spread, elapsed
seconds and estimated error percentage. The fill-rate binary adds a final
fill fraction. Oracle mode prints the cumulative spread for the supplied set.

The original in-place propagation and visited-mask behavior remain in
[src/sketch.h](src/sketch.h).
