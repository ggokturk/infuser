# SuperFuseR

Standalone [SuperFuseR](https://doi.org/10.1109/IPDPS53621.2022.00093)
for one or more NVIDIA GPUs. Build with CUDA, `nvcc` and an OpenMP-capable
C++17 host compiler. The default target is SM 80. Set `ARCH` to the numeric
compute capability of the target GPU.

```sh
make ARCH=80
./build/superfuser -g 1 -K 50 -R 64 graph.txt
./build/superfuser -g 2 -K 50 -R 256 -o seeds.txt graph.txt
```

`make buildcuda` also builds the executable. Run `make check-host` with just
a C++17 compiler to check the host's per-device arc filtering. This test
does not launch CUDA kernels.

The first line of the graph file is `n m` for vertex count and arc count.
Supply exactly `m` rows of `source destination probability` sorted by source,
with zero-based IDs and probabilities in [0, 1]. Count both directions of
each undirected edge.

- `-g` selects 1 to 16 available devices and defaults to 1. Each device uses
  one OpenMP worker.
- `-R` gives the total number of simulations and defaults to 64. Divide them
  evenly among devices, with 32 to 1024 simulations per device in multiples
  of 32.
- `-K` selects 1 to n seeds and defaults to 50.
- `-o` writes results to a file. Standard output is the default.

Each output row gives the selected vertex, cumulative score and elapsed
seconds at selection.
