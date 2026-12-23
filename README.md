# InFuseR

Standalone influence-maximization implementations for undirected networks.

- [`infuser-mg/`](infuser-mg/) — INFuseR-MG (fused/restructured MixGreedy), C++17 + OpenMP.
- [`hyperfuser/`](hyperfuser/) — HyperFuseR (Count-Distinct sketches), x86-64 AVX2 + OpenMP.
- [`superfuser/`](superfuser/) — SuperFuseR, CUDA + OpenMP for one or more GPUs.

## Build and test

```sh
# CPU; works on Linux/macOS
make -C infuser-mg
make -C infuser-mg check

# x86-64 AVX2 + OpenMP
make -C hyperfuser

# NVIDIA CUDA; set ARCH to the GPU compute capability
make -C superfuser ARCH=80
make -C superfuser check-host
```

See each project README for dependencies, options and output format.

## Input graph format

Each executable reads a text graph file:

```text
n m
source destination probability
...
```

`n` is the vertex count and `m` the arc count. Rows must be sorted by source,
vertex IDs are zero-based, and probabilities lie in `[0, 1]`. For an
undirected graph, include both directions of every edge as separate arcs.

Example:

```sh
./infuser-mg/build/infuser-mg -K 50 -R 256 graph.txt
./hyperfuser/build/hyperfuser -K 50 -R 256 graph.txt
./superfuser/build/superfuser -g 1 -K 50 -R 64 graph.txt
```

`datasets` and `datasets_small` list SNAP graph URLs for benchmarking.

## Papers

- InFuseR: https://doi.org/10.1109/TPDS.2020.3038376
- HyperFuseR: https://doi.org/10.1016/j.ins.2023.119875
- SuperFuseR: https://doi.org/10.1109/IPDPS53621.2022.00093
