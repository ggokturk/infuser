#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

namespace mg {

struct Edge {
    uint32_t target, threshold, hash;
};

struct Graph {
    std::vector<size_t> offsets;
    std::vector<Edge> edges;
    size_t size() const { return offsets.size() - 1; }
};

Graph read_graph(std::istream &input);
void infusermg(const Graph &graph, size_t k, size_t simulations, bool sorted, std::ostream &output);

} // namespace mg
