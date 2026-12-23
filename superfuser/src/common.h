#pragma once
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using std::cerr;
using std::cout;
using std::endl;
using std::string;
using std::vector;

struct Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    void reset() { start = Clock::now(); }
    double elapsed() const { return std::chrono::duration<double>(Clock::now() - start).count(); }
} t;

struct edge_t {
    unsigned v;
    int w;
};
struct graph_t {
    size_t *xadj;
    size_t n, m;
    edge_t *adj;
};

inline graph_t read_txt(const string &filename) {
    std::ifstream in(filename);
    graph_t g{};
    if (!(in >> g.n >> g.m) || !g.n || g.n > INT_MAX || g.m > UINT32_MAX)
        throw std::runtime_error("cannot read graph header: " + filename);
    auto offsets = std::make_unique<size_t[]>(g.n + 1);
    auto edges = std::make_unique<edge_t[]>(g.m);
    size_t next = 0;
    for (size_t j = 0; j < g.m; ++j) {
        unsigned u, v;
        float p;
        if (!(in >> u >> v >> p) || u >= g.n || v >= g.n || u + 1 < next || !(p >= 0 && p <= 1))
            throw std::runtime_error("invalid or unsorted edge " + std::to_string(j + 1));
        while (next <= u)
            offsets[next++] = j;
        edges[j] = {v, p == 1 ? INT_MAX : int(p * 0x1p31f)};
    }
    if (!(in >> std::ws).eof()) throw std::runtime_error("extra graph data");
    while (next <= g.n)
        offsets[next++] = g.m;
    g.xadj = offsets.release();
    g.adj = edges.release();
    return g;
}

constexpr uint32_t HASHMASK = INT32_MAX;

inline uint32_t edge_hash(uint32_t u, uint32_t v) {
    uint64_t h = (uint64_t(u) << 32) | v;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    return (h ^ (h >> 33)) & HASHMASK;
}

inline auto get_rands(size_t n) {
    std::default_random_engine engine(42);
    std::uniform_int_distribution<int> draw(0, INT_MAX);
    auto seeds = std::make_unique<int[]>(n);
    for (size_t i = 0; i < n; ++i)
        seeds[i] = draw(engine);
    return seeds;
}

// Each device only needs arcs sampled by at least one of its simulations.
inline graph_t partition(const graph_t &graph, const int *seeds, int samples) {
    graph_t part{};
    part.n = graph.n;
    part.xadj = new size_t[part.n + 1]{};
    auto sampled = [&](unsigned u, edge_t e) {
        const auto hash = edge_hash(u, e.v);
        for (int b = 0; b < samples; ++b)
            if ((hash ^ seeds[b]) <= unsigned(e.w)) return true;
        return false;
    };
    for (unsigned u = 0; u < graph.n; ++u) {
        for (size_t i = graph.xadj[u]; i < graph.xadj[u + 1]; ++i)
            part.m += sampled(u, graph.adj[i]);
        part.xadj[u + 1] = part.m;
    }
    part.adj = new edge_t[part.m];
    size_t j = 0;
    for (unsigned u = 0; u < graph.n; ++u)
        for (size_t i = graph.xadj[u]; i < graph.xadj[u + 1]; ++i)
            if (sampled(u, graph.adj[i])) part.adj[j++] = graph.adj[i];
    return part;
}
