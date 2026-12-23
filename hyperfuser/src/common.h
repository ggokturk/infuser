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

#include <immintrin.h>

template <class T> auto get_aligned(size_t n) {
    void *memory = nullptr;
    if (posix_memalign(&memory, 64, sizeof(T) * n)) throw std::bad_alloc();
    auto *ptr = static_cast<T *>(memory);
    std::fill_n(ptr, n, 0);
    return std::unique_ptr<T[], decltype(&std::free)>(ptr, &std::free);
}

inline auto get_rands(size_t n) {
    std::default_random_engine engine(42);
    std::uniform_int_distribution<int> draw(0, INT_MAX);
    auto seeds = get_aligned<int>(n);
    for (size_t i = 0; i < n; ++i)
        seeds[i] = draw(engine);
    return seeds;
}

inline uint64_t parpopcnt(const char *ptr, size_t size) {
    uint64_t count = 0;
#pragma omp parallel for reduction(+ : count)
    for (size_t i = 0; i < size; i += 8) {
        uint64_t word;
        std::memcpy(&word, ptr + i, sizeof(word));
        count += _mm_popcnt_u64(word);
    }
    return count;
}

inline void parfill(vector<char> &buf, char value) {
#pragma omp parallel for
    for (size_t i = 0; i < buf.size(); ++i)
        buf[i] = value;
}
inline uint64_t sketch_hash(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53L;
    h ^= h >> 33;
    return h;
    ;
}
