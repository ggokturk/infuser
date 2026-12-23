#include "infusermg.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__SSE4_2__)
#include <nmmintrin.h>
#elif defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace mg {

// Same ordered CRC32C as InFuseR's scc(). Compute it once per input arc.
static uint32_t crc_word(uint32_t crc, uint32_t word) {
#if defined(__SSE4_2__)
    return _mm_crc32_u32(crc, word);
#elif defined(__ARM_FEATURE_CRC32)
    return __crc32cw(crc, word);
#else
    crc ^= word;
    for (int bit = 0; bit < 32; ++bit)
        crc = (crc >> 1) ^ ((crc & 1) ? 0x82f63b78u : 0u);
    return crc;
#endif
}

Graph read_graph(std::istream &input) {
    size_t n, m;
    if (!(input >> n >> m) || !n || n > UINT32_MAX) throw std::runtime_error("invalid graph header");
    Graph g;
    g.offsets.resize(n + 1);
    g.edges.reserve(m);
    size_t next = 0;
    for (size_t j = 0; j < m; ++j) {
        uint32_t u, v;
        float p;
        if (!(input >> u >> v >> p) || u >= n || v >= n || size_t(u) + 1 < next || !(p >= 0 && p <= 1))
            throw std::runtime_error("invalid or unsorted edge " + std::to_string(j + 1));
        while (next <= u)
            g.offsets[next++] = j;
        const auto threshold = static_cast<uint32_t>(p * 0x1p31f);
        g.edges.push_back({v, threshold, crc_word(crc_word(0, u), v) >> 1});
    }
    if (!(input >> std::ws).eof()) throw std::runtime_error("extra graph data");
    while (next <= n)
        g.offsets[next++] = m;
    return g;
}

// Original InFuseR label propagation: labels are vertex-major and each
// 8-lane block is read-modify-written as a unit.
static void scc(float scores[], const Graph &g, size_t R, size_t blocksize,
                float counts_ptr[], uint32_t labels_ptr[], const uint32_t *rand_seeds) {
    const size_t n = g.size();
    for (size_t r = 0; r < R; r += blocksize) {
        float *counts = counts_ptr + r * n;
        uint32_t *labels = labels_ptr + r * n;

        for (size_t i = 0; i < n; ++i)
            for (size_t b = 0; b < blocksize; ++b)
                labels[i * blocksize + b] = static_cast<uint32_t>(i);

        bool cont = true;
        std::unique_ptr<bool[]> active(new bool[n]);
        std::unique_ptr<bool[]> nactive(new bool[n]);
#pragma omp parallel for
        for (size_t i = 0; i < n; ++i)
            active[i] = true;
#pragma omp parallel for
        for (size_t i = 0; i < n; ++i)
            nactive[i] = false;

        while (cont) {
            cont = false;
            // Intentional R2 race: concurrent workers update
            // shared target-label blocks without synchronization, and share
            // active/termination flags. This matches the original InFuseR
            // snapshot; do not synchronize or restructure this propagation.
#pragma omp parallel for schedule(dynamic)
            for (size_t source = 0; source < n; ++source) {
                if (!active[source]) continue;
                const size_t begin = g.offsets[source];
                const size_t end = g.offsets[source + 1];
                bool localflag = false;
                for (size_t i = begin; i < end; ++i) {
                    const Edge &e = g.edges[i];
                    const size_t target = e.target;
                    bool blockflag = false;
                    for (size_t b = 0; b < blocksize; b += 8) {
                        const size_t width = std::min<size_t>(8, blocksize - b);
                        uint32_t label_target[8];
                        uint32_t label_source[8];
                        uint32_t updated[8];
                        bool changed = false;
                        for (size_t j = 0; j < width; ++j) {
                            label_target[j] = labels[target * blocksize + b + j];
                            label_source[j] = labels[source * blocksize + b + j];
                            const bool live = (e.hash ^ rand_seeds[b + j]) < e.threshold;
                            const bool colormask =
                                static_cast<int32_t>(label_target[j]) >
                                static_cast<int32_t>(label_source[j]);
                            if (live && colormask) {
                                updated[j] = label_source[j];
                                changed = true;
                            } else {
                                updated[j] = label_target[j];
                            }
                        }
                        if (changed) {
                            for (size_t j = 0; j < width; ++j)
                                labels[target * blocksize + b + j] = updated[j];
                            blockflag = true;
                        }
                    }
                    if (blockflag) {
                        nactive[target] = true;
                        localflag = true;
                    }
                }
                if (localflag)
                    cont = true;
            }
            std::swap(active, nactive);
#pragma omp parallel for
            for (size_t i = 0; i < n; ++i)
                nactive[i] = false;
        }

        // Intentional R1 race: concurrent vertices with the
        // same component label increment the same counter without
        // synchronization, matching the original InFuseR snapshot.
        // Do not restructure or synchronize this loop.
#pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            for (size_t b = 0; b < blocksize; ++b) {
                const uint32_t label = labels[i * blocksize + b];
                counts[label * blocksize + b]++;
            }
        }
#pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            for (size_t b = 0; b < blocksize; ++b) {
                const uint32_t label = labels[i * blocksize + b];
                const float count = counts[label * blocksize + b];
                scores[i] += count;
            }
        }
    }
}

static void get_s_cc(unsigned s_cc[], const Graph &g, const std::vector<unsigned> &S,
                     size_t k, size_t R, const uint32_t labels_ptr[], size_t blocksize) {
    if (k < 2) return;
    const size_t n = g.size();
    for (size_t r = 0; r < R; r += blocksize) {
        const uint32_t *labels = labels_ptr + r * n;
        const size_t i = k - 2;
#pragma omp parallel for
        for (size_t j = 0; j < blocksize; ++j)
            s_cc[i * blocksize + j] = labels[S[i] * blocksize + j];
    }
}

static double run(const Graph &g, const std::vector<unsigned> &S, size_t k, size_t R,
                  const unsigned *s_cc, const uint32_t labels_ptr[],
                  const float counts_ptr[], size_t blocksize) {
    double score = 0;
    const size_t n = g.size();
    for (size_t r = 0; r < R; r += blocksize) {
        const float *counts = counts_ptr + r * n;
        const uint32_t *labels = labels_ptr + r * n;
        const uint32_t u = S[k - 1];
#pragma omp parallel for reduction(+:score)
        for (size_t b = 0; b < blocksize; ++b) {
            const uint32_t label = labels[u * blocksize + b];
            bool flag = true;
            for (size_t i = 0; i < k - 1; ++i) {
                if (label == s_cc[i * blocksize + b])
                    flag = false;
            }
            if (flag)
                score += counts[label * blocksize + b];
        }
    }
    return score / static_cast<double>(R);
}

void infusermg(const Graph &g, size_t k, size_t simulations, bool sorted, std::ostream &out) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const size_t n = g.size();
    if (k == 0 || k > n || !simulations || simulations > UINT32_MAX ||
        simulations > std::numeric_limits<size_t>::max() / sizeof(uint32_t) / n ||
        k > std::numeric_limits<size_t>::max() / sizeof(unsigned) / simulations)
        throw std::invalid_argument("require 1 <= K <= n and a valid positive R");

    std::default_random_engine rng(42);
    std::uniform_int_distribution<int> draw(0, INT32_MAX);
    std::vector<uint32_t> rand_seeds(simulations);
    for (auto &seed : rand_seeds)
        seed = static_cast<uint32_t>(draw(rng));
    if (sorted)
        std::sort(rand_seeds.begin(), rand_seeds.end());

    const size_t size = simulations * n;
    const size_t blocksize = simulations;
    std::vector<float> scores(n, 0.0f);
    std::vector<float> counts(size, 0.0f);
    std::vector<uint32_t> labels(size);

    scc(scores.data(), g, simulations, blocksize, counts.data(), labels.data(), rand_seeds.data());

    std::vector<unsigned> S(k);
    std::vector<unsigned> iteration(n, 0);
    std::vector<float> marginal_gain(n, 0.0f);
    auto cmp = [&](uint32_t left, uint32_t right) {
        return marginal_gain[left] < marginal_gain[right];
    };
    std::priority_queue<uint32_t, std::vector<unsigned>, decltype(cmp)> q(cmp);
    for (size_t i = 0; i < n; ++i) {
        marginal_gain[i] = scores[i] / static_cast<double>(simulations);
        q.push(static_cast<uint32_t>(i));
    }

    float score = 0.0f;
    uint64_t tries = 0;
    std::vector<unsigned> s_cc(k * simulations);
    out << std::fixed << std::setprecision(2);
    for (size_t selected = 0; selected < k;) {
        const uint32_t u = q.top();
        q.pop();
        S[selected] = u;
        if (iteration[u] == selected) {
            ++selected;
            score += marginal_gain[u];
            get_s_cc(s_cc.data(), g, S, selected + 1, simulations, labels.data(), blocksize);
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            out << u << '\t' << score << '\t' << seconds << '\t' << tries << '\n';
        } else {
            ++tries;
            marginal_gain[u] = static_cast<float>(
                run(g, S, selected + 1, simulations, s_cc.data(), labels.data(),
                    counts.data(), blocksize));
            iteration[u] = static_cast<unsigned>(selected);
            q.push(u);
        }
    }
}

} // namespace mg
