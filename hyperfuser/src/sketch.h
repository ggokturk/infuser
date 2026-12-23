#pragma once
#include "common.h"

int maxsum_novec(char *start, char *end, char *mask) {
    int acc = 0;
    for (char *i = start; i < end; i++) {
        acc += std::max(*i, *(mask++));
    }
    return acc;
}
inline __m256i expand_bits_to_bytes(uint32_t x) {
    __m256i xbcast = _mm256_set1_epi32(x);
    __m256i shufmask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                         0x0000000000000000);
    __m256i shuf = _mm256_shuffle_epi8(xbcast, shufmask);
    __m256i andmask = _mm256_set1_epi64x(0x8040201008040201);
    __m256i isolated_inverted = _mm256_and_si256(shuf, andmask);
    return _mm256_cmpeq_epi8(isolated_inverted, _mm256_setzero_si256());
}

#ifdef fillrate
uint64_t fr_filled = 0, fr_taken = 0;
#endif

template <bool check_blocked>
void simulate_sketch(const graph_t &g, const size_t R, char *hypers, int *rands, char *visited,
                     float threshold) {
    const int ITER_LIMIT = 20;
    vector<char> active(g.n, 1);
    vector<char> nactive(g.n, 0);
    for (int iter = 0; iter < ITER_LIMIT; iter++) {

    // Intentional R4 race: workers may read a neighbor's sketch while that
    // neighbor updates it. This matches the original HyperFuseR snapshot;
    // the behavior works as intended and does not affect the results.
#pragma omp parallel for schedule(dynamic, 8192)
        for (int u = 0; u < g.n; u++) {
            const uint32_t begin_p = g.xadj[u], end_p = g.xadj[u + 1];
            bool flag = false;
            auto hash_u = _mm_crc32_u32(0, u);
            for (uint32_t i = begin_p; i < end_p; i++) {
                const edge_t e = g.adj[i];
                if (!active[e.v]) continue;
                for (int r = 0; r < R; r += 32) {
                    auto hash = _mm_crc32_u32(hash_u, e.v) >> 1;
                    const auto edge_hash8 = _mm256_set1_epi32(hash),
                               threshold = _mm256_set1_epi32(g.adj[i].w);
                    unsigned packed = 0;
                    for (int b = 0; b < 32; b += 8) {
                        const auto prob_hash = _mm256_xor_si256(*(__m256i *)(&rands[r + b]), edge_hash8);
                        packed |= unsigned(_mm256_movemask_ps(
                                      _mm256_castsi256_ps(_mm256_cmpgt_epi32(threshold, prob_hash))))
                                  << (b);
                    }
                    if (packed == 0) continue;
#ifdef fillrate
#pragma omp atomic
                    fr_taken++;
                    uint64_t ones = double(_mm_popcnt_u32(packed));
#pragma omp atomic
                    fr_filled += ones;
#endif

                    if constexpr (check_blocked) {
                        const uint32_t blocked =
                            *(const uint32_t *)(visited + u * (R / 8) + r / 8);
                        packed &= ~blocked;
                    }

                    const auto cmp = expand_bits_to_bytes(~packed);
                    const auto cmp2 = _mm256_cmpgt_epi8(*(__m256i *)&hypers[e.v * R + r],
                                                        *(__m256i *)&hypers[u * R + r]);
                    const auto sel = _mm256_and_si256(cmp, cmp2);
                    *(__m256i *)&hypers[u * R + r] = _mm256_blendv_epi8(
                        *(__m256i *)&hypers[u * R + r], *(__m256i *)&hypers[e.v * R + r], sel);
                    const auto vcmp =
                        _mm256_cmp_ps(_mm256_setzero_ps(), _mm256_castsi256_ps(sel), _CMP_NEQ_OQ);
                    flag |= _mm256_movemask_ps(vcmp);
                }
            }
            if (flag) nactive[u] = true;
        }
        int64_t active_count = 0;
        int step = 100;
#pragma omp parallel for reduction(+ : active_count)
        for (int i = 0; i < g.n; i += step) {
            active_count += nactive[i];
        }
        double active_rate = double(active_count) * double(step) / g.n;
        if (active_rate <= threshold) {
            break;
        }
        swap(active, nactive);
        parfill(nactive, char(0));
    }
}

double run_ic_vertpar(const graph_t &g, const uint32_t S, const size_t R, int32_t *rand_seeds,
                      char *visited) {

    const uint32_t n = g.n, BLOCKSIZE = 64;
    const auto Roffset = R / 8;
    std::fill(visited + S * Roffset, visited + (S + 1) * Roffset, UINT8_MAX);
    const int ITER_LIMIT = 50;
    vector<char> active(g.n, 0);
    vector<char> nactive(g.n, 0);
    active[S] = 1;
    for (int iter = 0; iter < ITER_LIMIT; iter++) {
        bool cont = false;
#pragma omp parallel for schedule(dynamic, 8192) reduction(+ : cont)
        for (int u = 0; u < g.n; u++) {
            if (!active[u]) continue;
            auto hash_u = _mm_crc32_u32(0, u);
            const uint32_t begin_p = g.xadj[u], end_p = g.xadj[u + 1];
            for (uint32_t i = begin_p; i < end_p; i++) {
                const edge_t e = g.adj[i];
                bool flag = false;
                const uint32_t v = e.v;
                const auto edge_hash8 = _mm256_set1_epi32(_mm_crc32_u32(hash_u, g.adj[i].v) >> 1),
                           threshold = _mm256_set1_epi32(g.adj[i].w);

                for (int r = 0; r < R; r += BLOCKSIZE) {
                    const auto roffset = r / 8;

                    const uint64_t curr_sims = *((uint64_t *)&(visited[u * (Roffset) + (roffset)]));

                    uint64_t packed = 0;
                    for (int b = 0; b < BLOCKSIZE; b += 8) {
                        const auto prob_hash =
                            _mm256_xor_si256(*(__m256i *)(&rand_seeds[r + b]), edge_hash8);
                        packed |= uint64_t(_mm256_movemask_ps(
                                      _mm256_castsi256_ps(_mm256_cmpgt_epi32(threshold, prob_hash))))
                                  << (b);
                    }
                    // Intentional R3 race: concurrent workers
                    // OR visited bits into shared 64-bit words without
                    // synchronization. This matches the original HyperFuseR /
                    // oracle snapshot and is not intended to affect results.
                    const auto will_visit =
                        packed & curr_sims & ~(*(uint64_t *)&visited[v * (Roffset) + (roffset)]);
                    if (will_visit) {
                        *(uint64_t *)&visited[v * (Roffset) + (roffset)] |= will_visit;
                        flag = true;
                    }
                }
                if (flag) {
                    nactive[v] = true;
                    cont = true;
                }
            }
        }
        if (!cont) break;
        std::swap(active, nactive);
        parfill(nactive, char(0));
    }
    float score = parpopcnt((char *)visited, g.n * R / 8);
    return score / R;
}

#ifdef _MSC_VER
#define __builtin_clzll __lzcnt64
#endif
void hyperfuser(const graph_t &g, const int K, const size_t R, float eps, float tr, float trc,
                bool sorted) {
    auto hypers = get_aligned<char>(R * g.n);
    auto mask = get_aligned<char>(R);
    std::fill(mask.get(), mask.get() + R, 0);
    auto rand_seeds = get_rands(R);
    if (sorted) std::sort(rand_seeds.get(), rand_seeds.get() + R);

#pragma omp parallel for
    for (int i = 0; i < g.n; i++)
        for (int j = 0; j < R; j++)
            hypers[i * R + j] = __builtin_clzll(sketch_hash(~(i * R + j + R)));

    auto visited = get_aligned<char>(R * g.n / 8);
    t.reset();
    simulate_sketch<false>(g, R, hypers.get(), rand_seeds.get(), visited.get(), trc);
    vector<uint64_t> S;
    std::vector<int> estimates(g.n);

    float score = 0, base = 0;
    while (S.size() < K) {
#pragma omp parallel for
        for (int i = 0; i < g.n; i++)
            estimates[i] =
                maxsum_novec(hypers.get() + (i * R), hypers.get() + ((i + 1ull) * R), mask.get());
        uint64_t s =
            std::distance(estimates.begin(), std::max_element(estimates.begin(), estimates.end()));
        float max_s = powf(2.0f, float(estimates[s]) / R);

        score = run_ic_vertpar(g, s, R, rand_seeds.get(), visited.get());

        float mg = score - base;
        S.push_back(s);
        float err = (max_s - mg) / mg;
        float ratio = std::abs(max_s - mg) / score;
        cout << s << "\t" << score << "\t" << t.elapsed() << "\t" << err * 100 << '%' << endl;
        if (err > eps && ratio > tr) {
#pragma omp parallel for
            for (int i = 0; i < g.n; i++)
                for (int j = 0; j < R; j++)
                    hypers[i * R + j] = __builtin_clzll(sketch_hash(~(i * R + j + R)));

            for (auto i : S)
                memset(&hypers[i * R], 0, R);
            simulate_sketch<true>(g, R, hypers.get(), rand_seeds.get(), visited.get(), trc);
            std::fill(mask.get(), mask.get() + R, 0);
            base = score;
        } else {
            for (int j = 0; j < R; j += 32)
                *(__m256i *)&(mask[j]) =
                    _mm256_max_epi8(*(__m256i *)&(mask[j]), *(__m256i *)&(hypers[s * R + j]));
        }
    }
#ifdef fillrate
    cout << "fillrate:" << (double(fr_filled) / (double(fr_taken) * sizeof(int) * 8)) << endl;
#endif
}
