#include "common.h"
#include <cstdio>
#include <cuda_runtime.h>
#include <omp.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/distance.h>
#include <thrust/extrema.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/transform.h>

template <class T> thrust::device_ptr<T> p(T *ptr) { return thrust::device_ptr<T>(ptr); }
inline void assert_gpu(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        cerr << "CUDAERR:" << cudaGetErrorString(code) << file << ":" << line << endl;
        abort();
    }
}
#define cuchk(ans)                                                                                      \
    {                                                                                                   \
        assert_gpu((ans), __FILE__, __LINE__);                                                          \
    }
template <class T> T *get_dev(size_t size) {
    T *t;
    cuchk(cudaMalloc((void **)&t, sizeof(T) * size));
    cuchk(cudaMemset(t, 0, sizeof(T) * size));
    return t;
}
template <class T> T *devcpy(T *host_t, size_t size) {
    if (!size) return nullptr;
    T *dev_t;
    cuchk(cudaMalloc((void **)&dev_t, sizeof(T) * size));
    cuchk(cudaMemcpy(dev_t, host_t, size * sizeof(T), cudaMemcpyHostToDevice));
    return dev_t;
}

__device__ inline uint64_t dev_hash64(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53L;
    h ^= h >> 33;
    return h;
}
__device__ inline uint32_t dev_edge_hash(uint32_t a, uint32_t b) {
    return dev_hash64((((uint64_t)a) << 32) | b) & INT32_MAX;
}
const auto ITEMS_PER_REG = 4;
__global__ void fill_hypersx(float *hypers, const size_t n, const int c, const int offset) {
    size_t R = blockDim.x;
    int j = threadIdx.x;

    for (size_t i = blockIdx.x; i < n; i += (gridDim.x)) {
        if (hypers[i * R + j] == -1) continue;
        float reg = 0;
        uint64_t nonce = ~(i * c + j + R + offset);
        for (int k = 0; k < ITEMS_PER_REG; k++) {
            nonce = dev_hash64(nonce);
            reg += 1.f / (float)__clzll(nonce);
        }
        hypers[i * R + j] = ITEMS_PER_REG / reg;
    }
}
template <typename T> __global__ void simulate_kernelng(graph_t g, size_t R, T *hypers, int *rands) {
    int j = threadIdx.x;
    const auto r = rands[j];
    for (size_t i = blockIdx.x; i < g.n; i += (gridDim.x)) {
        auto reg = hypers[i * R + j];
        if (reg < 0) continue;
        for (size_t x = g.xadj[i]; x < g.xadj[i + 1]; x++) {
            const edge_t e = g.adj[x];
            auto hash = dev_edge_hash(i, e.v);
            if (((hash ^ r) <= e.w)) reg = max(reg, hypers[e.v * R + j]);
        }
        hypers[i * R + j] = reg;
    }
}

template <typename T> __inline__ __device__ T reduce_warp(T val) {
    for (int offset = (warpSize >> 1); offset > 0; offset = (offset >> 1))
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}
template <typename T> __inline__ __device__ T reduce_block(T val) {
    static __shared__ T s[32];
    int lane = threadIdx.x & 0x1f;
    int warp = threadIdx.x >> 5;
    val = reduce_warp(val);
    if (lane == 0) s[warp] = val;
    __syncthreads();
    val = (threadIdx.x < blockDim.x / warpSize) ? s[lane] : 0;
    if (warp == 0) val = reduce_warp(val);
    return val;
}

template <typename T, typename T2>
__global__ void maxsum_gpu(T *hypers, int R, size_t N, T *mask, T2 *estimates) {
    int j = threadIdx.x;
    const auto reg = mask[j];
    for (size_t i = blockIdx.x; i < N; i += (gridDim.x)) {
        T2 m = max(hypers[i * R + j], reg);
        m = reduce_block(m);
        if (j == 0) estimates[i] = m;
    }
}
auto N_BLOCKS = 2048 * 2;
template <typename T>
__global__ void process_queueng(const int *q, const int *q_end, int *q_next, int *q_next_end,
                                unsigned int *in_q, const graph_t g, const size_t R, const int *rands,
                                T *hypers, const size_t QUEUE_LIMIT) {

    int i = blockIdx.x;
    int j = threadIdx.x;
    int stride = gridDim.x;
    int rnd = rands[j];
    const size_t end = *q_end;
    for (size_t q_i = i; q_i < end; q_i += stride) {
        int vertex = q[q_i];
        atomicExch(&in_q[vertex], 0);
        const bool participate = hypers[vertex * R + j] == -1;
        unsigned warp_active = __ballot_sync(0xFFFFFFFFu, participate);
        if (!warp_active) continue;
        for (size_t it = g.xadj[vertex]; it < g.xadj[vertex + 1]; it++) {
            int flag = 0;
            const edge_t e = g.adj[it];
            if (participate) {
                auto hash = dev_edge_hash(vertex, e.v);
                if (((rnd ^ hash) <= e.w) && hypers[e.v * R + j] != -1) {
                    hypers[e.v * R + j] = -1;
                    flag = 1;
                }
            }
            // Aggregate enqueues per warp: at most one atomic claim/reservation
            // per edge per warp instead of one per simulation thread.
            unsigned any_flag = __ballot_sync(0xFFFFFFFFu, flag);
            if (any_flag && (j & 31) == 0) {
                if (atomicExch(&in_q[e.v], 1) == 0) {
                    int pos = atomicAdd(q_next_end, 1);
                    if (pos < (int)QUEUE_LIMIT)
                        q_next[pos] = e.v;
                }
            }
        }
    }
}
constexpr int max_devices = 16;
float *estimates[max_devices];
float device_scores[max_devices];
size_t chosen_seed;
template <typename T>
void superfuser_gpufx2(const graph_t &g, const int K, const size_t R, int *rand_seeds, int id,
                       int n_devices) {
    T *dev_hypers = get_dev<T>(R * g.n), *dev_mask = get_dev<T>(R);
    float *dev_fbuffer = get_dev<float>(g.n);
    float *dev_estimates = get_dev<float>(g.n);
    estimates[id] = dev_estimates;
    int *dev_q = get_dev<int>(g.n);
    int *dev_q_size = get_dev<int>(1);
    int *dev_q_next = get_dev<int>(g.n);
    int *dev_q_next_size = get_dev<int>(1);
    unsigned int *dev_in_q = get_dev<unsigned int>(g.n);

    auto dev_rand_seeds = devcpy(rand_seeds, R);

    fill_hypersx<<<N_BLOCKS, R>>>(dev_hypers, g.n, n_devices * R, id * R);

    graph_t dev_g = g;
    if (id == 0) t.reset();
    int bfs_iter_limit = 20;
    int simulation_limit = 10;

    for (int i = 0; i < simulation_limit; i++) {
        simulate_kernelng<<<N_BLOCKS, R>>>(dev_g, R, dev_hypers, dev_rand_seeds);
    }
    vector<uint64_t> S;
    vector<float> time;
    float score = 0, old_score = 0;
    size_t s;
    vector<float> scores;
    for (int round = 0; round < K; ++round) {

        maxsum_gpu<<<N_BLOCKS, R, R>>>(dev_hypers, R, g.n, dev_mask, dev_estimates);

        cuchk(cudaDeviceSynchronize());

        for (int i = 1; i < n_devices; i *= 2) {
#pragma omp barrier
            if (id % (2 * i) != 0 || id + i >= n_devices) continue;
            cuchk(cudaMemcpy(dev_fbuffer, estimates[id + i], g.n * sizeof(float), cudaMemcpyDefault));
            thrust::transform(p(dev_fbuffer), p(dev_fbuffer + g.n), p(dev_estimates), p(dev_estimates),
                              thrust::plus<float>());
        }

        if (id == 0) {

            auto max_elem = thrust::max_element(p(dev_estimates), p(dev_estimates) + g.n);
            size_t s = thrust::distance(p(dev_estimates), max_elem);
            S.push_back(s);
            time.push_back(t.elapsed());
            chosen_seed = s;
        }
#pragma omp barrier
        s = chosen_seed;
        thrust::transform(p(dev_hypers + (R * s)), p(dev_hypers + (R * s) + R), p(dev_mask), p(dev_mask),
                          thrust::maximum<float>());
        thrust::fill(p(dev_hypers) + s * R, p(dev_hypers) + s * R + R, -1.f);

        if (old_score > 0 && score / old_score < 1.001) {
            if (id == 0) scores.push_back(score);
            continue;
        }

        thrust::fill(p(dev_q), p(dev_q) + 1, s);
        thrust::fill(p(dev_q_size), p(dev_q_size) + 1, 1);
        int next_size = 1;
        for (int bfs_iter = 0; bfs_iter < bfs_iter_limit; bfs_iter++) {
            cuchk(cudaMemset(dev_q_next_size, 0, sizeof(int)));
            process_queueng<<<std::min(next_size, N_BLOCKS), R>>>(dev_q, dev_q_size, dev_q_next,
                                                                  dev_q_next_size, dev_in_q, dev_g, R,
                                                                  dev_rand_seeds, dev_hypers, g.n);
            cuchk(cudaMemcpy(&next_size, dev_q_next_size, sizeof(int), cudaMemcpyDeviceToHost));
            if (next_size == 0) break;
            std::swap(dev_q, dev_q_next);
            std::swap(dev_q_size, dev_q_next_size);
        }
        old_score = score;
        score = thrust::count(p(dev_hypers), p(dev_hypers) + g.n * R, -1.0f) / double(R);
        device_scores[id] = score;

#pragma omp barrier
        if (id == 0) {
            score = 0;
            for (int i = 0; i < n_devices; i++)
                score += device_scores[i] / n_devices;
            scores.push_back(score);
            device_scores[0] = score;
        }
#pragma omp barrier
        score = device_scores[0];

        fill_hypersx<<<N_BLOCKS, R>>>(dev_hypers, g.n, n_devices * R, id * R);
        for (int i = 0; i < simulation_limit; i++)
            simulate_kernelng<<<N_BLOCKS, R>>>(dev_g, R, dev_hypers, dev_rand_seeds);
        thrust::fill(p(dev_mask), p(dev_mask + R), 0);
    }
    if (id == 0)
        for (int i = 0; i < K; i++)
            cout << S[i] << "\t" << scores[i] << "\t" << time[i] << endl;
    cudaFree(dev_rand_seeds);
    cudaFree(dev_hypers);
    cudaFree(dev_mask);
    cudaFree(dev_fbuffer);
    cudaFree(dev_estimates);
    cudaFree(dev_q);
    cudaFree(dev_q_size);
    cudaFree(dev_q_next);
    cudaFree(dev_q_next_size);
    cudaFree(dev_in_q);
}

int main(int argc, char **argv) try {
    int k = 50, simulations = 64, devices = 1;
    string path, output;
    for (int i = 1; i < argc; ++i) {
        string option = argv[i];
        auto next = [&]() -> string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + option);
            return argv[i];
        };
        if (option == "-K")
            k = std::stoi(next());
        else if (option == "-R")
            simulations = std::stoi(next());
        else if (option == "-g")
            devices = std::stoi(next());
        else if (option == "-o")
            output = next();
        else if (option == "--help" || option == "-h") {
            cout << "Usage: superfuser [-g devices] [-K seeds] [-R simulations] [-o file] graph.txt\n";
            return 0;
        } else if (option[0] == '-' || !path.empty()) {
            throw std::invalid_argument("unexpected argument " + option);
        } else
            path = option;
    }
    if (devices < 1 || devices > max_devices || simulations <= 0 || simulations % (32 * devices) ||
        simulations / devices > 1024)
        throw std::invalid_argument("use 1-16 GPUs and 32-1024 simulations per GPU in full warps");
    int available = 0;
    cuchk(cudaGetDeviceCount(&available));
    if (devices > available) throw std::runtime_error("too few CUDA devices");
    auto graph = read_txt(path);
    if (k <= 0 || size_t(k) > graph.n) throw std::invalid_argument("require 1 <= K <= n");
    if (!output.empty() && !std::freopen(output.c_str(), "w", stdout))
        throw std::runtime_error("cannot open " + output);
    auto seeds = get_rands(simulations);
    std::sort(seeds.get(), seeds.get() + simulations);
    const int samples = simulations / devices;
    omp_set_dynamic(0);
#pragma omp parallel num_threads(devices)
    {
        if (omp_get_num_threads() != devices) {
            std::fprintf(stderr, "one OpenMP worker per device is required\n");
            std::abort();
        }
        const int id = omp_get_thread_num();
        cuchk(cudaSetDevice(id));
        auto *local_seeds = seeds.get() + id * samples;
        auto host = partition(graph, local_seeds, samples);
        graph_t device = host;
        device.xadj = devcpy(host.xadj, host.n + 1);
        device.adj = devcpy(host.adj, host.m);
        delete[] host.xadj;
        delete[] host.adj;
#pragma omp barrier
        superfuser_gpufx2<float>(device, k, samples, local_seeds, id, devices);
        cudaFree(device.xadj);
        cudaFree(device.adj);
    }
    delete[] graph.xadj;
    delete[] graph.adj;
    if (!cout) throw std::runtime_error("output write failed");
} catch (const std::exception &e) {
    cerr << "superfuser: " << e.what() << '\n';
    return 1;
}
