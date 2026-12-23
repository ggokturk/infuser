#include "sketch.h"
#include <cctype>
#include <cstdio>

int main(int argc, char **argv) try {
    int k = 50, simulations = 256;
    bool sorted = true, oracle = false;
    float eps = 0.3f, tr = 0.01f, trc = 0.02f;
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
        else if (option == "-s")
            sorted = std::stoi(next()) != 0;
        else if (option == "-e")
            eps = std::stof(next());
        else if (option == "-t")
            tr = std::stof(next());
        else if (option == "-c")
            trc = std::stof(next());
        else if (option == "-o")
            output = next();
        else if (option == "-M") {
            auto method = next();
            std::transform(method.begin(), method.end(), method.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            oracle = method == "oracle";
            if (!oracle && method != "hyperfuser")
                throw std::invalid_argument("unknown method " + method);
        } else if (option == "-h" || option == "--help") {
            cout << "Usage: hyperfuser [-K seeds] [-R simulations] [-M HyperFuseR|oracle] "
                    "[-s 0|1] [-e eps] [-t tr] [-c trc] [-o file] graph.txt\n";
            return 0;
        } else if (option[0] == '-' || !path.empty()) {
            throw std::invalid_argument("unexpected argument " + option);
        } else
            path = option;
    }
    if (simulations <= 0 || simulations > INT_MAX - 63)
        throw std::invalid_argument("R must be a positive value");
    simulations = (simulations + 63) / 64 * 64;
    auto g = read_txt(path);
    if (k <= 0 || (!oracle && size_t(k) > g.n)) throw std::invalid_argument("require 1 <= K <= n");
    if (!output.empty() && !std::freopen(output.c_str(), "w", stdout))
        throw std::runtime_error("cannot open " + output);
    cout << std::fixed << std::setprecision(2);
    if (oracle) {
        auto visited = get_aligned<char>(g.n * simulations / 8);
        auto seeds = get_rands(simulations);
        double score = 0;
        for (unsigned v; std::cin >> v;) {
            if (v >= g.n) throw std::invalid_argument("seed outside graph");
            score = run_ic_vertpar(g, v, simulations, seeds.get(), visited.get());
        }
        cout << score << endl;
    } else {
        hyperfuser(g, k, simulations, eps, tr, trc, sorted);
    }
    delete[] g.adj;
    delete[] g.xadj;
    if (!cout) throw std::runtime_error("output write failed");
} catch (const std::exception &e) {
    cerr << "hyperfuser: " << e.what() << '\n';
    return 1;
}
