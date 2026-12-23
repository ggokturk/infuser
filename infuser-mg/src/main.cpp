#include "infusermg.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

static size_t number(const std::string &arg) {
    size_t value;
    auto end = arg.data() + arg.size();
    auto result = std::from_chars(arg.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("invalid number: " + arg);
    return value;
}

int main(int argc, char **argv) try {
    size_t k = 50, simulations = 256;
    bool sorted = true;
    std::string path, output;
    for (int i = 1; i < argc; ++i) {
        std::string option = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + option);
            return argv[i];
        };
        if (option == "-K")
            k = number(next());
        else if (option == "-R")
            simulations = number(next());
        else if (option == "-s")
            sorted = number(next()) != 0;
        else if (option == "-o")
            output = next();
        else if (option == "-M") {
            auto method = next();
            std::transform(method.begin(), method.end(), method.begin(),
                           [](unsigned char c) { return std::tolower(c); });
            if (method != "infuser" && method != "infuser-mg")
                throw std::invalid_argument("unknown method " + method);
        } else if (option == "--help" || option == "-h") {
            std::cout << "Usage: infuser-mg [-K seeds] [-R simulations] [-s 0|1] [-o file] graph.txt\n";
            return 0;
        } else if (option[0] == '-' || !path.empty()) {
            throw std::invalid_argument("unexpected argument " + option);
        } else
            path = option;
    }
    if (path.empty()) throw std::invalid_argument("missing graph file (see --help)");
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    auto g = mg::read_graph(in);
    std::ofstream file;
    if (!output.empty()) {
        file.open(output);
        if (!file) throw std::runtime_error("cannot open " + output);
    }
    mg::infusermg(g, k, simulations, sorted, output.empty() ? std::cout : file);
    if (file.is_open()) file.close();
    if (!file || !std::cout) throw std::runtime_error("output write failed");
} catch (const std::exception &e) {
    std::cerr << "infuser-mg: " << e.what() << '\n';
    return 1;
}
