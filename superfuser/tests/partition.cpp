#include "../src/common.h"
#include <cassert>

int main() {
    // Both samples activate the first arc (boundary equality included).
    size_t offsets[] = {0, 1, 2, 2};
    edge_t edges[] = {{1, 1}, {0, 0}};
    graph_t graph{offsets, 3, 2, edges};
    const int hash = static_cast<int>(edge_hash(0, 1));
    const int seeds[] = {hash ^ 1, hash};
    for (int samples : {1, 2}) {
        auto part = partition(graph, seeds, samples);
        const size_t expected = 1;
        assert(part.n == 3 && part.m == expected);
        assert(part.xadj[0] == 0);
        for (size_t i = 1; i <= part.n; ++i) assert(part.xadj[i] == expected);
        assert(part.adj[0].v == 1 && part.adj[0].w == 1);
        delete[] part.adj;
        delete[] part.xadj;
    }
    cout << "SuperFuseR host partition checks passed\n";
}
