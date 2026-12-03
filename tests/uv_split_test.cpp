// Standalone CPU regression coverage for the connected UV partitioner.
// Compile separately with C++17; no CUDA or Python runtime is needed.
#include "../third_party/xatlas/safe_uv.h"
#include <stdexcept>

using namespace cumesh_xatlas::safeuv;

static void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

static UvFaceGraph makeGraph(uint32_t count, const std::vector<std::pair<uint32_t,uint32_t>> &edges) {
    UvFaceGraph graph;
    graph.offsets.assign(size_t(count)+1,0);
    for (auto edge : edges) { ++graph.offsets[edge.first+1]; ++graph.offsets[edge.second+1]; }
    for (size_t i = 1; i < graph.offsets.size(); ++i) graph.offsets[i] += graph.offsets[i-1];
    auto cursor = graph.offsets;
    graph.neighbors.resize(edges.size()*2);
    graph.lengths.assign(edges.size()*2,1.0);
    for (auto edge : edges) {
        graph.neighbors[cursor[edge.first]++] = edge.second;
        graph.neighbors[cursor[edge.second]++] = edge.first;
    }
    return graph;
}

static void checkPartition(const UvFaceGraph &graph, const std::vector<std::pair<uint32_t,uint32_t>> &pairs,
                           const OverlapFix &result) {
    const auto count = uint32_t(graph.offsets.size()-1);
    require(result.groups.size() == count,"A source face was lost");
    for (auto pair : pairs) require(result.groups[pair.first] != result.groups[pair.second],"Overlap inside a patch");
    for (uint32_t group = 0; group < result.chartCount; ++group) {
        uint32_t seed = count, expected = 0;
        for (uint32_t f = 0; f < count; ++f) {
            require(result.groups[f] >= 0 && uint32_t(result.groups[f]) < result.chartCount,"Invalid patch ID");
            if (uint32_t(result.groups[f]) == group) { seed = f; ++expected; }
        }
        require(expected > 0,"Empty output patch");
        std::vector<uint8_t> seen(count,0);
        std::vector<uint32_t> queue{seed}; seen[seed] = 1;
        for (size_t i = 0; i < queue.size(); ++i) {
            uint32_t f = queue[i];
            for (uint32_t j = graph.offsets[f]; j < graph.offsets[f+1]; ++j) {
                uint32_t n = graph.neighbors[j];
                if (!seen[n] && uint32_t(result.groups[n]) == group) { seen[n] = 1; queue.push_back(n); }
            }
        }
        require(queue.size() == expected,"Disconnected output patch");
    }
}

int main() {
    // Patches seeded at 0 and 1 grow along their branches. Face 2 conflicts
    // with an interior donor face, so it becomes a late singleton. Leaves 8
    // and 7 can be donated to it without cutting the donor's remaining chain.
    auto graph = makeGraph(11,{{0,1},{0,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,2},{1,9},{9,10}});
    std::vector<std::pair<uint32_t,uint32_t>> conflicts{
        {0,1},{0,2},{0,9},{0,10},{1,3},{1,4},{1,5},{1,6},{1,7}
    };
    OverlapFix balanced;
    ConnectedUvPatches(graph,11,conflicts,3).run(balanced);
    checkPartition(graph,conflicts,balanced);
    require(balanced.chartCount == 3,"Unexpected patch count");
    // The last-connector guard may grow this patch before boundary donation.
    require(balanced.transferredFaces <= 2,"Too many boundary transfers");
    require(balanced.outputUndersized == 0,"A repairable undersized patch remains");

    // Donation must stop if the available leaf overlaps the receiving patch.
    conflicts.push_back({7,2}); conflicts.push_back({8,2});
    OverlapFix constrained;
    ConnectedUvPatches(graph,11,conflicts,3).run(constrained);
    checkPartition(graph,conflicts,constrained);
    require(constrained.transferredFaces == 0,"An overlapping boundary move was accepted");
    require(constrained.outputUndersized == 1,"Unavoidable small patch was not reported");

    // The dense-overlap safeguard must allocate every returned face label.
    OverlapFix limited;
    ConnectedUvPatches(graph,11,conflicts,3).run(limited,true);
    checkPartition(graph,conflicts,limited);
    require(limited.chartCount == 11 && limited.outputUndersized == 11,"Invalid dense safeguard output");

    auto separate = makeGraph(5,{{0,1},{1,2},{3,4}});
    OverlapFix disconnected;
    ConnectedUvPatches(separate,5,{},3).run(disconnected);
    checkPartition(separate,{},disconnected);
    require(disconnected.inputIslands == 2 && disconnected.chartCount == 2,"Surface components were joined");
    require(disconnected.inputUndersized == 1 && disconnected.outputUndersized == 1,"Wrong component size counts");

    // Consuming 2 into the patch at 0 would strand 3, whose only compatible
    // edge neighbor is 2 and which conflicts with 0. Reserve that connector.
    auto connectors = makeGraph(5,{{0,1},{0,2},{2,3},{1,4}});
    std::vector<std::pair<uint32_t,uint32_t>> blocked{{0,1},{0,3},{0,4},{1,2}};
    OverlapFix reserved;
    ConnectedUvPatches(connectors,5,blocked,2).run(reserved);
    checkPartition(connectors,blocked,reserved);
    require(reserved.groups[2] == reserved.groups[3],"The last compatible connector was consumed");
}
