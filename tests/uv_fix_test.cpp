// Standalone C++17 coverage; source only until explicitly compiled by the user.
#include "../third_party/xatlas/safe_uv.h"
#include <stdexcept>

using namespace cumesh_xatlas::safeuv;

static void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

static void check(const std::vector<float> &uv, const std::vector<int32_t> &faces,
                  const OverlapFix &fix, const int64_t *ids = nullptr) {
    uint32_t count = uint32_t(faces.size()/3), vertices = uint32_t(uv.size()/2);
    require(fix.valid && fix.groups.size() == count,"Invalid result or lost source faces");
    auto graph = uvFaceGraph(uv.data(),faces.data(),vertices,count,ids);
    for (uint32_t group = 0; group < fix.chartCount; ++group) {
        std::vector<int32_t> selected;
        std::vector<uint32_t> queue;
        for (uint32_t f = 0; f < count; ++f) {
            require(fix.groups[f] >= 0 && uint32_t(fix.groups[f]) < fix.chartCount,"Invalid group ID");
            if (uint32_t(fix.groups[f]) == group) {
                selected.insert(selected.end(),faces.begin()+3*size_t(f),faces.begin()+3*size_t(f)+3);
                if (queue.empty()) queue.push_back(f);
            }
        }
        require(!queue.empty(),"Empty patch");
        Validator validator(uv.data(),selected.data());
        require(validator.run(vertices,uint32_t(selected.size()/3)).issue == 0,"Invalid UV patch");
        std::vector<uint8_t> seen(count,0); seen[queue[0]] = 1;
        for (size_t i = 0; i < queue.size(); ++i)
            for (uint32_t j = graph.offsets[queue[i]]; j < graph.offsets[queue[i]+1]; ++j) {
                uint32_t n = graph.neighbors[j];
                if (!seen[n] && uint32_t(fix.groups[n]) == group) { seen[n] = 1; queue.push_back(n); }
            }
        require(queue.size() == selected.size()/3,"Disconnected patch");
    }
}

int main() {
    const std::vector<int32_t> faces{0,1,2, 1,0,3};
    const std::vector<float> folded{0,0, 1,0, 0,1, 0,2};
    {
        auto uv = folded;
        auto fix = fixOverlappingUvFaces(uv.data(),faces.data(),4,2,nullptr,2);
        check(uv,faces,fix);
        require(fix.chartCount == 1 && fix.remainingPairs == 0,"A free apex was split instead of unfolded");
        require(fix.movedVariables == 1 && fix.repairedTriangles == 2,"Wrong repair counters");
        require(uv[4] == 0 && uv[5] == -1,"Full reflection was not tried first");
        require(uv[0] == 0 && uv[1] == 0 && uv[2] == 1 && uv[3] == 0,"Anchor edge moved");
    }
    {
        // Full reflection hits an obstruction; the shortened reflection fits.
        std::vector<float> uv{0,0, 1,0, 0,1, 0,2, -0.25f,-1.25f, 0.25f,-1.25f, 0,-0.75f};
        const std::vector<int32_t> obstructed{0,1,2, 1,0,3, 4,5,6};
        auto fix = fixOverlappingUvFaces(uv.data(),obstructed.data(),7,3,nullptr,2);
        check(uv,obstructed,fix);
        require(fix.remainingPairs == 0 && fix.movedVariables == 1,"Shortened reflection did not repair the fold");
        require(fix.repairAttempts == 2 && uv[5] == -0.5f,"Shortened reflection was not checked after rejection");
    }
    {
        // The second fold's full reflection would collide with the first edit.
        // Its shorter trial fits: queries must see the committed BVH refit.
        std::vector<float> uv{0,0, 1,0, 0,1, 0,2, 0,-2, 1,-2, 0,-4, 0,-5};
        std::vector<int32_t> twoFolds{0,1,2, 1,0,3, 4,5,6, 5,4,7};
        for (int i = 0; i < 6; ++i) {
            int32_t v = int32_t(uv.size()/2); float x = 10.0f*(i+1);
            uv.insert(uv.end(),{x,0,x+1,0,x,1});
            twoFolds.insert(twoFolds.end(),{v,v+1,v+2});
        }
        auto fix = fixOverlappingUvFaces(uv.data(),twoFolds.data(),uint32_t(uv.size()/2),10);
        check(uv,twoFolds,fix);
        require(fix.remainingPairs == 0 && fix.movedVariables == 2,"Consecutive repairs failed");
        require(uv[5] == -1 && uv[13] == -1,"A query missed the previous committed vertex move");
    }
    {
        // Both overlapping triangles' apex variables have a second incident
        // face, stored under different corner indices. Every alias must move.
        std::vector<float> uv{0,0, 1,0, 0,1, 1,0, 0,0, 0,2,
                              0,1, -1,1, -1,2, 0,2, -1,3, -1,4};
        const std::vector<int32_t> fanFaces{0,1,2, 3,4,5, 6,7,8, 9,10,11};
        const std::vector<int64_t> ids{0,1,2,1,0,3,2,4,5,3,6,7};
        auto fix = fixOverlappingUvFaces(uv.data(),fanFaces.data(),12,4,ids.data(),2);
        check(uv,fanFaces,fix,ids.data());
        require(fix.remainingPairs == 0 && fix.movedVariables == 1,"Shared-fan repair failed");
        require(uv[4] == uv[12] && uv[5] == uv[13] && uv[5] == -1,"A shared UV variable tore apart");
    }
    {
        // A disconnected, distant face obstructs BOTH reflected altitudes.
        // A local-only collision check would incorrectly accept the edit.
        std::vector<float> uv{0,0, 1,0, 0,1, 0,2, -10,-0.001f, 10,-0.001f, 0,-10};
        const auto original = uv;
        const std::vector<int32_t> obstructed{0,1,2, 1,0,3, 4,5,6};
        auto fix = fixOverlappingUvFaces(uv.data(),obstructed.data(),7,3,nullptr,2);
        check(uv,obstructed,fix);
        require(fix.chartCount == 3 && fix.remainingPairs == 1,"Obstruction was missed");
        require(fix.repairAttempts > 0 && fix.movedVariables == 0,"Unsafe trial was accepted");
        require(uv == original,"Rejected trial did not restore UV coordinates");
    }
    for (uint64_t budget : {uint64_t(0),uint64_t(1)}) {
        auto uv = folded;
        Validator validator(uv.data(),faces.data());
        Validation validation;
        uint64_t candidates = 0;
        std::vector<std::pair<uint32_t,uint32_t>> pairs;
        require(validator.collectOverlaps(4,2,pairs,candidates,100,validation),"Fixture detection failed");
        auto variables = uvVariables(uv.data(),4,nullptr);
        auto graph = uvFaceGraph(uv.data(),faces.data(),4,2,nullptr,&variables);
        OverlapFix fix;
        LocalUvUntangler repair(uv.data(),faces.data(),variables,graph,validator,pairs,2,fix);
        auto remaining = repair.run(budget);
        require(remaining == pairs && uv == folded,"Incomplete query committed a trial");
        require(fix.budgetSkips > 0 && fix.movedVariables == 0,"Budget exhaustion not reported");
        require(fix.repairWork <= budget,"Repair exceeded its work limit");
    }
    {
        // A variable with 13 incident faces is outside the local-edit budget.
        // Remaining identical faces must be separated, with no fatal failure.
        std::vector<float> uv{0,0, 1,0, 0,1};
        const auto original = uv;
        std::vector<int32_t> duplicateFaces;
        for (int i = 0; i < 13; ++i) duplicateFaces.insert(duplicateFaces.end(),{0,1,2});
        auto fix = fixOverlappingUvFaces(uv.data(),duplicateFaces.data(),3,13,nullptr,3);
        check(uv,duplicateFaces,fix);
        require(fix.fanSkips > 0 && fix.movedVariables == 0 && uv == original,"Fan limit was bypassed");
        require(fix.chartCount == 13 && fix.blockedSingletons == 13,"Unavoidable singleton count is wrong");
    }
    {
        // Re-running an already fixed chart is a no-op.
        auto uv = folded;
        fixOverlappingUvFaces(uv.data(),faces.data(),4,2);
        const auto original = uv;
        auto fix = fixOverlappingUvFaces(uv.data(),faces.data(),4,2);
        check(uv,faces,fix);
        require(fix.overlapPairs == 0 && fix.repairAttempts == 0 && uv == original,"Valid chart changed");
    }
}
