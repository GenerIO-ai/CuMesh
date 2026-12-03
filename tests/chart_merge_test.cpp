// Standalone host coverage for the exact helper used by the CUDA cost kernel.
#include "../src/chart_merge.h"
#include <cmath>
#include <stdexcept>

static void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

static void close(float actual, float expected) {
    require(std::abs(actual-expected) < 1e-6f,"Unexpected chart merge multiplier");
}

int main() {
    using cumesh::chart_merge_cost_multiplier;
    close(chart_merge_cost_multiplier(1,1024,64,0.5f),0.5f);
    close(chart_merge_cost_multiplier(16,1024,64,0.5f),13.0f/21.0f);
    close(chart_merge_cost_multiplier(32,1024,64,0.5f),47.0f/63.0f);
    close(chart_merge_cost_multiplier(64,1024,64,0.5f),1.0f);
    close(chart_merge_cost_multiplier(100,1024,64,0.5f),1.0f);
    close(chart_merge_cost_multiplier(1,1024,64,1.0f),0.0f);
    close(chart_merge_cost_multiplier(2,1024,64,1.0f),1.0f/63.0f);
    close(chart_merge_cost_multiplier(1,1024,2,0.5f),0.5f);
    close(chart_merge_cost_multiplier(2,1024,2,0.5f),1.0f);
    float previous = 0.0f;
    for (int count = 1; count <= 128; ++count) {
        close(chart_merge_cost_multiplier(count,1024,64,0.0f),1.0f);
        float multiplier = chart_merge_cost_multiplier(count,1024,64,0.5f);
        close(multiplier,chart_merge_cost_multiplier(1024,count,64,0.5f));
        require(multiplier >= previous && multiplier >= 0.0f && multiplier <= 1.0f,
                "The discount must fade monotonically without negative costs");
        previous = multiplier;
    }
}
