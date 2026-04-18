#pragma once

#include <memory>

#include "lpsolver/lp_data.h"
#include "lpsolver/lp_factor.h"
#include "lpsolver/types.h"

namespace lpsolver {

class DualSimplexEngine {
public:
    explicit DualSimplexEngine(
        const LpModel& model,
        SolverOptions options = {},
        IndexedVectorPool* shared_pool = nullptr);
    ~DualSimplexEngine();

    DualSimplexEngine(const DualSimplexEngine&) = delete;
    DualSimplexEngine& operator=(const DualSimplexEngine&) = delete;
    DualSimplexEngine(DualSimplexEngine&&) noexcept;
    DualSimplexEngine& operator=(DualSimplexEngine&&) noexcept;

    Solution solve();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lpsolver
