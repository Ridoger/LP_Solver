#pragma once

#include <functional>
#include <memory>

#include "lpsolver/dual_simplex.h"
#include "lpsolver/lp_data.h"
#include "lpsolver/types.h"

namespace lpsolver {

using CoreSolveFn = std::function<Solution(const LpModel&)>;

class Presolver {
public:
    explicit Presolver(SolverOptions options = {}, CoreSolveFn core_solver = {});
    ~Presolver();

    Presolver(const Presolver&) = delete;
    Presolver& operator=(const Presolver&) = delete;
    Presolver(Presolver&&) noexcept;
    Presolver& operator=(Presolver&&) noexcept;

    Solution solve(const LpModel& model) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lpsolver
