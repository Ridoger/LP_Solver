#pragma once

#include "lpsolver/presolver.h"

namespace lpsolver {

class LpSolver {
public:
    explicit LpSolver(SolverOptions options = {});
    ~LpSolver() = default;

    LpSolver(const LpSolver&) = delete;
    LpSolver& operator=(const LpSolver&) = delete;
    LpSolver(LpSolver&&) noexcept = default;
    LpSolver& operator=(LpSolver&&) noexcept = default;

    Solution solve(const LpModel& model) const;

private:
    Presolver presolver_;
};

}  // namespace lpsolver
