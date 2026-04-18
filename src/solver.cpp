#include "lpsolver/solver.h"

#include <utility>

namespace lpsolver {

LpSolver::LpSolver(SolverOptions options)
    : presolver_(std::move(options)) {}

Solution LpSolver::solve(const LpModel& model) const {
    return presolver_.solve(model);
}

}  // namespace lpsolver
