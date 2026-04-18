#pragma once

#include <cstddef>
#include <vector>

namespace lpsolver {

using Index = int;

enum class SolveStatus {
    kOptimal,
    kInfeasible,
    kUnbounded,
    kIterationLimit,
    kError,
};

struct SolverOptions {
    double primal_feasibility_tolerance = 1e-7;
    double dual_feasibility_tolerance = 1e-7;
    double big_m_scale = 1000.0;
    std::size_t eta_refactor_frequency = 100;
    double eta_density_threshold = 0.25;
    double refactorization_error_tolerance = 1e-9;
    std::size_t max_iterations = 1000;
};

struct Solution {
    SolveStatus status = SolveStatus::kError;
    std::vector<double> primal;
    std::vector<double> dual;
    std::vector<double> reduced_costs;
    double objective_value = 0.0;
};

}  // namespace lpsolver
