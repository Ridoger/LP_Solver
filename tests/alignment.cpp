#include <cmath>
#include <stdexcept>
#include <vector>

#include "lpsolver/dual_simplex.h"
#include "lpsolver/lp_factor.h"

namespace {

using lpsolver::CscMatrix;
using lpsolver::DualSimplexEngine;
using lpsolver::Index;
using lpsolver::IndexedVector;
using lpsolver::IndexedVectorPool;
using lpsolver::LpFactor;
using lpsolver::LpModel;
using lpsolver::Solution;
using lpsolver::SolveStatus;
using lpsolver::Triplet;

constexpr double kTolerance = 1e-9;

void expect(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void expect_near(double lhs, double rhs, const char* message) {
    if (std::fabs(lhs - rhs) > kTolerance) {
        throw std::runtime_error(message);
    }
}

void test_lp_factor_uses_pool_workspaces() {
    const CscMatrix matrix = CscMatrix::from_triplets(
        2,
        2,
        std::vector<Triplet>{
            {0, 0, 2.0},
            {1, 1, -3.0},
        });

    IndexedVectorPool pool(2, 6);
    LpFactor factor({}, &pool);
    expect(factor.refactorize(matrix, std::vector<Index>{0, 1}),
           "LpFactor failed to factorize a diagonal basis");

    IndexedVector rhs(2);
    rhs.set(0, 4.0);
    rhs.set(1, 9.0);
    factor.ftran(rhs);

    expect_near(rhs.value(0), 2.0, "Unexpected FTRAN value at row 0");
    expect_near(rhs.value(1), -3.0, "Unexpected FTRAN value at row 1");

    for (std::size_t slot = 0; slot < 3; ++slot) {
        expect(
            pool.acquire(slot).indices.size() == 2,
            "LpFactor workspace escaped the fixed-size IndexedVector pool");
    }
}

void test_dual_simplex_crash_basis_without_singletons() {
    const CscMatrix matrix = CscMatrix::from_triplets(
        2,
        3,
        std::vector<Triplet>{
            {0, 0, 1.0}, {1, 0, 1.0},
            {0, 1, 1.0}, {1, 1, 2.0},
            {0, 2, 2.0}, {1, 2, 1.0},
        });
    const LpModel model(matrix, std::vector<double>{2.0, 3.0}, std::vector<double>{0.0, 0.0, 0.0});

    IndexedVectorPool pool(2, 8);
    DualSimplexEngine engine(model, {}, &pool);
    const Solution solution = engine.solve();

    expect(solution.status == SolveStatus::kOptimal,
           "DualSimplexEngine failed on a structurally full-rank crash basis");
    expect_near(solution.objective_value, 0.0, "Unexpected objective value");

    const std::vector<double> activity = matrix.multiply_dense(solution.primal);
    expect_near(activity[0], 2.0, "Row 0 activity mismatch");
    expect_near(activity[1], 3.0, "Row 1 activity mismatch");
}

}  // namespace

int main() {
    test_lp_factor_uses_pool_workspaces();
    test_dual_simplex_crash_basis_without_singletons();
    return 0;
}
