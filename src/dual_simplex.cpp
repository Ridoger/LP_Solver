#include "lpsolver/dual_simplex.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lpsolver {

namespace {

constexpr std::size_t kRequiredPoolSlots = 8;
constexpr std::size_t kSimplexStateSlot = 3;
constexpr std::size_t kSimplexPivotSlot = 4;
constexpr std::size_t kSimplexAuxSlot = 5;

double square(const double value) {
    return value * value;
}

double indexed_value(const IndexedVector& vector, const Index index) {
    if (index < 0) {
        return 0.0;
    }
    const auto offset = static_cast<std::size_t>(index);
    return offset < vector.elements.size() ? vector.elements[offset] : 0.0;
}

void prepare_workspace(IndexedVector* vector, Index dimension) {
    if (vector == nullptr) {
        return;
    }
    if (vector->dimension() != dimension) {
        vector->reset(dimension);
        return;
    }
    vector->clear();
}

void dense_to_indexed(
    const std::vector<double>& values,
    IndexedVector* vector,
    const double tolerance = 0.0) {
    if (vector == nullptr) {
        return;
    }
    prepare_workspace(vector, static_cast<Index>(values.size()));
    for (Index index = 0; index < static_cast<Index>(values.size()); ++index) {
        if (std::fabs(values[static_cast<std::size_t>(index)]) > tolerance) {
            vector->set(index, values[static_cast<std::size_t>(index)]);
        }
    }
}

void unit_indexed(const Index dimension, const Index index, IndexedVector* vector) {
    if (vector == nullptr) {
        return;
    }
    prepare_workspace(vector, dimension);
    if (index >= 0 && index < dimension) {
        vector->set(index, 1.0);
    }
}

void column_to_indexed(
    const CscMatrix& matrix,
    const Index column,
    IndexedVector* vector) {
    if (vector == nullptr) {
        return;
    }
    prepare_workspace(vector, matrix.num_rows);
    const ColumnView view = matrix.column(column);
    for (Index entry = 0; entry < view.nnz; ++entry) {
        vector->set(view.rows[entry], view.values[entry]);
    }
}

double sparse_dot(const std::vector<double>& dense, const ColumnView column) {
    double value = 0.0;
    for (Index entry = 0; entry < column.nnz; ++entry) {
        value += dense[static_cast<std::size_t>(column.rows[entry])] *
                 column.values[entry];
    }
    return value;
}

double dense_dot(const std::vector<double>& lhs, const std::vector<double>& rhs) {
    double value = 0.0;
    const std::size_t size = std::min(lhs.size(), rhs.size());
    for (std::size_t index = 0; index < size; ++index) {
        value += lhs[index] * rhs[index];
    }
    return value;
}

std::vector<double> transpose_multiply(
    const CscMatrix& matrix,
    const std::vector<double>& dual_values) {
    std::vector<double> result(static_cast<std::size_t>(matrix.num_cols), 0.0);
    for (Index column = 0; column < matrix.num_cols; ++column) {
        result[static_cast<std::size_t>(column)] =
            sparse_dot(dual_values, matrix.column(column));
    }
    return result;
}

bool is_zero_column(const ColumnView column) {
    return column.nnz == 0;
}

std::vector<Triplet> matrix_triplets(const CscMatrix& matrix) {
    std::vector<Triplet> triplets;
    triplets.reserve(static_cast<std::size_t>(matrix.nnz()));
    for (Index column = 0; column < matrix.num_cols; ++column) {
        const ColumnView view = matrix.column(column);
        for (Index entry = 0; entry < view.nnz; ++entry) {
            triplets.push_back({view.rows[entry], column, view.values[entry]});
        }
    }
    return triplets;
}

struct ActiveProblem {
    CscMatrix matrix;
    std::vector<double> rhs;
    std::vector<double> objective;
    Index original_rows = 0;
    Index original_cols = 0;
    Index artificial_row = -1;
    Index artificial_col = -1;

    Index num_rows() const { return matrix.num_rows; }
    Index num_cols() const { return matrix.num_cols; }
    bool augmented() const { return artificial_row >= 0 && artificial_col >= 0; }
};

ActiveProblem make_original_active_problem(const LpModel& model) {
    return {
        model.matrix(),
        model.rhs(),
        model.objective(),
        model.num_rows(),
        model.num_cols(),
        -1,
        -1,
    };
}

bool is_singleton_column(const ColumnView column, Index* row) {
    if (column.nnz != 1 || column.values[0] == 0.0) {
        return false;
    }
    if (row != nullptr) {
        *row = column.rows[0];
    }
    return true;
}

bool try_match_row(
    const CscMatrix& by_row,
    Index row,
    std::vector<char>* visited_columns,
    std::vector<Index>* row_match,
    std::vector<Index>* column_match) {
    const ColumnView row_view = by_row.column(row);
    for (Index entry = 0; entry < row_view.nnz; ++entry) {
        const Index column = row_view.rows[entry];
        if ((*visited_columns)[static_cast<std::size_t>(column)] != 0) {
            continue;
        }
        (*visited_columns)[static_cast<std::size_t>(column)] = 1;

        const Index matched_row =
            (*column_match)[static_cast<std::size_t>(column)];
        if (matched_row < 0 ||
            try_match_row(
                by_row,
                matched_row,
                visited_columns,
                row_match,
                column_match)) {
            (*row_match)[static_cast<std::size_t>(row)] = column;
            (*column_match)[static_cast<std::size_t>(column)] = row;
            return true;
        }
    }
    return false;
}

std::optional<std::vector<Index>> choose_initial_basis(const ActiveProblem& active) {
    if (active.num_rows() == 0) {
        return std::vector<Index>{};
    }
    if (active.num_rows() > active.num_cols()) {
        return std::nullopt;
    }

    std::vector<Index> row_match(
        static_cast<std::size_t>(active.num_rows()),
        -1);
    std::vector<Index> column_match(
        static_cast<std::size_t>(active.num_cols()),
        -1);

    for (Index column = 0; column < active.num_cols(); ++column) {
        Index row = -1;
        if (!is_singleton_column(active.matrix.column(column), &row)) {
            continue;
        }
        if (row < 0 || row >= active.num_rows()) {
            continue;
        }
        if (row_match[static_cast<std::size_t>(row)] >= 0) {
            continue;
        }
        row_match[static_cast<std::size_t>(row)] = column;
        column_match[static_cast<std::size_t>(column)] = row;
    }

    const CscMatrix by_row = active.matrix.transpose();
    for (Index row = 0; row < active.num_rows(); ++row) {
        if (row_match[static_cast<std::size_t>(row)] >= 0) {
            continue;
        }

        std::vector<char> visited_columns(
            static_cast<std::size_t>(active.num_cols()),
            0);
        if (!try_match_row(
                by_row,
                row,
                &visited_columns,
                &row_match,
                &column_match)) {
            return std::nullopt;
        }
    }

    return row_match;
}

struct SimplexState {
    SimplexState() = default;
    explicit SimplexState(const ActiveProblem& active) {
        resize_for(active);
    }

    void resize_for(const ActiveProblem& active) {
        basis.clear();
        basis_row_of_var.assign(static_cast<std::size_t>(active.num_cols()), -1);
        basic_values.assign(static_cast<std::size_t>(active.num_rows()), 0.0);
        dual_values.assign(static_cast<std::size_t>(active.num_rows()), 0.0);
        reduced_costs.assign(static_cast<std::size_t>(active.num_cols()), 0.0);
        row_weights.assign(static_cast<std::size_t>(active.num_rows()), 1.0);
    }

    std::vector<Index> basis;
    std::vector<Index> basis_row_of_var;
    std::vector<double> basic_values;
    std::vector<double> dual_values;
    std::vector<double> reduced_costs;
    std::vector<double> row_weights;
};

void rebuild_basis_map(SimplexState* state) {
    std::fill(state->basis_row_of_var.begin(), state->basis_row_of_var.end(), -1);
    for (Index row = 0; row < static_cast<Index>(state->basis.size()); ++row) {
        state->basis_row_of_var[static_cast<std::size_t>(
            state->basis[static_cast<std::size_t>(row)])] = row;
    }
}

class PricingManager {
public:
    explicit PricingManager(SolverOptions options) : options_(options) {}

    bool primal_feasible(const SimplexState& state) const {
        for (const double value : state.basic_values) {
            if (value < -options_.primal_feasibility_tolerance) {
                return false;
            }
        }
        return true;
    }

    bool dual_feasible(const ActiveProblem& active, const SimplexState& state) const {
        for (Index column = 0; column < active.num_cols(); ++column) {
            if (state.basis_row_of_var[static_cast<std::size_t>(column)] >= 0) {
                continue;
            }
            if (state.reduced_costs[static_cast<std::size_t>(column)] <
                -options_.dual_feasibility_tolerance) {
                return false;
            }
        }
        return true;
    }

    Index choose_leaving_row(const ActiveProblem& active, const SimplexState& state) const {
        Index best_row = -1;
        double best_score = -1.0;
        for (Index row = 0; row < active.num_rows(); ++row) {
            const double value = state.basic_values[static_cast<std::size_t>(row)];
            if (value >= -options_.primal_feasibility_tolerance) {
                continue;
            }
            const double weight = std::max(
                1.0,
                state.row_weights[static_cast<std::size_t>(row)]);
            const double score = square(value) / weight;
            if (best_row < 0 || score > best_score) {
                best_row = row;
                best_score = score;
            }
        }
        return best_row;
    }

    std::vector<double> compute_pivot_row(
        const ActiveProblem& active,
        const SimplexState& state,
        const IndexedVector& btran_row) const {
        std::vector<double> pivot_row(static_cast<std::size_t>(active.num_cols()), 0.0);
        for (Index column = 0; column < active.num_cols(); ++column) {
            if (state.basis_row_of_var[static_cast<std::size_t>(column)] >= 0) {
                continue;
            }
            pivot_row[static_cast<std::size_t>(column)] =
                sparse_dot(btran_row.elements, active.matrix.column(column));
        }
        return pivot_row;
    }

    Index choose_entering_column(
        const ActiveProblem& active,
        const SimplexState& state,
        const std::vector<double>& pivot_row) const {
        double step_limit = std::numeric_limits<double>::infinity();
        for (Index column = 0; column < active.num_cols(); ++column) {
            if (state.basis_row_of_var[static_cast<std::size_t>(column)] >= 0) {
                continue;
            }
            const double alpha = pivot_row[static_cast<std::size_t>(column)];
            if (alpha >= 0.0) {
                continue;
            }
            step_limit = std::min(
                step_limit,
                (state.reduced_costs[static_cast<std::size_t>(column)] +
                 options_.dual_feasibility_tolerance) /
                    (-alpha));
        }
        if (!std::isfinite(step_limit)) {
            return -1;
        }

        Index best_column = -1;
        double best_pivot = -1.0;
        for (Index column = 0; column < active.num_cols(); ++column) {
            if (state.basis_row_of_var[static_cast<std::size_t>(column)] >= 0) {
                continue;
            }
            const double alpha = pivot_row[static_cast<std::size_t>(column)];
            if (alpha >= 0.0) {
                continue;
            }
            const double ratio =
                state.reduced_costs[static_cast<std::size_t>(column)] / (-alpha);
            if (ratio > step_limit) {
                continue;
            }
            const double pivot_magnitude = -alpha;
            if (best_column < 0 || pivot_magnitude > best_pivot) {
                best_column = column;
                best_pivot = pivot_magnitude;
            }
        }
        return best_column;
    }

    void reset_weights(
        const ActiveProblem& active,
        SimplexState* state,
        const LpFactor& factor,
        IndexedVector* workspace) const {
        for (Index row = 0; row < active.num_rows(); ++row) {
            unit_indexed(active.num_rows(), row, workspace);
            factor.btran(*workspace);
            state->row_weights[static_cast<std::size_t>(row)] =
                std::max(1.0, dense_dot(workspace->elements, workspace->elements));
        }
    }

    void update_weights(
        const ActiveProblem& active,
        SimplexState* state,
        const Index pivot_row,
        const IndexedVector& ftran_column,
        const IndexedVector& btran_row,
        const LpFactor& factor,
        IndexedVector* cross_terms) const {
        (void)active;
        const double pivot = indexed_value(ftran_column, pivot_row);
        if (std::fabs(pivot) <= options_.refactorization_error_tolerance) {
            reset_weights(active, state, factor, cross_terms);
            return;
        }

        dense_to_indexed(
            btran_row.elements,
            cross_terms,
            options_.refactorization_error_tolerance);
        factor.ftran(*cross_terms);

        const double old_pivot_weight =
            state->row_weights[static_cast<std::size_t>(pivot_row)];
        std::vector<double> updated = state->row_weights;
        updated[static_cast<std::size_t>(pivot_row)] = std::max(
            1.0,
            old_pivot_weight / (pivot * pivot));

        for (Index i = 0; i < ftran_column.nnz; ++i) {
            const Index row =
                ftran_column.indices[static_cast<std::size_t>(i)];
            if (row == pivot_row) {
                continue;
            }
            const double d_i = indexed_value(ftran_column, row);
            if (std::fabs(d_i) <= options_.refactorization_error_tolerance) {
                continue;
            }
            const double ratio = d_i / pivot;
            const double value =
                state->row_weights[static_cast<std::size_t>(row)] -
                2.0 * ratio * indexed_value(*cross_terms, row) +
                square(ratio) * old_pivot_weight;
            updated[static_cast<std::size_t>(row)] = std::max(1.0, value);
        }

        state->row_weights = std::move(updated);
    }

private:
    SolverOptions options_;
};

class PhaseOneManager {
public:
    PhaseOneManager(const LpModel& model, const SolverOptions& options)
        : model_(model), options_(options) {}

    bool build_augmented_state(
        const SimplexState& initial_state,
        ActiveProblem* active,
        SimplexState* augmented_state) const {
        const Index original_rows = model_.num_rows();
        const Index original_cols = model_.num_cols();
        const double big_m = std::max(1.0, model_.max_abs_objective()) *
                             std::max(1.0, options_.big_m_scale);

        // Add one artificial row/column pair that can absorb every currently
        // nonbasic column, then pivot it back out before real dual iterations.
        std::vector<Triplet> triplets = matrix_triplets(model_.matrix());
        triplets.reserve(
            triplets.size() +
            static_cast<std::size_t>(original_cols) + 1U);

        for (Index column = 0; column < original_cols; ++column) {
            if (initial_state.basis_row_of_var[static_cast<std::size_t>(column)] < 0) {
                triplets.push_back({original_rows, column, 1.0});
            }
        }
        triplets.push_back({original_rows, original_cols, 1.0});

        active->matrix = CscMatrix::from_triplets(
            original_rows + 1,
            original_cols + 1,
            triplets);
        active->rhs = model_.rhs();
        active->rhs.push_back(big_m);
        active->objective = model_.objective();
        active->objective.push_back(0.0);
        active->original_rows = original_rows;
        active->original_cols = original_cols;
        active->artificial_row = original_rows;
        active->artificial_col = original_cols;

        augmented_state->resize_for(*active);
        augmented_state->basis = initial_state.basis;
        augmented_state->basis.push_back(active->artificial_col);
        rebuild_basis_map(augmented_state);
        return true;
    }

    Index choose_forcing_entering(
        const ActiveProblem& active,
        const SimplexState& state) const {
        Index best_column = -1;
        double most_negative = 0.0;
        for (Index column = 0; column < active.original_cols; ++column) {
            if (state.basis_row_of_var[static_cast<std::size_t>(column)] >= 0) {
                continue;
            }
            const double reduced_cost =
                state.reduced_costs[static_cast<std::size_t>(column)];
            if (best_column < 0 || reduced_cost < most_negative) {
                best_column = column;
                most_negative = reduced_cost;
            }
        }
        return best_column;
    }

private:
    const LpModel& model_;
    SolverOptions options_;
};

Solution make_empty_solution(const LpModel& model, const SolveStatus status) {
    Solution solution;
    solution.status = status;
    solution.primal.assign(static_cast<std::size_t>(model.num_cols()), 0.0);
    solution.dual.assign(static_cast<std::size_t>(model.num_rows()), 0.0);
    solution.reduced_costs.assign(static_cast<std::size_t>(model.num_cols()), 0.0);
    return solution;
}

}  // namespace

class DualSimplexEngine::Impl {
public:
    Impl(const LpModel& model, SolverOptions options, IndexedVectorPool* shared_pool)
        : model_(model),
          options_(options),
          owned_pool_(model.num_rows(), kRequiredPoolSlots),
          shared_pool_(shared_pool),
          pricing_(options_),
          phase_one_(model_, options_) {
        bind_factor(model_.num_rows());
    }

    Solution solve() {
        try {
            return solve_impl();
        } catch (const std::exception&) {
            return make_empty_solution(model_, SolveStatus::kError);
        }
    }

private:
    void bind_factor(const Index dimension) {
        IndexedVectorPool* desired_pool = nullptr;
        if (shared_pool_ != nullptr &&
            shared_pool_->dimension() == dimension &&
            shared_pool_->size() >= kRequiredPoolSlots) {
            desired_pool = shared_pool_;
        } else {
            // Rebuild the owned pool when the active basis dimension changes so
            // the factor and simplex workspaces always share valid storage.
            owned_pool_.reset(dimension, kRequiredPoolSlots);
            desired_pool = &owned_pool_;
        }

        if (factor_ == nullptr || factor_pool_ != desired_pool) {
            factor_ = std::make_unique<LpFactor>(options_, desired_pool);
            factor_pool_ = desired_pool;
        }

        simplex_state_ = &desired_pool->acquire(kSimplexStateSlot);
        simplex_pivot_ = &desired_pool->acquire(kSimplexPivotSlot);
        simplex_aux_ = &desired_pool->acquire(kSimplexAuxSlot);
    }

    bool refactorize_active(
        const ActiveProblem& active,
        const std::vector<Index>& basis) {
        bind_factor(active.num_rows());
        return factor_->refactorize(active.matrix, basis);
    }

    bool refresh_state(
        const ActiveProblem& active,
        SimplexState* state) const {
        dense_to_indexed(
            active.rhs,
            simplex_state_,
            options_.refactorization_error_tolerance);
        factor_->ftran(*simplex_state_);
        state->basic_values = simplex_state_->elements;

        std::vector<double> basis_costs(static_cast<std::size_t>(active.num_rows()), 0.0);
        for (Index row = 0; row < active.num_rows(); ++row) {
            basis_costs[static_cast<std::size_t>(row)] =
                active.objective[static_cast<std::size_t>(
                    state->basis[static_cast<std::size_t>(row)])];
        }
        dense_to_indexed(
            basis_costs,
            simplex_pivot_,
            options_.refactorization_error_tolerance);
        factor_->btran(*simplex_pivot_);
        state->dual_values = simplex_pivot_->elements;

        const std::vector<double> transpose_product =
            transpose_multiply(active.matrix, state->dual_values);
        for (Index column = 0; column < active.num_cols(); ++column) {
            double reduced_cost =
                active.objective[static_cast<std::size_t>(column)] -
                transpose_product[static_cast<std::size_t>(column)];
            if (state->basis_row_of_var[static_cast<std::size_t>(column)] >= 0) {
                reduced_cost = 0.0;
            }
            state->reduced_costs[static_cast<std::size_t>(column)] = reduced_cost;
        }
        return true;
    }

    bool execute_phase_one(
        ActiveProblem* active,
        SimplexState* state) {
        ActiveProblem augmented;
        SimplexState augmented_state;
        if (!phase_one_.build_augmented_state(*state, &augmented, &augmented_state)) {
            return false;
        }

        if (!refactorize_active(augmented, augmented_state.basis)) {
            return false;
        }
        if (!refresh_state(augmented, &augmented_state)) {
            return false;
        }

        const Index entering_column =
            phase_one_.choose_forcing_entering(augmented, augmented_state);
        if (entering_column < 0) {
            return false;
        }

        column_to_indexed(augmented.matrix, entering_column, simplex_aux_);
        factor_->ftran(*simplex_aux_);
        const double pivot = indexed_value(*simplex_aux_, augmented.artificial_row);
        if (std::fabs(pivot) <= options_.refactorization_error_tolerance) {
            return false;
        }

        augmented_state.basis[static_cast<std::size_t>(augmented.artificial_row)] =
            entering_column;
        rebuild_basis_map(&augmented_state);

        if (!refactorize_active(augmented, augmented_state.basis)) {
            return false;
        }
        if (!refresh_state(augmented, &augmented_state)) {
            return false;
        }

        pricing_.reset_weights(
            augmented,
            &augmented_state,
            *factor_,
            simplex_state_);
        if (!pricing_.dual_feasible(augmented, augmented_state)) {
            return false;
        }

        *active = std::move(augmented);
        *state = std::move(augmented_state);
        return true;
    }

    Solution solve_impl() {
        Solution structural = handle_structural_edge_cases();
        if (structural.status != SolveStatus::kError) {
            return structural;
        }

        ActiveProblem active = make_original_active_problem(model_);
        const auto initial_basis = choose_initial_basis(active);
        if (!initial_basis.has_value()) {
            return make_empty_solution(model_, SolveStatus::kError);
        }

        SimplexState state(active);
        state.basis = *initial_basis;
        rebuild_basis_map(&state);

        if (!refactorize_active(active, state.basis)) {
            return make_empty_solution(model_, SolveStatus::kError);
        }
        if (!refresh_state(active, &state)) {
            return make_empty_solution(model_, SolveStatus::kError);
        }
        pricing_.reset_weights(active, &state, *factor_, simplex_state_);

        if (!pricing_.dual_feasible(active, state)) {
            if (!execute_phase_one(&active, &state)) {
                return make_empty_solution(model_, SolveStatus::kError);
            }
        }

        for (std::size_t iteration = 0; iteration < options_.max_iterations; ++iteration) {
            if (pricing_.primal_feasible(state)) {
                return build_solution(active, state, SolveStatus::kOptimal);
            }

            const Index leaving_row = pricing_.choose_leaving_row(active, state);
            if (leaving_row < 0) {
                return build_solution(active, state, SolveStatus::kOptimal);
            }

            unit_indexed(active.num_rows(), leaving_row, simplex_pivot_);
            factor_->btran(*simplex_pivot_);
            const std::vector<double> pivot_row =
                pricing_.compute_pivot_row(active, state, *simplex_pivot_);
            const Index entering_column =
                pricing_.choose_entering_column(active, state, pivot_row);
            if (entering_column < 0) {
                return build_solution(active, state, SolveStatus::kInfeasible);
            }

            column_to_indexed(active.matrix, entering_column, simplex_aux_);
            factor_->ftran(*simplex_aux_);
            const double pivot = indexed_value(*simplex_aux_, leaving_row);
            if (pivot >= 0.0 ||
                std::fabs(pivot) <= options_.refactorization_error_tolerance) {
                return make_empty_solution(model_, SolveStatus::kError);
            }

            pricing_.update_weights(
                active,
                &state,
                leaving_row,
                *simplex_aux_,
                *simplex_pivot_,
                *factor_,
                simplex_state_);

            const Index leaving_column =
                state.basis[static_cast<std::size_t>(leaving_row)];
            state.basis_row_of_var[static_cast<std::size_t>(leaving_column)] = -1;
            state.basis[static_cast<std::size_t>(leaving_row)] = entering_column;
            state.basis_row_of_var[static_cast<std::size_t>(entering_column)] =
                leaving_row;

            factor_->update_eta(leaving_row, *simplex_aux_);
            if (factor_->needs_refactor()) {
                if (!refactorize_active(active, state.basis)) {
                    return make_empty_solution(model_, SolveStatus::kError);
                }
                pricing_.reset_weights(active, &state, *factor_, simplex_state_);
            }

            if (!refresh_state(active, &state)) {
                return make_empty_solution(model_, SolveStatus::kError);
            }
        }

        return build_solution(active, state, SolveStatus::kIterationLimit);
    }

    Solution handle_structural_edge_cases() const {
        if (model_.num_rows() == 0) {
            Solution solution = make_empty_solution(model_, SolveStatus::kOptimal);
            solution.reduced_costs = model_.objective();
            for (double& value : solution.reduced_costs) {
                if (value < -options_.dual_feasibility_tolerance) {
                    solution.status = SolveStatus::kUnbounded;
                    return solution;
                }
            }
            return solution;
        }

        if (model_.num_cols() == 0) {
            Solution solution = make_empty_solution(model_, SolveStatus::kOptimal);
            for (const double rhs_value : model_.rhs()) {
                if (std::fabs(rhs_value) > options_.primal_feasibility_tolerance) {
                    solution.status = SolveStatus::kInfeasible;
                    return solution;
                }
            }
            return solution;
        }

        for (Index column = 0; column < model_.num_cols(); ++column) {
            if (is_zero_column(model_.matrix().column(column)) &&
                model_.objective()[static_cast<std::size_t>(column)] <
                    -options_.dual_feasibility_tolerance) {
                return make_empty_solution(model_, SolveStatus::kUnbounded);
            }
        }

        return make_empty_solution(model_, SolveStatus::kError);
    }

    Solution build_solution(
        const ActiveProblem& active,
        const SimplexState& state,
        const SolveStatus status) const {
        Solution solution = make_empty_solution(model_, status);

        for (Index row = 0; row < active.num_rows(); ++row) {
            const Index column = state.basis[static_cast<std::size_t>(row)];
            if (column < 0 || column >= active.original_cols) {
                continue;
            }
            double value = state.basic_values[static_cast<std::size_t>(row)];
            if (std::fabs(value) <= options_.primal_feasibility_tolerance) {
                value = 0.0;
            }
            solution.primal[static_cast<std::size_t>(column)] = value;
        }

        solution.dual.assign(
            state.dual_values.begin(),
            state.dual_values.begin() + static_cast<std::ptrdiff_t>(active.original_rows));
        for (double& dual : solution.dual) {
            if (std::fabs(dual) <= options_.dual_feasibility_tolerance) {
                dual = 0.0;
            }
        }

        const std::vector<double> transpose_product =
            transpose_multiply(model_.matrix(), solution.dual);
        solution.reduced_costs.resize(static_cast<std::size_t>(active.original_cols), 0.0);
        for (Index column = 0; column < active.original_cols; ++column) {
            double reduced_cost =
                model_.objective()[static_cast<std::size_t>(column)] -
                transpose_product[static_cast<std::size_t>(column)];
            if (std::fabs(reduced_cost) <= options_.dual_feasibility_tolerance) {
                reduced_cost = 0.0;
            }
            solution.reduced_costs[static_cast<std::size_t>(column)] = reduced_cost;
        }

        solution.objective_value = dense_dot(solution.primal, model_.objective());
        return solution;
    }

    const LpModel& model_;
    SolverOptions options_;
    IndexedVectorPool owned_pool_;
    IndexedVectorPool* shared_pool_ = nullptr;
    IndexedVectorPool* factor_pool_ = nullptr;
    IndexedVector* simplex_state_ = nullptr;
    IndexedVector* simplex_pivot_ = nullptr;
    IndexedVector* simplex_aux_ = nullptr;
    std::unique_ptr<LpFactor> factor_;
    PricingManager pricing_;
    PhaseOneManager phase_one_;
};

DualSimplexEngine::DualSimplexEngine(
    const LpModel& model,
    SolverOptions options,
    IndexedVectorPool* shared_pool)
    : impl_(std::make_unique<Impl>(model, options, shared_pool)) {}

DualSimplexEngine::~DualSimplexEngine() = default;

DualSimplexEngine::DualSimplexEngine(DualSimplexEngine&&) noexcept = default;

DualSimplexEngine& DualSimplexEngine::operator=(DualSimplexEngine&&) noexcept = default;

Solution DualSimplexEngine::solve() {
    return impl_->solve();
}

}  // namespace lpsolver
