#include "lpsolver/presolver.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stack>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lpsolver {

namespace {

bool ApproximatelyZero(double value, double tolerance) {
    return std::abs(value) <= tolerance;
}

struct SurvivorPattern {
    std::vector<Index> rows;
    std::vector<double> values;

    double dual_dot(const std::vector<double>& dual) const {
        double sum = 0.0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const Index row = rows[i];
            if (row >= 0 && static_cast<std::size_t>(row) < dual.size()) {
                sum += dual[static_cast<std::size_t>(row)] * values[i];
            }
        }
        return sum;
    }
};

struct RowRecovery {
    Index row = -1;
    double rhs = 0.0;
    std::vector<Index> columns;
    std::vector<double> values;
};

bool FindRowCoefficient(
    const RowRecovery& row,
    Index column,
    double* coefficient) {
    for (std::size_t i = 0; i < row.columns.size(); ++i) {
        if (row.columns[i] != column) {
            continue;
        }
        if (coefficient != nullptr) {
            *coefficient = row.values[i];
        }
        return true;
    }
    return false;
}

struct ColumnRecovery {
    Index column = -1;
    double value = 0.0;
    double objective_coeff = 0.0;
    SurvivorPattern survivor_pattern;
};

struct PostsolveRecord {
    enum class Type {
        kEmptyRow,
        kFixedColumn,
        kSingleton,
        kForcingRow,
    };

    Type type = Type::kEmptyRow;
    RowRecovery row;
    ColumnRecovery column;
    double pivot_coeff = 0.0;
    std::vector<ColumnRecovery> forcing_columns;
};

struct WorkingModel {
    CscMatrix matrix;
    std::vector<Index> row_origins;
    std::vector<Index> col_origins;
    std::vector<double> rhs;
    std::vector<double> objective;
    // Presolve rewrites rows and columns aggressively, so a dense mirror keeps
    // elimination rules cheap and postpones CSC rebuilds until after each cut.
    std::vector<std::vector<double>> dense;

    static WorkingModel from_model(const LpModel& model) {
        WorkingModel working;
        const Index num_rows = model.num_rows();
        const Index num_cols = model.num_cols();

        working.row_origins.resize(static_cast<std::size_t>(num_rows));
        for (Index row = 0; row < num_rows; ++row) {
            working.row_origins[static_cast<std::size_t>(row)] = row;
        }

        working.col_origins.resize(static_cast<std::size_t>(num_cols));
        for (Index col = 0; col < num_cols; ++col) {
            working.col_origins[static_cast<std::size_t>(col)] = col;
        }

        working.rhs = model.rhs();
        working.objective = model.objective();
        working.dense.assign(
            static_cast<std::size_t>(num_rows),
            std::vector<double>(static_cast<std::size_t>(num_cols), 0.0));

        working.matrix = model.matrix();
        for (Index col = 0; col < working.matrix.num_cols; ++col) {
            const Index start =
                working.matrix.col_starts[static_cast<std::size_t>(col)];
            const Index end =
                working.matrix.col_starts[static_cast<std::size_t>(col + 1)];
            for (Index position = start; position < end; ++position) {
                const Index row =
                    working.matrix.row_indices[static_cast<std::size_t>(position)];
                working.dense[static_cast<std::size_t>(row)]
                             [static_cast<std::size_t>(col)] =
                    working.matrix.elements[static_cast<std::size_t>(position)];
            }
        }

        return working;
    }

    Index num_rows() const {
        return static_cast<Index>(row_origins.size());
    }

    Index num_cols() const {
        return static_cast<Index>(col_origins.size());
    }

    bool row_is_empty(Index row, double tolerance) const {
        const auto& entries = dense[static_cast<std::size_t>(row)];
        for (double value : entries) {
            if (!ApproximatelyZero(value, tolerance)) {
                return false;
            }
        }
        return true;
    }

    bool col_is_empty(Index col, double tolerance) const {
        for (const auto& row : dense) {
            if (!ApproximatelyZero(row[static_cast<std::size_t>(col)], tolerance)) {
                return false;
            }
        }
        return true;
    }

    Index singleton_column(Index row, double tolerance, double* coeff) const {
        Index singleton_col = -1;
        double singleton_coeff = 0.0;

        const auto& entries = dense[static_cast<std::size_t>(row)];
        for (Index col = 0; col < num_cols(); ++col) {
            const double value = entries[static_cast<std::size_t>(col)];
            if (ApproximatelyZero(value, tolerance)) {
                continue;
            }
            if (singleton_col >= 0) {
                return -1;
            }
            singleton_col = col;
            singleton_coeff = value;
        }

        if (singleton_col >= 0 && coeff != nullptr) {
            *coeff = singleton_coeff;
        }
        return singleton_col;
    }

    bool forcing_columns(Index row, double tolerance, std::vector<Index>* columns) const {
        columns->clear();
        if (!ApproximatelyZero(rhs[static_cast<std::size_t>(row)], tolerance)) {
            return false;
        }

        int sign = 0;
        const auto& entries = dense[static_cast<std::size_t>(row)];
        for (Index col = 0; col < num_cols(); ++col) {
            const double value = entries[static_cast<std::size_t>(col)];
            if (ApproximatelyZero(value, tolerance)) {
                continue;
            }
            columns->push_back(col);
            const int current_sign = value > 0.0 ? 1 : -1;
            if (sign == 0) {
                sign = current_sign;
            } else if (sign != current_sign) {
                columns->clear();
                return false;
            }
        }

        return !columns->empty();
    }

    SurvivorPattern capture_column_except_row(
        Index col,
        Index skipped_row,
        double tolerance) const {
        SurvivorPattern pattern;
        for (Index row = 0; row < num_rows(); ++row) {
            if (row == skipped_row) {
                continue;
            }
            const double value =
                dense[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
            if (ApproximatelyZero(value, tolerance)) {
                continue;
            }
            pattern.rows.push_back(row_origins[static_cast<std::size_t>(row)]);
            pattern.values.push_back(value);
        }
        return pattern;
    }

    RowRecovery capture_row(Index row, double tolerance) const {
        RowRecovery recovery;
        recovery.row = row_origins[static_cast<std::size_t>(row)];
        recovery.rhs = rhs[static_cast<std::size_t>(row)];
        const auto& entries = dense[static_cast<std::size_t>(row)];
        for (Index col = 0; col < num_cols(); ++col) {
            const double value = entries[static_cast<std::size_t>(col)];
            if (ApproximatelyZero(value, tolerance)) {
                continue;
            }
            recovery.columns.push_back(col_origins[static_cast<std::size_t>(col)]);
            recovery.values.push_back(value);
        }
        return recovery;
    }

    void delete_row(Index row) {
        dense.erase(dense.begin() + row);
        row_origins.erase(row_origins.begin() + row);
        rhs.erase(rhs.begin() + row);
    }

    void delete_column(Index col) {
        for (auto& row : dense) {
            row.erase(row.begin() + col);
        }
        col_origins.erase(col_origins.begin() + col);
        objective.erase(objective.begin() + col);
    }

    void delete_row_and_columns(Index row, std::vector<Index> columns) {
        delete_row(row);
        std::sort(columns.begin(), columns.end(), std::greater<Index>());
        columns.erase(std::unique(columns.begin(), columns.end()), columns.end());
        for (Index col : columns) {
            delete_column(col);
        }
    }

    void rebuild_matrix(double tolerance) {
        matrix.num_rows = num_rows();
        matrix.num_cols = num_cols();
        matrix.elements.clear();
        matrix.row_indices.clear();
        matrix.col_starts.clear();
        matrix.col_starts.reserve(static_cast<std::size_t>(matrix.num_cols) + 1);
        matrix.col_starts.push_back(0);

        for (Index col = 0; col < matrix.num_cols; ++col) {
            for (Index row = 0; row < matrix.num_rows; ++row) {
                const double value =
                    dense[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
                if (ApproximatelyZero(value, tolerance)) {
                    continue;
                }
                matrix.elements.push_back(value);
                matrix.row_indices.push_back(row);
            }
            matrix.col_starts.push_back(static_cast<Index>(matrix.elements.size()));
        }
    }
};

Solution MakeStatusOnlySolution(
    SolveStatus status,
    Index num_rows,
    Index num_cols) {
    Solution solution;
    solution.status = status;
    solution.primal.assign(static_cast<std::size_t>(num_cols), 0.0);
    solution.dual.assign(static_cast<std::size_t>(num_rows), 0.0);
    solution.reduced_costs.assign(static_cast<std::size_t>(num_cols), 0.0);
    return solution;
}

LpModel BuildReducedModel(const WorkingModel& working) {
    return LpModel(working.matrix, working.rhs, working.objective);
}

}  // namespace

class Presolver::Impl {
public:
    Impl(SolverOptions options, CoreSolveFn core_solver)
        : options_(options), core_solver_(std::move(core_solver)) {}

    Solution solve(const LpModel& model) const {
        WorkingModel working = WorkingModel::from_model(model);
        std::stack<PostsolveRecord> stack;
        double objective_offset = 0.0;

        const auto terminal_status = run_presolve(&working, &stack, &objective_offset);
        if (terminal_status != SolveStatus::kOptimal) {
            return MakeStatusOnlySolution(
                terminal_status,
                model.num_rows(),
                model.num_cols());
        }

        Solution core_solution;
        if (working.num_rows() == 0 && working.num_cols() == 0) {
            core_solution.status = SolveStatus::kOptimal;
        } else {
            core_solution = solve_core(BuildReducedModel(working));
        }

        return expand_and_postsolve(
            core_solution,
            working,
            stack,
            objective_offset,
            model.num_rows(),
            model.num_cols());
    }

private:
    SolveStatus run_presolve(
        WorkingModel* working,
        std::stack<PostsolveRecord>* stack,
        double* objective_offset) const {
        const double primal_tol = options_.primal_feasibility_tolerance;
        const double dual_tol = options_.dual_feasibility_tolerance;

        bool changed = true;
        while (changed) {
            changed = false;

            // Apply one reduction per pass so the postsolve stack remains the
            // exact reverse of the transformations applied here.
            for (Index row = 0; row < working->num_rows(); ++row) {
                if (!working->row_is_empty(row, primal_tol)) {
                    continue;
                }
                if (!ApproximatelyZero(
                        working->rhs[static_cast<std::size_t>(row)],
                        primal_tol)) {
                    return SolveStatus::kInfeasible;
                }

                PostsolveRecord record;
                record.type = PostsolveRecord::Type::kEmptyRow;
                record.row = working->capture_row(row, primal_tol);
                stack->push(std::move(record));
                working->delete_row(row);
                working->rebuild_matrix(primal_tol);
                changed = true;
                break;
            }
            if (changed) {
                continue;
            }

            for (Index col = 0; col < working->num_cols(); ++col) {
                if (!working->col_is_empty(col, primal_tol)) {
                    continue;
                }
                const double objective =
                    working->objective[static_cast<std::size_t>(col)];
                if (objective < -dual_tol) {
                    return SolveStatus::kUnbounded;
                }

                PostsolveRecord record;
                record.type = PostsolveRecord::Type::kFixedColumn;
                record.column.column =
                    working->col_origins[static_cast<std::size_t>(col)];
                record.column.value = 0.0;
                record.column.objective_coeff = objective;
                stack->push(std::move(record));
                working->delete_column(col);
                working->rebuild_matrix(primal_tol);
                changed = true;
                break;
            }
            if (changed) {
                continue;
            }

            for (Index row = 0; row < working->num_rows(); ++row) {
                double pivot_coeff = 0.0;
                const Index col =
                    working->singleton_column(row, primal_tol, &pivot_coeff);
                if (col < 0) {
                    continue;
                }

                double value =
                    working->rhs[static_cast<std::size_t>(row)] / pivot_coeff;
                if (value < -primal_tol) {
                    return SolveStatus::kInfeasible;
                }
                if (ApproximatelyZero(value, primal_tol)) {
                    value = 0.0;
                }

                PostsolveRecord record;
                record.type = PostsolveRecord::Type::kSingleton;
                record.row = working->capture_row(row, primal_tol);
                record.pivot_coeff = pivot_coeff;
                record.column.column =
                    working->col_origins[static_cast<std::size_t>(col)];
                record.column.value = value;
                record.column.objective_coeff =
                    working->objective[static_cast<std::size_t>(col)];
                record.column.survivor_pattern =
                    working->capture_column_except_row(col, row, primal_tol);

                *objective_offset += record.column.objective_coeff * value;
                for (Index other_row = 0; other_row < working->num_rows(); ++other_row) {
                    if (other_row == row) {
                        continue;
                    }
                    working->rhs[static_cast<std::size_t>(other_row)] -=
                        working->dense[static_cast<std::size_t>(other_row)]
                                      [static_cast<std::size_t>(col)] *
                        value;
                }

                stack->push(std::move(record));
                working->delete_row(row);
                working->delete_column(col);
                working->rebuild_matrix(primal_tol);
                changed = true;
                break;
            }
            if (changed) {
                continue;
            }

            for (Index row = 0; row < working->num_rows(); ++row) {
                std::vector<Index> columns;
                if (!working->forcing_columns(row, primal_tol, &columns)) {
                    continue;
                }

                PostsolveRecord record;
                record.type = PostsolveRecord::Type::kForcingRow;
                record.row = working->capture_row(row, primal_tol);
                record.forcing_columns.reserve(columns.size());
                for (Index col : columns) {
                    ColumnRecovery column;
                    column.column = working->col_origins[static_cast<std::size_t>(col)];
                    column.value = 0.0;
                    column.objective_coeff =
                        working->objective[static_cast<std::size_t>(col)];
                    column.survivor_pattern =
                        working->capture_column_except_row(col, row, primal_tol);
                    record.forcing_columns.push_back(std::move(column));
                }

                stack->push(std::move(record));
                working->delete_row_and_columns(row, columns);
                working->rebuild_matrix(primal_tol);
                changed = true;
                break;
            }
        }

        return SolveStatus::kOptimal;
    }

    Solution solve_core(const LpModel& reduced_model) const {
        if (core_solver_) {
            return core_solver_(reduced_model);
        }

        DualSimplexEngine engine(reduced_model, options_);
        return engine.solve();
    }

    bool seed_core_solution(
        const Solution& core_solution,
        const WorkingModel& working,
        Solution* expanded) const {
        expanded->status = core_solution.status;
        expanded->primal.assign(
            static_cast<std::size_t>(expanded->primal.size()),
            0.0);
        expanded->dual.assign(
            static_cast<std::size_t>(expanded->dual.size()),
            0.0);
        expanded->reduced_costs.assign(
            static_cast<std::size_t>(expanded->reduced_costs.size()),
            0.0);

        if (core_solution.primal.size() !=
            static_cast<std::size_t>(working.num_cols())) {
            return false;
        }
        if (core_solution.dual.size() !=
            static_cast<std::size_t>(working.num_rows())) {
            return false;
        }
        if (core_solution.reduced_costs.size() !=
            static_cast<std::size_t>(working.num_cols())) {
            return false;
        }

        for (Index col = 0; col < working.num_cols(); ++col) {
            const Index original_col =
                working.col_origins[static_cast<std::size_t>(col)];
            expanded->primal[static_cast<std::size_t>(original_col)] =
                core_solution.primal[static_cast<std::size_t>(col)];
            expanded->reduced_costs[static_cast<std::size_t>(original_col)] =
                core_solution.reduced_costs[static_cast<std::size_t>(col)];
        }

        for (Index row = 0; row < working.num_rows(); ++row) {
            const Index original_row =
                working.row_origins[static_cast<std::size_t>(row)];
            expanded->dual[static_cast<std::size_t>(original_row)] =
                core_solution.dual[static_cast<std::size_t>(row)];
        }

        return true;
    }

    bool apply_postsolve_record(
        const PostsolveRecord& record,
        Solution* solution) const {
        switch (record.type) {
        case PostsolveRecord::Type::kEmptyRow:
            solution->dual[static_cast<std::size_t>(record.row.row)] = 0.0;
            return true;
        case PostsolveRecord::Type::kFixedColumn: {
            const double reduced_cost =
                record.column.objective_coeff -
                record.column.survivor_pattern.dual_dot(solution->dual);
            solution->primal[static_cast<std::size_t>(record.column.column)] =
                record.column.value;
            solution->reduced_costs[static_cast<std::size_t>(record.column.column)] =
                reduced_cost;
            return true;
        }
        case PostsolveRecord::Type::kSingleton: {
            const double residual =
                record.column.objective_coeff -
                record.column.survivor_pattern.dual_dot(solution->dual);
            solution->primal[static_cast<std::size_t>(record.column.column)] =
                record.column.value;
            if (ApproximatelyZero(
                    record.pivot_coeff,
                    options_.primal_feasibility_tolerance)) {
                return false;
            }
            solution->dual[static_cast<std::size_t>(record.row.row)] =
                residual / record.pivot_coeff;
            solution->reduced_costs[static_cast<std::size_t>(record.column.column)] =
                0.0;
            return true;
        }
        case PostsolveRecord::Type::kForcingRow: {
            if (record.forcing_columns.empty() || record.row.values.empty()) {
                return false;
            }

            const double first_coeff = record.row.values.front();
            if (ApproximatelyZero(
                    first_coeff,
                    options_.primal_feasibility_tolerance)) {
                return false;
            }
            const int row_sign = first_coeff > 0.0 ? 1 : -1;

            std::vector<double> coefficients;
            std::vector<double> residuals;
            coefficients.reserve(record.forcing_columns.size());
            residuals.reserve(record.forcing_columns.size());

            double boundary = 0.0;
            bool boundary_initialized = false;

            for (const ColumnRecovery& column : record.forcing_columns) {
                double coefficient = 0.0;
                if (!FindRowCoefficient(record.row, column.column, &coefficient)) {
                    return false;
                }
                if (ApproximatelyZero(
                        coefficient,
                        options_.primal_feasibility_tolerance)) {
                    return false;
                }
                const int coefficient_sign = coefficient > 0.0 ? 1 : -1;
                if (coefficient_sign != row_sign) {
                    return false;
                }

                const double residual =
                    column.objective_coeff -
                    column.survivor_pattern.dual_dot(solution->dual);
                const double candidate = residual / coefficient;

                coefficients.push_back(coefficient);
                residuals.push_back(residual);

                if (!boundary_initialized) {
                    boundary = candidate;
                    boundary_initialized = true;
                } else if (row_sign > 0) {
                    boundary = std::min(boundary, candidate);
                } else {
                    boundary = std::max(boundary, candidate);
                }
            }

            solution->dual[static_cast<std::size_t>(record.row.row)] = boundary;
            for (std::size_t i = 0; i < record.forcing_columns.size(); ++i) {
                const ColumnRecovery& column = record.forcing_columns[i];
                const double reduced_cost =
                    residuals[i] - boundary * coefficients[i];
                if (reduced_cost < -options_.dual_feasibility_tolerance) {
                    return false;
                }
                solution->primal[static_cast<std::size_t>(column.column)] =
                    column.value;
                solution->reduced_costs[static_cast<std::size_t>(column.column)] =
                    reduced_cost < 0.0 ? 0.0 : reduced_cost;
            }
            return true;
        }
        }
        return false;
    }

    Solution expand_and_postsolve(
        const Solution& core_solution,
        const WorkingModel& working,
        const std::stack<PostsolveRecord>& stack,
        double objective_offset,
        Index original_rows,
        Index original_cols) const {
        Solution expanded = MakeStatusOnlySolution(
            core_solution.status,
            original_rows,
            original_cols);

        if (core_solution.status != SolveStatus::kOptimal) {
            return expanded;
        }

        if (!seed_core_solution(core_solution, working, &expanded)) {
            expanded.status = SolveStatus::kError;
            return expanded;
        }
        expanded.objective_value = core_solution.objective_value + objective_offset;
        auto postsolve_stack = stack;
        while (!postsolve_stack.empty()) {
            if (!apply_postsolve_record(postsolve_stack.top(), &expanded)) {
                expanded.status = SolveStatus::kError;
                return expanded;
            }
            postsolve_stack.pop();
        }
        return expanded;
    }

    SolverOptions options_;
    CoreSolveFn core_solver_;
};

Presolver::Presolver(SolverOptions options, CoreSolveFn core_solver)
    : impl_(std::make_unique<Impl>(options, std::move(core_solver))) {}

Presolver::~Presolver() = default;

Presolver::Presolver(Presolver&&) noexcept = default;

Presolver& Presolver::operator=(Presolver&&) noexcept = default;

Solution Presolver::solve(const LpModel& model) const {
    if (!impl_) {
        throw std::runtime_error("Presolver implementation is not initialized");
    }
    return impl_->solve(model);
}

}  // namespace lpsolver
