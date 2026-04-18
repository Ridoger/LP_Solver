#include "lpsolver/lp_factor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <superlu/slu_ddefs.h>

namespace lpsolver {
namespace {

constexpr double kZeroTolerance = 1e-12;
constexpr double kMarkowitzPivotThreshold = 0.1;
constexpr std::size_t kFactorWorkspaceSlots = 3;
constexpr std::size_t kOriginalRhsSlot = 0;
constexpr std::size_t kPermutedRhsSlot = 1;
constexpr std::size_t kSolveWorkSlot = 2;

double indexed_value(const IndexedVector& vector, Index index) {
    if (index < 0 || index >= static_cast<Index>(vector.elements.size())) {
        return 0.0;
    }
    return vector.elements[static_cast<std::size_t>(index)];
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

void indexed_set(IndexedVector* vector, Index index, double value) {
    if (vector == nullptr) {
        return;
    }
    if (index < 0 || index >= vector->dimension()) {
        return;
    }
    vector->set(index, value);
}

void indexed_add(IndexedVector* vector, Index index, double delta) {
    if (vector == nullptr || delta == 0.0) {
        return;
    }
    if (index < 0 || index >= vector->dimension()) {
        return;
    }
    vector->add(index, delta);
}

void finalize_indexed(IndexedVector* vector, double tolerance) {
    if (vector == nullptr) {
        return;
    }
    vector->prune(tolerance);
}

void copy_indexed(
    const IndexedVector& source,
    Index dimension,
    double tolerance,
    IndexedVector* destination) {
    prepare_workspace(destination, dimension);
    if (destination == nullptr) {
        return;
    }

    if (source.nnz > 0) {
        for (Index i = 0; i < source.nnz; ++i) {
            const Index index =
                source.indices[static_cast<std::size_t>(i)];
            if (index < 0 || index >= dimension) {
                continue;
            }
            const double value = indexed_value(source, index);
            if (std::abs(value) > tolerance) {
                indexed_set(destination, index, value);
            }
        }
    } else {
        const std::size_t limit =
            std::min(destination->elements.size(), source.elements.size());
        for (std::size_t i = 0; i < limit; ++i) {
            const double value = source.elements[i];
            if (std::abs(value) > tolerance) {
                indexed_set(destination, static_cast<Index>(i), value);
            }
        }
    }
    finalize_indexed(destination, tolerance);
}

std::vector<double> dense_from_indexed(const IndexedVector& vector, Index dimension) {
    std::vector<double> dense(
        dimension > 0 ? static_cast<std::size_t>(dimension) : 0U,
        0.0);
    if (vector.nnz > 0) {
        for (Index i = 0; i < vector.nnz; ++i) {
            const Index index =
                vector.indices[static_cast<std::size_t>(i)];
            if (index < 0 || index >= dimension) {
                continue;
            }
            dense[static_cast<std::size_t>(index)] = indexed_value(vector, index);
        }
    } else {
        const std::size_t limit = std::min(dense.size(), vector.elements.size());
        for (std::size_t i = 0; i < limit; ++i) {
            dense[i] = vector.elements[i];
        }
    }
    return dense;
}

std::vector<double> multiply_csc_dense(
    const CscMatrix& matrix,
    const std::vector<double>& x) {
    std::vector<double> result(
        matrix.num_rows > 0 ? static_cast<std::size_t>(matrix.num_rows) : 0U,
        0.0);
    for (Index col = 0; col < matrix.num_cols; ++col) {
        const double x_value = x[static_cast<std::size_t>(col)];
        if (x_value == 0.0) {
            continue;
        }
        const ColumnView column = matrix.column(col);
        for (Index i = 0; i < column.nnz; ++i) {
            result[static_cast<std::size_t>(
                column.rows[static_cast<std::size_t>(i)])] +=
                column.values[static_cast<std::size_t>(i)] * x_value;
        }
    }
    return result;
}

std::vector<double> multiply_csc_transpose_dense(
    const CscMatrix& matrix,
    const std::vector<double>& x) {
    std::vector<double> result(
        matrix.num_cols > 0 ? static_cast<std::size_t>(matrix.num_cols) : 0U,
        0.0);
    for (Index col = 0; col < matrix.num_cols; ++col) {
        const ColumnView column = matrix.column(col);
        for (Index i = 0; i < column.nnz; ++i) {
            result[static_cast<std::size_t>(col)] +=
                column.values[static_cast<std::size_t>(i)] *
                x[static_cast<std::size_t>(
                    column.rows[static_cast<std::size_t>(i)])];
        }
    }
    return result;
}

double residual_norm(
    const std::vector<double>& lhs,
    const std::vector<double>& rhs) {
    const std::size_t size = std::min(lhs.size(), rhs.size());
    double max_value = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        max_value = std::max(max_value, std::abs(lhs[i] - rhs[i]));
    }
    return max_value;
}

std::vector<Index> inverse_position_permutation(const std::vector<int>& permutation) {
    std::vector<Index> inverse(permutation.size(), -1);
    for (std::size_t original = 0; original < permutation.size(); ++original) {
        const int position = permutation[original];
        if (position >= 0 &&
            position < static_cast<int>(permutation.size())) {
            inverse[static_cast<std::size_t>(position)] =
                static_cast<Index>(original);
        }
    }
    return inverse;
}

template <typename Func>
void for_each_nonzero(
    const IndexedVector& vector,
    Index dimension,
    double tolerance,
    Func&& func) {
    if (vector.nnz > 0) {
        for (Index i = 0; i < vector.nnz; ++i) {
            const Index index =
                vector.indices[static_cast<std::size_t>(i)];
            if (index < 0 || index >= dimension) {
                continue;
            }
            const double value = indexed_value(vector, index);
            if (std::abs(value) > tolerance) {
                func(index, value);
            }
        }
        return;
    }

    const std::size_t limit =
        std::min(vector.elements.size(),
                 dimension > 0 ? static_cast<std::size_t>(dimension) : 0U);
    for (std::size_t i = 0; i < limit; ++i) {
        const double value = vector.elements[i];
        if (std::abs(value) > tolerance) {
            func(static_cast<Index>(i), value);
        }
    }
}

void permute_to_positions(
    const IndexedVector& source,
    const std::vector<int>& permutation,
    Index dimension,
    double tolerance,
    IndexedVector* destination) {
    prepare_workspace(destination, dimension);
    if (destination == nullptr) {
        return;
    }
    // SuperLU stores row/column permutations by target position, so translate
    // the sparse RHS into that ordering before triangular solves.
    for_each_nonzero(
        source,
        dimension,
        tolerance,
        [&](Index original_index, double value) {
            if (original_index < 0 ||
                original_index >= static_cast<Index>(permutation.size())) {
                return;
            }
            const int permuted_index =
                permutation[static_cast<std::size_t>(original_index)];
            if (permuted_index < 0 || permuted_index >= dimension) {
                return;
            }
            indexed_set(destination, static_cast<Index>(permuted_index), value);
        });
    finalize_indexed(destination, tolerance);
}

void permute_from_positions(
    const IndexedVector& source,
    const std::vector<Index>& inverse_permutation,
    Index dimension,
    double tolerance,
    IndexedVector* destination) {
    prepare_workspace(destination, dimension);
    if (destination == nullptr) {
        return;
    }
    for_each_nonzero(
        source,
        dimension,
        tolerance,
        [&](Index permuted_index, double value) {
            if (permuted_index < 0 ||
                permuted_index >= static_cast<Index>(inverse_permutation.size())) {
                return;
            }
            const Index original_index =
                inverse_permutation[static_cast<std::size_t>(permuted_index)];
            if (original_index < 0 || original_index >= dimension) {
                return;
            }
            indexed_set(destination, original_index, value);
        });
    finalize_indexed(destination, tolerance);
}

void dfs_triangular_reach(
    const CscMatrix& matrix,
    Index start,
    bool lower,
    std::vector<char>* seen,
    std::vector<Index>* postorder) {
    struct Frame {
        Index node;
        Index cursor;
        Index end;
    };

    std::vector<Frame> stack;
    stack.push_back({
        start,
        matrix.col_starts[static_cast<std::size_t>(start)],
        matrix.col_starts[static_cast<std::size_t>(start + 1)],
    });

    while (!stack.empty()) {
        Frame& frame = stack.back();
        bool advanced = false;
        while (frame.cursor < frame.end) {
            const Index row =
                matrix.row_indices[static_cast<std::size_t>(frame.cursor++)];
            const bool is_edge = lower ? (row > frame.node) : (row < frame.node);
            if (!is_edge) {
                continue;
            }
            if ((*seen)[static_cast<std::size_t>(row)] == 0) {
                (*seen)[static_cast<std::size_t>(row)] = 1;
                stack.push_back({
                    row,
                    matrix.col_starts[static_cast<std::size_t>(row)],
                    matrix.col_starts[static_cast<std::size_t>(row + 1)],
                });
                advanced = true;
                break;
            }
        }
        if (!advanced) {
            postorder->push_back(frame.node);
            stack.pop_back();
        }
    }
}

std::vector<Index> triangular_solve_order(
    const CscMatrix& matrix,
    const IndexedVector& rhs,
    bool lower,
    double tolerance) {
    const Index dimension = matrix.num_cols;
    std::vector<char> seen(
        dimension > 0 ? static_cast<std::size_t>(dimension) : 0U,
        0);
    std::vector<Index> postorder;

    for_each_nonzero(
        rhs,
        dimension,
        tolerance,
        [&](Index start, double) {
            if (start < 0 || start >= dimension) {
                return;
            }
            if (seen[static_cast<std::size_t>(start)] != 0) {
                return;
            }
            seen[static_cast<std::size_t>(start)] = 1;
            dfs_triangular_reach(matrix, start, lower, &seen, &postorder);
        });

    std::reverse(postorder.begin(), postorder.end());
    return postorder;
}

std::vector<double> extract_diagonal(const CscMatrix& matrix) {
    std::vector<double> diagonal(
        matrix.num_cols > 0 ? static_cast<std::size_t>(matrix.num_cols) : 0U,
        0.0);
    for (Index column = 0; column < matrix.num_cols; ++column) {
        const ColumnView view = matrix.column(column);
        for (Index entry = 0; entry < view.nnz; ++entry) {
            if (view.rows[entry] == column) {
                diagonal[static_cast<std::size_t>(column)] = view.values[entry];
                break;
            }
        }
    }
    return diagonal;
}

bool forward_solve_lower_csc(
    const CscMatrix& lower,
    const std::vector<double>& diagonal,
    const IndexedVector& rhs,
    double tolerance,
    IndexedVector* solution) {
    if (solution == nullptr ||
        lower.num_rows != lower.num_cols ||
        static_cast<std::size_t>(lower.num_cols) != diagonal.size()) {
        return false;
    }

    copy_indexed(rhs, lower.num_rows, tolerance, solution);
    const std::vector<Index> order =
        triangular_solve_order(lower, *solution, true, tolerance);
    for (Index column : order) {
        const double pivot = diagonal[static_cast<std::size_t>(column)];
        if (!std::isfinite(pivot) || std::abs(pivot) <= tolerance) {
            return false;
        }
        const double x = indexed_value(*solution, column) / pivot;
        indexed_set(solution, column, x);

        const ColumnView view = lower.column(column);
        for (Index entry = 0; entry < view.nnz; ++entry) {
            const Index row = view.rows[entry];
            if (row > column) {
                indexed_add(solution, row, -view.values[entry] * x);
            }
        }
    }
    finalize_indexed(solution, tolerance);
    return true;
}

bool backward_solve_upper_csc(
    const CscMatrix& upper,
    const std::vector<double>& diagonal,
    const IndexedVector& rhs,
    double tolerance,
    IndexedVector* solution) {
    if (solution == nullptr ||
        upper.num_rows != upper.num_cols ||
        static_cast<std::size_t>(upper.num_cols) != diagonal.size()) {
        return false;
    }

    copy_indexed(rhs, upper.num_rows, tolerance, solution);
    const std::vector<Index> order =
        triangular_solve_order(upper, *solution, false, tolerance);
    for (Index column : order) {
        const double pivot = diagonal[static_cast<std::size_t>(column)];
        if (!std::isfinite(pivot) || std::abs(pivot) <= tolerance) {
            return false;
        }
        const double x = indexed_value(*solution, column) / pivot;
        indexed_set(solution, column, x);

        const ColumnView view = upper.column(column);
        for (Index entry = 0; entry < view.nnz; ++entry) {
            const Index row = view.rows[entry];
            if (row < column) {
                indexed_add(solution, row, -view.values[entry] * x);
            }
        }
    }
    finalize_indexed(solution, tolerance);
    return true;
}

double eta_density(const IndexedVector& eta_vector, Index pivot_row) {
    const Index dimension = static_cast<Index>(eta_vector.elements.size());
    if (dimension <= 1) {
        return 0.0;
    }
    Index off_pivot_nnz = 0;
    for (Index i = 0; i < eta_vector.nnz; ++i) {
        const Index index =
            eta_vector.indices[static_cast<std::size_t>(i)];
        if (index != pivot_row) {
            ++off_pivot_nnz;
        }
    }
    return static_cast<double>(off_pivot_nnz) /
           static_cast<double>(dimension - 1);
}

Index eta_off_pivot_nnz(const IndexedVector& eta_vector, Index pivot_row) {
    Index count = 0;
    for (Index i = 0; i < eta_vector.nnz; ++i) {
        const Index index =
            eta_vector.indices[static_cast<std::size_t>(i)];
        if (index != pivot_row) {
            ++count;
        }
    }
    return count;
}

double eta_pivot(const EtaMatrix& eta) {
    return indexed_value(eta.eta_vector, eta.pivot_row);
}

bool solve_eta_forward(
    const EtaMatrix& eta,
    IndexedVector* values,
    double tolerance) {
    if (values == nullptr) {
        return false;
    }
    const double pivot = eta_pivot(eta);
    if (!std::isfinite(pivot) || std::abs(pivot) <= tolerance) {
        return false;
    }

    const double pivot_solution = indexed_value(*values, eta.pivot_row) / pivot;
    indexed_set(values, eta.pivot_row, pivot_solution);
    for (Index i = 0; i < eta.eta_vector.nnz; ++i) {
        const Index index =
            eta.eta_vector.indices[static_cast<std::size_t>(i)];
        if (index == eta.pivot_row) {
            continue;
        }
        indexed_add(
            values,
            index,
            -indexed_value(eta.eta_vector, index) * pivot_solution);
    }
    finalize_indexed(values, tolerance);
    return true;
}

bool solve_eta_transpose(
    const EtaMatrix& eta,
    IndexedVector* values,
    double tolerance) {
    if (values == nullptr) {
        return false;
    }
    const double pivot = eta_pivot(eta);
    if (!std::isfinite(pivot) || std::abs(pivot) <= tolerance) {
        return false;
    }

    double pivot_rhs = indexed_value(*values, eta.pivot_row);
    for (Index i = 0; i < eta.eta_vector.nnz; ++i) {
        const Index index =
            eta.eta_vector.indices[static_cast<std::size_t>(i)];
        if (index == eta.pivot_row) {
            continue;
        }
        pivot_rhs -= indexed_value(eta.eta_vector, index) *
                     indexed_value(*values, index);
    }
    indexed_set(values, eta.pivot_row, pivot_rhs / pivot);
    finalize_indexed(values, tolerance);
    return true;
}

void apply_eta_matrix(
    const EtaMatrix& eta,
    std::vector<double>* values) {
    if (values == nullptr) {
        return;
    }
    const double pivot_component =
        (*values)[static_cast<std::size_t>(eta.pivot_row)];
    if (pivot_component == 0.0) {
        return;
    }
    for (Index i = 0; i < eta.eta_vector.nnz; ++i) {
        const Index index =
            eta.eta_vector.indices[static_cast<std::size_t>(i)];
        (*values)[static_cast<std::size_t>(index)] +=
            indexed_value(eta.eta_vector, index) * pivot_component;
    }
    (*values)[static_cast<std::size_t>(eta.pivot_row)] -= pivot_component;
}

void apply_eta_transpose_matrix(
    const EtaMatrix& eta,
    std::vector<double>* values) {
    if (values == nullptr) {
        return;
    }
    double updated_pivot = 0.0;
    for (Index i = 0; i < eta.eta_vector.nnz; ++i) {
        const Index index =
            eta.eta_vector.indices[static_cast<std::size_t>(i)];
        updated_pivot += indexed_value(eta.eta_vector, index) *
                         (*values)[static_cast<std::size_t>(index)];
    }
    (*values)[static_cast<std::size_t>(eta.pivot_row)] = updated_pivot;
}

class SuperLuFactorization {
public:
    SuperLuFactorization() { StatInit(&stat_); }

    ~SuperLuFactorization() {
        clear();
        StatFree(&stat_);
    }

    SuperLuFactorization(const SuperLuFactorization&) = delete;
    SuperLuFactorization& operator=(const SuperLuFactorization&) = delete;

    bool factorize(const CscMatrix& basis) {
        clear();
        if (basis.num_rows != basis.num_cols || basis.num_rows < 0) {
            return false;
        }

        set_default_options(&options_);
        options_.Equil = NO;
        options_.PrintStat = NO;
        options_.ColPerm = MMD_AT_PLUS_A;
        options_.DiagPivotThresh = kMarkowitzPivotThreshold;
        options_.IterRefine = NOREFINE;

        values_.assign(basis.elements.begin(), basis.elements.end());
        row_indices_.assign(
            basis.row_indices.begin(),
            basis.row_indices.end());
        col_starts_.assign(
            basis.col_starts.begin(),
            basis.col_starts.end());

        dCreate_CompCol_Matrix(
            &a_,
            basis.num_rows,
            basis.num_cols,
            static_cast<int_t>(values_.size()),
            values_.data(),
            row_indices_.data(),
            col_starts_.data(),
            SLU_NC,
            SLU_D,
            SLU_GE);
        has_a_ = true;

        perm_c_.assign(
            basis.num_cols > 0 ? static_cast<std::size_t>(basis.num_cols) : 0U,
            0);
        perm_r_.assign(
            basis.num_rows > 0 ? static_cast<std::size_t>(basis.num_rows) : 0U,
            0);
        etree_.assign(
            basis.num_cols > 0 ? static_cast<std::size_t>(basis.num_cols) : 0U,
            0);

        get_perm_c(
            static_cast<int>(options_.ColPerm),
            &a_,
            perm_c_.data());
        sp_preorder(
            &options_,
            &a_,
            perm_c_.data(),
            etree_.data(),
            &ac_);
        has_ac_ = true;

        int_t info = 0;
        dgstrf(
            &options_,
            &ac_,
            sp_ienv(2),
            sp_ienv(1),
            etree_.data(),
            nullptr,
            0,
            perm_c_.data(),
            perm_r_.data(),
            &l_factor_,
            &u_factor_,
            &glu_,
            &stat_,
            &info);
        if (info != 0) {
            clear();
            return false;
        }
        has_l_factor_ = true;
        has_u_factor_ = true;
        return true;
    }

    int dimension() const { return has_l_factor_ ? static_cast<int>(l_factor_.nrow) : 0; }

    const std::vector<int>& perm_c() const { return perm_c_; }
    const std::vector<int>& perm_r() const { return perm_r_; }
    const SuperMatrix& l_factor() const { return l_factor_; }
    const SuperMatrix& u_factor() const { return u_factor_; }

private:
    void clear() {
        if (has_l_factor_) {
            Destroy_SuperNode_Matrix(&l_factor_);
            has_l_factor_ = false;
        }
        if (has_u_factor_) {
            Destroy_CompCol_Matrix(&u_factor_);
            has_u_factor_ = false;
        }
        if (has_ac_) {
            if (ac_.Stype == SLU_NCP) {
                Destroy_CompCol_Permuted(&ac_);
            } else {
                Destroy_SuperMatrix_Store(&ac_);
            }
            has_ac_ = false;
        }
        if (has_a_) {
            Destroy_SuperMatrix_Store(&a_);
            has_a_ = false;
        }
        values_.clear();
        row_indices_.clear();
        col_starts_.clear();
        perm_c_.clear();
        perm_r_.clear();
        etree_.clear();
    }

    superlu_options_t options_{};
    mutable SuperLUStat_t stat_{};
    GlobalLU_t glu_{};

    SuperMatrix a_{};
    SuperMatrix ac_{};
    SuperMatrix l_factor_{};
    SuperMatrix u_factor_{};
    bool has_a_ = false;
    bool has_ac_ = false;
    bool has_l_factor_ = false;
    bool has_u_factor_ = false;

    std::vector<double> values_;
    std::vector<int_t> row_indices_;
    std::vector<int_t> col_starts_;
    std::vector<int> perm_c_;
    std::vector<int> perm_r_;
    std::vector<int> etree_;
};

CscMatrix extract_lower_factor(const SuperMatrix& l_factor) {
    CscMatrix lower;
    lower.num_rows = static_cast<Index>(l_factor.nrow);
    lower.num_cols = static_cast<Index>(l_factor.ncol);
    lower.col_starts.clear();
    lower.col_starts.reserve(
        lower.num_cols >= 0 ? static_cast<std::size_t>(lower.num_cols) + 1U : 0U);
    lower.col_starts.push_back(0);

    const auto* store = static_cast<const SCformat*>(l_factor.Store);
    const auto* nzval = static_cast<const double*>(store->nzval);

    const int supernode_count = store->nsuper + 1;
    for (int supernode = 0; supernode < supernode_count; ++supernode) {
        const Index col_begin = static_cast<Index>(store->sup_to_col[supernode]);
        const Index col_end = static_cast<Index>(store->sup_to_col[supernode + 1]);
        const int_t row_begin = store->rowind_colptr[col_begin];
        const int_t row_end = store->rowind_colptr[col_end];
        const int_t row_count = row_end - row_begin;

        for (Index col = col_begin; col < col_end; ++col) {
            lower.row_indices.push_back(col);
            lower.elements.push_back(1.0);

            const int_t nz_begin = store->nzval_colptr[col];
            const int_t nz_count = store->nzval_colptr[col + 1] - nz_begin;
            const int_t limit = std::min(row_count, nz_count);
            for (int_t k = 0; k < limit; ++k) {
                const Index row = static_cast<Index>(store->rowind[row_begin + k]);
                const double value = nzval[nz_begin + k];
                if (row > col && std::abs(value) > kZeroTolerance) {
                    lower.row_indices.push_back(row);
                    lower.elements.push_back(value);
                }
            }
            lower.col_starts.push_back(
                static_cast<Index>(lower.elements.size()));
        }
    }
    return lower;
}

CscMatrix extract_upper_factor(
    const SuperMatrix& l_factor,
    const SuperMatrix& u_factor) {
    const Index dimension = static_cast<Index>(l_factor.ncol);
    std::vector<std::vector<std::pair<Index, double>>> by_column(
        dimension > 0 ? static_cast<std::size_t>(dimension) : 0U);

    const auto* l_store = static_cast<const SCformat*>(l_factor.Store);
    const auto* l_values = static_cast<const double*>(l_store->nzval);
    const int supernode_count = l_store->nsuper + 1;

    for (int supernode = 0; supernode < supernode_count; ++supernode) {
        const Index col_begin = static_cast<Index>(l_store->sup_to_col[supernode]);
        const Index col_end = static_cast<Index>(l_store->sup_to_col[supernode + 1]);
        const int_t row_begin = l_store->rowind_colptr[col_begin];
        const int_t row_end = l_store->rowind_colptr[col_end];
        const int_t row_count = row_end - row_begin;

        for (Index col = col_begin; col < col_end; ++col) {
            const int_t nz_begin = l_store->nzval_colptr[col];
            const int_t nz_count = l_store->nzval_colptr[col + 1] - nz_begin;
            const int_t limit = std::min(row_count, nz_count);
            for (int_t k = 0; k < limit; ++k) {
                const Index row = static_cast<Index>(l_store->rowind[row_begin + k]);
                const double value = l_values[nz_begin + k];
                if (row <= col && std::abs(value) > kZeroTolerance) {
                    by_column[static_cast<std::size_t>(col)].push_back({row, value});
                }
            }
        }
    }

    const auto* u_store = static_cast<const NCformat*>(u_factor.Store);
    const auto* u_values = static_cast<const double*>(u_store->nzval);
    for (Index col = 0; col < dimension; ++col) {
        const int_t begin = u_store->colptr[col];
        const int_t end = u_store->colptr[col + 1];
        for (int_t p = begin; p < end; ++p) {
            const Index row = static_cast<Index>(u_store->rowind[p]);
            const double value = u_values[p];
            if (std::abs(value) > kZeroTolerance) {
                by_column[static_cast<std::size_t>(col)].push_back({row, value});
            }
        }
    }

    CscMatrix upper;
    upper.num_rows = dimension;
    upper.num_cols = dimension;
    upper.col_starts.clear();
    upper.col_starts.reserve(
        dimension >= 0 ? static_cast<std::size_t>(dimension) + 1U : 0U);
    upper.col_starts.push_back(0);

    for (auto& column : by_column) {
        std::sort(
            column.begin(),
            column.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

        for (std::size_t i = 0; i < column.size(); ++i) {
            const Index row = column[i].first;
            double value = column[i].second;
            while (i + 1 < column.size() && column[i + 1].first == row) {
                ++i;
                value += column[i].second;
            }
            if (std::abs(value) > kZeroTolerance) {
                upper.row_indices.push_back(row);
                upper.elements.push_back(value);
            }
        }
        upper.col_starts.push_back(
            static_cast<Index>(upper.elements.size()));
    }
    return upper;
}

}  // namespace

class LpFactor::Impl {
public:
    Impl(SolverOptions options, IndexedVectorPool* shared_pool)
        : options_(std::move(options)),
          shared_pool_(shared_pool),
          superlu_(std::make_unique<SuperLuFactorization>()) {}

    bool refactorize(
        const CscMatrix& active_matrix,
        const std::vector<Index>& basis) {
        clear_eta_state();

        const Index dimension = active_matrix.num_rows;
        if (dimension < 0 ||
            active_matrix.num_cols < 0 ||
            static_cast<Index>(basis.size()) != dimension) {
            factorized_ = false;
            return false;
        }

        std::vector<char> seen(
            active_matrix.num_cols > 0
                ? static_cast<std::size_t>(active_matrix.num_cols)
                : 0U,
            0);

        basis_matrix_ = CscMatrix{};
        basis_matrix_.num_rows = dimension;
        basis_matrix_.num_cols = dimension;
        basis_matrix_.col_starts.clear();
        basis_matrix_.col_starts.reserve(
            dimension >= 0 ? static_cast<std::size_t>(dimension) + 1U : 0U);
        basis_matrix_.col_starts.push_back(0);

        for (Index basis_col = 0; basis_col < dimension; ++basis_col) {
            const Index active_col = basis[static_cast<std::size_t>(basis_col)];
            if (active_col < 0 || active_col >= active_matrix.num_cols) {
                factorized_ = false;
                return false;
            }
            if (seen[static_cast<std::size_t>(active_col)] != 0) {
                factorized_ = false;
                return false;
            }
            seen[static_cast<std::size_t>(active_col)] = 1;

            const ColumnView column = active_matrix.column(active_col);
            for (Index i = 0; i < column.nnz; ++i) {
                const Index row = column.rows[static_cast<std::size_t>(i)];
                const double value = column.values[static_cast<std::size_t>(i)];
                if (row < 0 || row >= dimension) {
                    factorized_ = false;
                    return false;
                }
                if (std::abs(value) > kZeroTolerance) {
                    basis_matrix_.row_indices.push_back(row);
                    basis_matrix_.elements.push_back(value);
                }
            }
            basis_matrix_.col_starts.push_back(
                static_cast<Index>(basis_matrix_.elements.size()));
        }

        if (!superlu_->factorize(basis_matrix_)) {
            factorized_ = false;
            lower_factor_ = CscMatrix{};
            upper_factor_ = CscMatrix{};
            force_refactor_ = true;
            return false;
        }

        lower_factor_ = extract_lower_factor(superlu_->l_factor());
        upper_factor_ =
            extract_upper_factor(superlu_->l_factor(), superlu_->u_factor());
        lower_factor_transpose_ = lower_factor_.transpose();
        upper_factor_transpose_ = upper_factor_.transpose();
        lower_diagonal_ = extract_diagonal(lower_factor_);
        upper_diagonal_ = extract_diagonal(upper_factor_);
        perm_c_ = superlu_->perm_c();
        perm_r_ = superlu_->perm_r();
        inverse_perm_c_ = inverse_position_permutation(perm_c_);
        inverse_perm_r_ = inverse_position_permutation(perm_r_);

        initialize_workspaces(dimension);
        factorized_ = true;
        force_refactor_ = false;
        numerical_error_ = 0.0;
        return true;
    }

    void ftran(IndexedVector& rhs) const {
        if (!factorized_) {
            return;
        }

        const Index dimension = basis_matrix_.num_rows;
        copy_indexed(rhs, dimension, kZeroTolerance, original_rhs_);
        permute_to_positions(
            rhs,
            perm_r_,
            dimension,
            kZeroTolerance,
            permuted_rhs_);
        if (!forward_solve_lower_csc(
                lower_factor_,
                lower_diagonal_,
                *permuted_rhs_,
                kZeroTolerance,
                solve_work_) ||
            !backward_solve_upper_csc(
                upper_factor_,
                upper_diagonal_,
                *solve_work_,
                kZeroTolerance,
                permuted_rhs_)) {
            force_refactor_ = true;
            return;
        }
        permute_from_positions(
            *permuted_rhs_,
            inverse_perm_c_,
            dimension,
            kZeroTolerance,
            solve_work_);
        for (const EtaMatrix& eta : eta_file_) {
            if (!solve_eta_forward(eta, solve_work_, kZeroTolerance)) {
                force_refactor_ = true;
                return;
            }
        }
        rhs = *solve_work_;

        const double residual = ftran_residual_norm(rhs);
        numerical_error_ = std::max(numerical_error_, residual);
        if (options_.refactorization_error_tolerance > 0.0 &&
            residual >= options_.refactorization_error_tolerance) {
            force_refactor_ = true;
        }
    }

    void btran(IndexedVector& rhs) const {
        if (!factorized_) {
            return;
        }

        const Index dimension = basis_matrix_.num_rows;
        copy_indexed(rhs, dimension, kZeroTolerance, original_rhs_);
        copy_indexed(rhs, dimension, kZeroTolerance, solve_work_);

        for (auto iter = eta_file_.rbegin(); iter != eta_file_.rend(); ++iter) {
            if (!solve_eta_transpose(*iter, solve_work_, kZeroTolerance)) {
                force_refactor_ = true;
                return;
            }
        }

        permute_to_positions(
            *solve_work_,
            perm_c_,
            dimension,
            kZeroTolerance,
            permuted_rhs_);
        if (!forward_solve_lower_csc(
                upper_factor_transpose_,
                upper_diagonal_,
                *permuted_rhs_,
                kZeroTolerance,
                solve_work_) ||
            !backward_solve_upper_csc(
                lower_factor_transpose_,
                lower_diagonal_,
                *solve_work_,
                kZeroTolerance,
                permuted_rhs_)) {
            force_refactor_ = true;
            return;
        }
        permute_from_positions(
            *permuted_rhs_,
            inverse_perm_r_,
            dimension,
            kZeroTolerance,
            solve_work_);
        rhs = *solve_work_;

        const double residual = btran_residual_norm(rhs);
        numerical_error_ = std::max(numerical_error_, residual);
        if (options_.refactorization_error_tolerance > 0.0 &&
            residual >= options_.refactorization_error_tolerance) {
            force_refactor_ = true;
        }
    }

    void update_eta(Index pivot_row, const IndexedVector& eta_vector) {
        const Index dimension = basis_matrix_.num_rows;
        if (!factorized_ || pivot_row < 0 || pivot_row >= dimension) {
            force_refactor_ = true;
            return;
        }

        EtaMatrix eta;
        eta.pivot_row = pivot_row;
        copy_indexed(
            eta_vector,
            dimension,
            kZeroTolerance,
            &eta.eta_vector);

        const double pivot = eta_pivot(eta);
        if (!std::isfinite(pivot) || std::abs(pivot) <= kZeroTolerance) {
            force_refactor_ = true;
        }

        eta_total_off_pivot_nnz_ +=
            eta_off_pivot_nnz(eta.eta_vector, pivot_row);
        max_eta_density_ =
            std::max(max_eta_density_, eta_density(eta.eta_vector, pivot_row));
        eta_file_.push_back(std::move(eta));
    }

    bool needs_refactor() const {
        if (!factorized_ || force_refactor_) {
            return true;
        }
        if (options_.eta_refactor_frequency > 0 &&
            eta_file_.size() >= options_.eta_refactor_frequency) {
            return true;
        }
        if (options_.eta_density_threshold > 0.0 &&
            max_observed_eta_density() >= options_.eta_density_threshold) {
            return true;
        }
        if (options_.refactorization_error_tolerance > 0.0 &&
            numerical_error_ >= options_.refactorization_error_tolerance) {
            return true;
        }
        return false;
    }

    std::size_t eta_count() const { return eta_file_.size(); }

private:
    void initialize_workspaces(Index dimension) {
        if (shared_pool_ != nullptr &&
            shared_pool_->dimension() == dimension &&
            shared_pool_->size() >= kFactorWorkspaceSlots) {
            workspace_pool_ = shared_pool_;
        } else {
            owned_pool_.reset(dimension, kFactorWorkspaceSlots);
            workspace_pool_ = &owned_pool_;
        }

        original_rhs_ = &workspace_pool_->acquire(kOriginalRhsSlot);
        permuted_rhs_ = &workspace_pool_->acquire(kPermutedRhsSlot);
        solve_work_ = &workspace_pool_->acquire(kSolveWorkSlot);

        prepare_workspace(original_rhs_, dimension);
        prepare_workspace(permuted_rhs_, dimension);
        prepare_workspace(solve_work_, dimension);
    }

    void clear_eta_state() {
        eta_file_.clear();
        eta_total_off_pivot_nnz_ = 0;
        max_eta_density_ = 0.0;
        numerical_error_ = 0.0;
        force_refactor_ = true;
    }

    std::vector<double> current_basis_times(
        const std::vector<double>& x) const {
        std::vector<double> transformed(x);
        for (const EtaMatrix& eta : eta_file_) {
            apply_eta_matrix(eta, &transformed);
        }
        return multiply_csc_dense(basis_matrix_, transformed);
    }

    std::vector<double> current_basis_transpose_times(
        const std::vector<double>& x) const {
        std::vector<double> transformed =
            multiply_csc_transpose_dense(basis_matrix_, x);
        for (const EtaMatrix& eta : eta_file_) {
            apply_eta_transpose_matrix(eta, &transformed);
        }
        return transformed;
    }

    double ftran_residual_norm(const IndexedVector& solution) const {
        const std::vector<double> x =
            dense_from_indexed(solution, basis_matrix_.num_rows);
        const std::vector<double> rhs =
            dense_from_indexed(*original_rhs_, basis_matrix_.num_rows);
        return residual_norm(current_basis_times(x), rhs);
    }

    double btran_residual_norm(const IndexedVector& solution) const {
        const std::vector<double> x =
            dense_from_indexed(solution, basis_matrix_.num_rows);
        const std::vector<double> rhs =
            dense_from_indexed(*original_rhs_, basis_matrix_.num_rows);
        return residual_norm(current_basis_transpose_times(x), rhs);
    }

    double max_observed_eta_density() const {
        const Index dimension = basis_matrix_.num_rows;
        if (eta_file_.empty() || dimension <= 1) {
            return max_eta_density_;
        }
        const double average_density =
            static_cast<double>(eta_total_off_pivot_nnz_) /
            static_cast<double>(eta_file_.size() * (dimension - 1));
        return std::max(max_eta_density_, average_density);
    }

    SolverOptions options_;
    IndexedVectorPool owned_pool_;
    IndexedVectorPool* shared_pool_ = nullptr;
    IndexedVectorPool* workspace_pool_ = nullptr;
    std::unique_ptr<SuperLuFactorization> superlu_;

    CscMatrix basis_matrix_;
    CscMatrix lower_factor_;
    CscMatrix upper_factor_;
    CscMatrix lower_factor_transpose_;
    CscMatrix upper_factor_transpose_;
    std::vector<double> lower_diagonal_;
    std::vector<double> upper_diagonal_;
    std::vector<int> perm_c_;
    std::vector<int> perm_r_;
    std::vector<Index> inverse_perm_c_;
    std::vector<Index> inverse_perm_r_;
    std::vector<EtaMatrix> eta_file_;
    std::size_t eta_total_off_pivot_nnz_ = 0;
    double max_eta_density_ = 0.0;

    mutable IndexedVector* original_rhs_ = nullptr;
    mutable IndexedVector* permuted_rhs_ = nullptr;
    mutable IndexedVector* solve_work_ = nullptr;
    mutable double numerical_error_ = 0.0;
    mutable bool force_refactor_ = true;
    bool factorized_ = false;
};

LpFactor::LpFactor(SolverOptions options, IndexedVectorPool* shared_pool)
    : impl_(std::make_unique<Impl>(std::move(options), shared_pool)) {}

LpFactor::~LpFactor() = default;
LpFactor::LpFactor(LpFactor&&) noexcept = default;
LpFactor& LpFactor::operator=(LpFactor&&) noexcept = default;

bool LpFactor::refactorize(
    const CscMatrix& active_matrix,
    const std::vector<Index>& basis) {
    return impl_->refactorize(active_matrix, basis);
}

void LpFactor::ftran(IndexedVector& rhs) const { impl_->ftran(rhs); }

void LpFactor::btran(IndexedVector& rhs) const { impl_->btran(rhs); }

void LpFactor::update_eta(Index pivot_row, const IndexedVector& eta_vector) {
    impl_->update_eta(pivot_row, eta_vector);
}

bool LpFactor::needs_refactor() const { return impl_->needs_refactor(); }

std::size_t LpFactor::eta_count() const { return impl_->eta_count(); }

}  // namespace lpsolver
