#include "lpsolver/lp_data.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lpsolver {
namespace {

Index checked_index_cast(std::size_t value, const char* context) {
    if (value > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
        throw std::overflow_error(context);
    }
    return static_cast<Index>(value);
}

void validate_dimension(Index dimension, const char* context) {
    if (dimension < 0) {
        throw std::invalid_argument(context);
    }
}

void validate_index(Index index, Index upper_bound, const char* context) {
    if (index < 0 || index >= upper_bound) {
        throw std::out_of_range(context);
    }
}

void validate_vector_size(
    std::size_t actual,
    Index expected,
    const char* context) {
    if (actual != static_cast<std::size_t>(expected)) {
        throw std::invalid_argument(context);
    }
}

void validate_csc_shape(
    Index rows,
    Index cols,
    const std::vector<double>& elements,
    const std::vector<Index>& row_indices,
    const std::vector<Index>& col_starts) {
    validate_dimension(rows, "CscMatrix rows must be non-negative");
    validate_dimension(cols, "CscMatrix cols must be non-negative");

    if (elements.size() != row_indices.size()) {
        throw std::invalid_argument(
            "CscMatrix elements and row_indices sizes must match");
    }

    validate_vector_size(
        col_starts.size(),
        cols + 1,
        "CscMatrix col_starts size must be num_cols + 1");

    if (col_starts.empty()) {
        throw std::invalid_argument("CscMatrix col_starts must not be empty");
    }

    if (col_starts.front() != 0) {
        throw std::invalid_argument("CscMatrix col_starts must start at 0");
    }

    const Index matrix_nnz = checked_index_cast(
        elements.size(),
        "CscMatrix nnz exceeds Index range");

    if (col_starts.back() != matrix_nnz) {
        throw std::invalid_argument(
            "CscMatrix col_starts back must equal nnz");
    }

    for (Index col = 0; col < cols; ++col) {
        const Index start = col_starts[col];
        const Index end = col_starts[col + 1];
        if (start < 0 || end < start || end > matrix_nnz) {
            throw std::invalid_argument(
                "CscMatrix col_starts must be monotone within [0, nnz]");
        }

        Index previous_row = -1;
        for (Index position = start; position < end; ++position) {
            const Index row = row_indices[static_cast<std::size_t>(position)];
            validate_index(row, rows, "CscMatrix row index out of range");
            if (row <= previous_row) {
                throw std::invalid_argument(
                    "CscMatrix rows must be strictly increasing within columns");
            }
            previous_row = row;
        }
    }
}

}  // namespace

CscMatrix::CscMatrix(
    Index rows,
    Index cols,
    std::vector<double> values,
    std::vector<Index> row_ids,
    std::vector<Index> starts)
    : num_rows(rows),
      num_cols(cols),
      elements(std::move(values)),
      row_indices(std::move(row_ids)),
      col_starts(std::move(starts)) {
    validate_csc_shape(num_rows, num_cols, elements, row_indices, col_starts);
}

bool CscMatrix::empty() const {
    return elements.empty();
}

Index CscMatrix::nnz() const {
    return checked_index_cast(elements.size(), "CscMatrix nnz exceeds Index range");
}

ColumnView CscMatrix::column(Index col) const {
    validate_index(col, num_cols, "CscMatrix column out of range");

    const Index start = col_starts[static_cast<std::size_t>(col)];
    const Index end = col_starts[static_cast<std::size_t>(col + 1)];
    const Index length = end - start;
    if (length == 0) {
        return {};
    }

    return {
        elements.data() + start,
        row_indices.data() + start,
        length,
    };
}

CscMatrix CscMatrix::transpose() const {
    std::vector<Index> row_counts(static_cast<std::size_t>(num_rows), 0);
    for (Index row : row_indices) {
        ++row_counts[static_cast<std::size_t>(row)];
    }

    std::vector<Index> starts(static_cast<std::size_t>(num_rows + 1), 0);
    for (Index row = 0; row < num_rows; ++row) {
        starts[static_cast<std::size_t>(row + 1)] =
            starts[static_cast<std::size_t>(row)] +
            row_counts[static_cast<std::size_t>(row)];
    }

    std::vector<double> transposed_elements(elements.size(), 0.0);
    std::vector<Index> transposed_rows(row_indices.size(), 0);
    std::vector<Index> next_position = starts;

    for (Index col = 0; col < num_cols; ++col) {
        const ColumnView view = column(col);
        for (Index offset = 0; offset < view.nnz; ++offset) {
            const Index row = view.rows[offset];
            const Index write = next_position[static_cast<std::size_t>(row)]++;
            transposed_elements[static_cast<std::size_t>(write)] =
                view.values[offset];
            transposed_rows[static_cast<std::size_t>(write)] = col;
        }
    }

    return CscMatrix(
        num_cols,
        num_rows,
        std::move(transposed_elements),
        std::move(transposed_rows),
        std::move(starts));
}

std::vector<double> CscMatrix::multiply_dense(const std::vector<double>& x) const {
    validate_vector_size(
        x.size(),
        num_cols,
        "CscMatrix multiply_dense input size must equal num_cols");

    std::vector<double> result(static_cast<std::size_t>(num_rows), 0.0);
    for (Index col = 0; col < num_cols; ++col) {
        const double scale = x[static_cast<std::size_t>(col)];
        if (scale == 0.0) {
            continue;
        }

        const ColumnView view = column(col);
        for (Index offset = 0; offset < view.nnz; ++offset) {
            result[static_cast<std::size_t>(view.rows[offset])] +=
                view.values[offset] * scale;
        }
    }

    return result;
}

CscMatrix CscMatrix::from_triplets(
    Index rows,
    Index cols,
    const std::vector<Triplet>& triplets) {
    validate_dimension(rows, "CscMatrix rows must be non-negative");
    validate_dimension(cols, "CscMatrix cols must be non-negative");

    std::vector<Triplet> sorted = triplets;
    std::sort(
        sorted.begin(),
        sorted.end(),
        [](const Triplet& lhs, const Triplet& rhs) {
            return std::tie(lhs.col, lhs.row) < std::tie(rhs.col, rhs.row);
        });

    std::vector<Triplet> merged;
    merged.reserve(sorted.size());

    for (const Triplet& entry : sorted) {
        validate_index(entry.row, rows, "Triplet row index out of range");
        validate_index(entry.col, cols, "Triplet col index out of range");

        if (!merged.empty() &&
            merged.back().row == entry.row &&
            merged.back().col == entry.col) {
            merged.back().value += entry.value;
            continue;
        }

        merged.push_back(entry);
    }

    std::vector<double> elements;
    std::vector<Index> row_indices;
    std::vector<Index> starts(static_cast<std::size_t>(cols + 1), 0);

    elements.reserve(merged.size());
    row_indices.reserve(merged.size());

    Index current_col = 0;
    for (const Triplet& entry : merged) {
        while (current_col < entry.col) {
            starts[static_cast<std::size_t>(current_col + 1)] =
                checked_index_cast(
                    elements.size(),
                    "CscMatrix nnz exceeds Index range");
            ++current_col;
        }

        if (entry.value != 0.0) {
            elements.push_back(entry.value);
            row_indices.push_back(entry.row);
        }
    }

    while (current_col < cols) {
        starts[static_cast<std::size_t>(current_col + 1)] =
            checked_index_cast(elements.size(), "CscMatrix nnz exceeds Index range");
        ++current_col;
    }

    return CscMatrix(
        rows,
        cols,
        std::move(elements),
        std::move(row_indices),
        std::move(starts));
}

LpModel::LpModel(
    CscMatrix matrix,
    std::vector<double> rhs,
    std::vector<double> objective)
    : matrix_(std::move(matrix)),
      rhs_(std::move(rhs)),
      objective_(std::move(objective)) {
    validate_vector_size(
        rhs_.size(),
        matrix_.num_rows,
        "LpModel rhs size must equal matrix num_rows");
    validate_vector_size(
        objective_.size(),
        matrix_.num_cols,
        "LpModel objective size must equal matrix num_cols");
}

Index LpModel::num_rows() const {
    return matrix_.num_rows;
}

Index LpModel::num_cols() const {
    return matrix_.num_cols;
}

const CscMatrix& LpModel::matrix() const {
    return matrix_;
}

const std::vector<double>& LpModel::rhs() const {
    return rhs_;
}

const std::vector<double>& LpModel::objective() const {
    return objective_;
}

double LpModel::max_abs_objective() const {
    double max_abs = 0.0;
    for (double value : objective_) {
        max_abs = std::max(max_abs, std::abs(value));
    }
    return max_abs;
}

IndexedVector::IndexedVector(Index dimension)
    : elements(),
      indices(),
      nnz(0) {
    reset(dimension);
}

Index IndexedVector::dimension() const {
    return checked_index_cast(elements.size(), "IndexedVector dimension exceeds Index range");
}

void IndexedVector::reset(Index dimension) {
    validate_dimension(dimension, "IndexedVector dimension must be non-negative");
    if (dimension == this->dimension()) {
        clear();
        return;
    }

    elements.assign(static_cast<std::size_t>(dimension), 0.0);
    indices.assign(static_cast<std::size_t>(dimension), 0);
    nnz = 0;
}

void IndexedVector::clear() {
    for (Index i = 0; i < nnz; ++i) {
        elements[static_cast<std::size_t>(indices[static_cast<std::size_t>(i)])] = 0.0;
    }
    nnz = 0;
}

double IndexedVector::value(Index index) const {
    validate_index(index, dimension(), "IndexedVector index out of range");
    return elements[static_cast<std::size_t>(index)];
}

void IndexedVector::set(Index index, double value) {
    validate_index(index, dimension(), "IndexedVector index out of range");

    const auto element_position = static_cast<std::size_t>(index);
    const double current = elements[element_position];
    if (current == value) {
        return;
    }

    if (current == 0.0 && value != 0.0) {
        indices[static_cast<std::size_t>(nnz++)] = index;
        elements[element_position] = value;
        return;
    }

    if (current != 0.0 && value == 0.0) {
        for (Index i = 0; i < nnz; ++i) {
            const auto slot = static_cast<std::size_t>(i);
            if (indices[slot] == index) {
                indices[slot] = indices[static_cast<std::size_t>(nnz - 1)];
                --nnz;
                break;
            }
        }
        elements[element_position] = 0.0;
        return;
    }

    elements[element_position] = value;
}

void IndexedVector::add(Index index, double delta) {
    validate_index(index, dimension(), "IndexedVector index out of range");
    if (delta == 0.0) {
        return;
    }

    set(index, elements[static_cast<std::size_t>(index)] + delta);
}

void IndexedVector::prune(double tolerance) {
    Index write = 0;
    for (Index read = 0; read < nnz; ++read) {
        const Index index = indices[static_cast<std::size_t>(read)];
        const double entry = elements[static_cast<std::size_t>(index)];
        if (std::abs(entry) <= tolerance) {
            elements[static_cast<std::size_t>(index)] = 0.0;
            continue;
        }

        indices[static_cast<std::size_t>(write++)] = index;
    }
    nnz = write;
}

IndexedVectorPool::IndexedVectorPool(Index dimension, std::size_t count) {
    reset(dimension, count);
}

void IndexedVectorPool::reset(Index dimension, std::size_t count) {
    validate_dimension(dimension, "IndexedVectorPool dimension must be non-negative");

    if (dimension_ == dimension && pool_.size() == count) {
        for (IndexedVector& vector : pool_) {
            vector.reset(dimension);
        }
        return;
    }

    dimension_ = dimension;
    pool_.clear();
    pool_.reserve(count);
    for (std::size_t slot = 0; slot < count; ++slot) {
        pool_.emplace_back(dimension_);
    }
}

IndexedVector& IndexedVectorPool::acquire(std::size_t slot) {
    if (slot >= pool_.size()) {
        throw std::out_of_range("IndexedVectorPool slot out of range");
    }
    return pool_[slot];
}

const IndexedVector& IndexedVectorPool::acquire(std::size_t slot) const {
    if (slot >= pool_.size()) {
        throw std::out_of_range("IndexedVectorPool slot out of range");
    }
    return pool_[slot];
}

std::size_t IndexedVectorPool::size() const {
    return pool_.size();
}

Index IndexedVectorPool::dimension() const {
    return dimension_;
}

}  // namespace lpsolver
