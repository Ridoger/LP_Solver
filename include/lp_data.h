#pragma once

#include <cstddef>
#include <vector>

#include "lpsolver/types.h"

namespace lpsolver {

struct Triplet {
    Index row = 0;
    Index col = 0;
    double value = 0.0;
};

struct ColumnView {
    const double* values = nullptr;
    const Index* rows = nullptr;
    Index nnz = 0;
};

struct CscMatrix {
    Index num_rows = 0;
    Index num_cols = 0;
    std::vector<double> elements;
    std::vector<Index> row_indices;
    std::vector<Index> col_starts;

    CscMatrix()
        : num_rows(0),
          num_cols(0),
          elements(),
          row_indices(),
          col_starts(1, 0) {}
    CscMatrix(
        Index rows,
        Index cols,
        std::vector<double> values,
        std::vector<Index> row_ids,
        std::vector<Index> starts);

    bool empty() const;
    Index nnz() const;
    ColumnView column(Index col) const;
    CscMatrix transpose() const;
    std::vector<double> multiply_dense(const std::vector<double>& x) const;

    static CscMatrix from_triplets(
        Index rows,
        Index cols,
        const std::vector<Triplet>& triplets);
};

class LpModel {
public:
    LpModel(CscMatrix matrix, std::vector<double> rhs, std::vector<double> objective);
    LpModel(const LpModel&) = default;
    LpModel(LpModel&&) noexcept = default;
    LpModel& operator=(const LpModel&) = delete;
    LpModel& operator=(LpModel&&) noexcept = delete;

    Index num_rows() const;
    Index num_cols() const;
    const CscMatrix& matrix() const;
    const std::vector<double>& rhs() const;
    const std::vector<double>& objective() const;
    double max_abs_objective() const;

private:
    CscMatrix matrix_;
    std::vector<double> rhs_;
    std::vector<double> objective_;
};

struct IndexedVector {
    std::vector<double> elements;
    std::vector<Index> indices;
    Index nnz = 0;

    explicit IndexedVector(Index dimension = 0);

    Index dimension() const;
    void reset(Index dimension);
    void clear();
    double value(Index index) const;
    void set(Index index, double value);
    void add(Index index, double delta);
    void prune(double tolerance);
};

class IndexedVectorPool {
public:
    IndexedVectorPool() = default;
    IndexedVectorPool(Index dimension, std::size_t count);

    void reset(Index dimension, std::size_t count);
    IndexedVector& acquire(std::size_t slot);
    const IndexedVector& acquire(std::size_t slot) const;
    std::size_t size() const;
    Index dimension() const;

private:
    Index dimension_ = 0;
    std::vector<IndexedVector> pool_;
};

}  // namespace lpsolver
