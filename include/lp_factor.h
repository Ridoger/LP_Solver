#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "lpsolver/lp_data.h"
#include "lpsolver/types.h"

namespace lpsolver {

struct EtaMatrix {
    Index pivot_row = -1;
    IndexedVector eta_vector;
};

class LpFactor {
public:
    explicit LpFactor(
        SolverOptions options = {},
        IndexedVectorPool* shared_pool = nullptr);
    ~LpFactor();

    LpFactor(const LpFactor&) = delete;
    LpFactor& operator=(const LpFactor&) = delete;
    LpFactor(LpFactor&&) noexcept;
    LpFactor& operator=(LpFactor&&) noexcept;

    bool refactorize(
        const CscMatrix& active_matrix,
        const std::vector<Index>& basis);
    void ftran(IndexedVector& rhs) const;
    void btran(IndexedVector& rhs) const;
    void update_eta(Index pivot_row, const IndexedVector& eta_vector);
    bool needs_refactor() const;
    std::size_t eta_count() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lpsolver
