#pragma once

#include <filesystem>
#include <string>

#include "lpsolver/lp_data.h"

namespace lpsolver {

struct StandardizedLp {
    std::string problem_name;
    LpModel model;
    double objective_offset = 0.0;
    Index original_rows = 0;
    Index original_cols = 0;
};

StandardizedLp load_mps_as_standard_model(const std::filesystem::path& path);
std::string normalize_problem_name(std::string name);

}  // namespace lpsolver
