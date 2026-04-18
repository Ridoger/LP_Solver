#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "lpsolver/types.h"

namespace lpsolver {

struct CaseResult {
    std::filesystem::path path;
    std::string problem_name;
    SolveStatus status = SolveStatus::kError;
    double objective_value = 0.0;
    std::optional<double> expected_objective;
    double absolute_error = 0.0;
    double relative_error = 0.0;
    bool matches_reference = false;
    Index original_rows = 0;
    Index original_cols = 0;
    Index standard_rows = 0;
    Index standard_cols = 0;
    double elapsed_seconds = 0.0;
    std::string error_message;
};

std::unordered_map<std::string, double> load_reference_values(
    const std::filesystem::path& path);
bool supported_mps_extension(const std::filesystem::path& path);
bool compressed_extension(const std::filesystem::path& path);
std::vector<std::filesystem::path> collect_mps_files(
    const std::filesystem::path& root);
CaseResult run_case(
    const std::filesystem::path& path,
    const std::unordered_map<std::string, double>& reference_values,
    const SolverOptions& options);
int run_single_mps_file(
    const std::filesystem::path& path,
    const SolverOptions& options);
void print_case_result(const CaseResult& result);

}  // namespace lpsolver
