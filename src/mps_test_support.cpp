#include "lpsolver/mps_test_support.h"

#include "lpsolver/mps_parser.h"
#include "lpsolver/solver.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace lpsolver {
namespace {

std::string_view status_name(SolveStatus status) {
    switch (status) {
        case SolveStatus::kOptimal:
            return "optimal";
        case SolveStatus::kInfeasible:
            return "infeasible";
        case SolveStatus::kUnbounded:
            return "unbounded";
        case SolveStatus::kIterationLimit:
            return "iteration_limit";
        case SolveStatus::kError:
            return "error";
    }

    return "unknown";
}

std::string trim(std::string_view text) {
    std::size_t first = 0;
    while (first < text.size() &&
           std::isspace(static_cast<unsigned char>(text[first])) != 0) {
        ++first;
    }

    std::size_t last = text.size();
    while (last > first &&
           std::isspace(static_cast<unsigned char>(text[last - 1])) != 0) {
        --last;
    }

    return std::string(text.substr(first, last - first));
}

std::optional<double> parse_numeric_token(const std::string& token) {
    try {
        std::size_t parsed = 0;
        const double value = std::stod(token, &parsed);
        if (parsed == token.size()) {
            return value;
        }
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

bool objectives_match(
    const double actual,
    const double expected,
    double* absolute_error,
    double* relative_error) {
    *absolute_error = std::fabs(actual - expected);
    const double scale = std::max(1.0, std::fabs(expected));
    *relative_error = *absolute_error / scale;
    return *absolute_error <= 1e-6 || *relative_error <= 1e-5;
}

}  // namespace

std::unordered_map<std::string, double> load_reference_values(
    const std::filesystem::path& path) {
    std::unordered_map<std::string, double> values;
    std::ifstream input(path);
    if (!input) {
        return values;
    }

    bool in_table = false;
    for (std::string line; std::getline(input, line);) {
        const std::string stripped = trim(line);
        if (stripped.empty()) {
            continue;
        }
        if (!in_table) {
            if (stripped == "PROBLEM SUMMARY TABLE") {
                in_table = true;
            }
            continue;
        }
        if (stripped.find("BOUND-TYPE TABLE") != std::string::npos) {
            break;
        }
        if (stripped.rfind("Name", 0) == 0 || stripped.find("-----") != std::string::npos) {
            continue;
        }

        std::istringstream iss(stripped);
        std::vector<std::string> tokens;
        for (std::string token; iss >> token;) {
            tokens.push_back(token);
        }
        if (tokens.empty()) {
            continue;
        }

        std::optional<double> objective;
        for (auto it = tokens.rbegin(); it != tokens.rend(); ++it) {
            objective = parse_numeric_token(*it);
            if (objective.has_value()) {
                break;
            }
        }
        if (!objective.has_value()) {
            continue;
        }

        values.emplace(normalize_problem_name(tokens.front()), *objective);
    }

    return values;
}

bool supported_mps_extension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return extension == ".mps";
}

bool compressed_extension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return extension == ".emps";
}

std::vector<std::filesystem::path> collect_mps_files(const std::filesystem::path& root) {
    std::vector<std::filesystem::path> files;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(root)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        if (supported_mps_extension(entry.path())) {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());
    return files;
}

CaseResult run_case(
    const std::filesystem::path& path,
    const std::unordered_map<std::string, double>& reference_values,
    const SolverOptions& options) {
    CaseResult result;
    result.path = path;
    result.problem_name = normalize_problem_name(path.filename().string());

    const auto started = std::chrono::steady_clock::now();
    try {
        const StandardizedLp standardized = load_mps_as_standard_model(path);
        result.problem_name = normalize_problem_name(standardized.problem_name);
        result.original_rows = standardized.original_rows;
        result.original_cols = standardized.original_cols;
        result.standard_rows = standardized.model.num_rows();
        result.standard_cols = standardized.model.num_cols();

        const auto ref_it = reference_values.find(normalize_problem_name(path.filename().string()));
        if (ref_it != reference_values.end()) {
            result.expected_objective = ref_it->second;
        }

        LpSolver solver(options);
        const Solution solution = solver.solve(standardized.model);
        result.status = solution.status;
        result.objective_value = solution.objective_value + standardized.objective_offset;

        if (result.expected_objective.has_value() &&
            result.status == SolveStatus::kOptimal) {
            result.matches_reference = objectives_match(
                result.objective_value,
                *result.expected_objective,
                &result.absolute_error,
                &result.relative_error);
        }
    } catch (const std::exception& error) {
        result.status = SolveStatus::kError;
        result.error_message = error.what();
    }

    const auto finished = std::chrono::steady_clock::now();
    result.elapsed_seconds =
        std::chrono::duration<double>(finished - started).count();
    return result;
}

int run_single_mps_file(
    const std::filesystem::path& path,
    const SolverOptions& options) {
    std::unordered_map<std::string, double> reference_values;
    const std::filesystem::path readme = path.parent_path() / "README.netlib";
    if (std::filesystem::exists(readme)) {
        reference_values = load_reference_values(readme);
    }

    const CaseResult result = run_case(path, reference_values, options);
    print_case_result(result);

    if (result.expected_objective.has_value()) {
        return result.status == SolveStatus::kOptimal && result.matches_reference ? 0 : 1;
    }
    return result.status == SolveStatus::kOptimal ? 0 : 1;
}

void print_case_result(const CaseResult& result) {
    std::cout << std::left << std::setw(16) << result.path.filename().string()
              << std::setw(18) << result.problem_name
              << std::setw(16) << status_name(result.status)
              << "obj=" << std::setw(16) << std::setprecision(10)
              << std::defaultfloat << result.objective_value
              << " dims=" << result.original_rows << "x" << result.original_cols
              << " -> " << result.standard_rows << "x" << result.standard_cols
              << " time=" << std::fixed << std::setprecision(3)
              << result.elapsed_seconds << "s";

    if (result.expected_objective.has_value()) {
        std::cout << " ref=" << std::defaultfloat << std::setprecision(10)
                  << *result.expected_objective;
        if (result.status == SolveStatus::kOptimal) {
            std::cout << " relerr=" << std::scientific << std::setprecision(3)
                      << result.relative_error
                      << (result.matches_reference ? " PASS" : " FAIL");
        } else {
            std::cout << " FAIL";
        }
    }

    if (!result.error_message.empty()) {
        std::cout << " error=\"" << result.error_message << "\"";
    }

    std::cout << std::endl;
}

}  // namespace lpsolver
