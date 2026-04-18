#include "lpsolver/mps_test_support.h"

#include <exception>
#include <filesystem>
#include <iostream>
namespace lpsolver {
namespace {

int run_dataset(const std::filesystem::path& root) {
    const auto reference_values = load_reference_values(root / "README.netlib");
    const std::vector<std::filesystem::path> files = collect_mps_files(root);

    std::size_t skipped = 0;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(root)) {
        if (entry.is_regular_file() && compressed_extension(entry.path())) {
            ++skipped;
        }
    }

    SolverOptions options;
    options.max_iterations = 20000;

    std::size_t optimal = 0;
    std::size_t matched = 0;
    std::size_t failed = 0;

    std::cout << "dataset: " << root.string() << std::endl;
    std::cout << "cases: " << files.size();
    if (skipped > 0) {
        std::cout << " (" << skipped << " compressed .emps skipped)";
    }
    std::cout << std::endl;

    for (const std::filesystem::path& file : files) {
        const CaseResult result = run_case(file, reference_values, options);
        print_case_result(result);

        if (result.status == SolveStatus::kOptimal) {
            ++optimal;
        }

        const bool has_reference = result.expected_objective.has_value();
        const bool passed =
            has_reference ? (result.status == SolveStatus::kOptimal &&
                             result.matches_reference)
                          : result.status == SolveStatus::kOptimal;
        if (passed) {
            if (has_reference) {
                ++matched;
            }
        } else {
            ++failed;
        }
    }

    std::cout << "summary: optimal=" << optimal
              << " matched=" << matched
              << " failed=" << failed << std::endl;
    return failed == 0 ? 0 : 1;
}

}  // namespace
}  // namespace lpsolver

int main(int argc, char** argv) {
    const std::filesystem::path target =
        argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path(".test");

    try {
        if (!std::filesystem::exists(target)) {
            std::cerr << "Path does not exist: " << target.string() << '\n';
            return 1;
        }

        if (std::filesystem::is_directory(target)) {
            return lpsolver::run_dataset(target);
        }

        if (lpsolver::compressed_extension(target)) {
            std::cerr << "Compressed .emps files are not supported directly: "
                      << target.string() << '\n';
            return 1;
        }

        if (!lpsolver::supported_mps_extension(target)) {
            std::cerr << "Unsupported file type: " << target.string() << '\n';
            return 1;
        }

        lpsolver::SolverOptions options;
        options.max_iterations = 20000;
        return lpsolver::run_single_mps_file(target, options);
    } catch (const std::exception& error) {
        std::cerr << "fatal: " << error.what() << '\n';
        return 1;
    }
}
