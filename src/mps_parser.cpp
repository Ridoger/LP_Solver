#include "lpsolver/mps_parser.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lpsolver {

namespace {

constexpr double kEqualityTolerance = 1e-12;

enum class Section {
    kNone,
    kRows,
    kColumns,
    kRhs,
    kRanges,
    kBounds,
};

struct RowDefinition {
    std::string name;
    char type = 'E';
};

struct VariableBounds {
    double lower = 0.0;
    double upper = 0.0;
    bool has_lower = true;
    bool has_upper = false;
};

struct SparseEntry {
    Index row = 0;
    double value = 0.0;
};

struct RawModel {
    std::string problem_name;
    std::string objective_row_name;
    std::vector<RowDefinition> rows;
    std::unordered_map<std::string, Index> row_lookup;
    std::vector<std::string> column_names;
    std::unordered_map<std::string, Index> column_lookup;
    std::vector<std::vector<SparseEntry>> columns;
    std::vector<double> objective;
    std::vector<VariableBounds> bounds;
    std::vector<double> rhs;
    std::vector<double> ranges;
    std::vector<bool> has_range;
};

struct IntervalConstraint {
    std::vector<std::pair<Index, double>> entries;
    bool has_lower = false;
    bool has_upper = false;
    double lower = 0.0;
    double upper = 0.0;
};

bool approximately_equal(double lhs, double rhs) {
    const double scale = std::max({1.0, std::fabs(lhs), std::fabs(rhs)});
    return std::fabs(lhs - rhs) <= kEqualityTolerance * scale;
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

std::string fixed_field(
    const std::string& line,
    const std::size_t offset,
    const std::size_t width) {
    if (offset >= line.size()) {
        return {};
    }
    return trim(std::string_view(line).substr(offset, width));
}

double parse_value(const std::string& token, const std::string& context) {
    if (token.empty()) {
        throw std::runtime_error("Missing numeric value while parsing " + context);
    }

    std::size_t parsed = 0;
    const double value = std::stod(token, &parsed);
    if (parsed != token.size()) {
        throw std::runtime_error(
            "Invalid numeric value '" + token + "' while parsing " + context);
    }
    return value;
}

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() &&
           text.substr(0, prefix.size()) == prefix;
}

Index checked_index_cast(std::size_t value, const char* context) {
    if (value > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
        throw std::overflow_error(context);
    }
    return static_cast<Index>(value);
}

Index ensure_column(RawModel* raw, const std::string& name) {
    const auto existing = raw->column_lookup.find(name);
    if (existing != raw->column_lookup.end()) {
        return existing->second;
    }

    const Index index = checked_index_cast(
        raw->column_names.size(),
        "Column count exceeds Index range");
    raw->column_lookup.emplace(name, index);
    raw->column_names.push_back(name);
    raw->columns.emplace_back();
    raw->objective.push_back(0.0);
    raw->bounds.emplace_back();
    return index;
}

void add_matrix_entry(
    RawModel* raw,
    const Index column,
    const std::string& row_name,
    const double value) {
    if (row_name.empty() || value == 0.0) {
        return;
    }

    if (row_name == raw->objective_row_name) {
        raw->objective[static_cast<std::size_t>(column)] += value;
        return;
    }

    const auto row_it = raw->row_lookup.find(row_name);
    if (row_it == raw->row_lookup.end()) {
        throw std::runtime_error("Unknown row name '" + row_name + "' in COLUMNS");
    }

    raw->columns[static_cast<std::size_t>(column)].push_back({row_it->second, value});
}

RawModel parse_mps_file(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to open MPS file: " + path.string());
    }

    RawModel raw;
    Section section = Section::kNone;

    for (std::string line; std::getline(input, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        const std::string trimmed = trim(line);
        if (trimmed.empty() || line.front() == '*') {
            continue;
        }

        if (line.front() != ' ') {
            if (starts_with(trimmed, "NAME")) {
                section = Section::kNone;
                std::size_t name_begin = trimmed.find_first_not_of(' ', 4);
                if (name_begin == std::string::npos) {
                    raw.problem_name = path.stem().string();
                } else {
                    const std::string rest = trimmed.substr(name_begin);
                    const std::size_t separator = rest.find_first_of(" \t");
                    raw.problem_name =
                        separator == std::string::npos ? rest : rest.substr(0, separator);
                }
                continue;
            }

            if (trimmed == "ROWS") {
                section = Section::kRows;
                continue;
            }
            if (trimmed == "COLUMNS") {
                section = Section::kColumns;
                continue;
            }
            if (trimmed == "RHS") {
                section = Section::kRhs;
                continue;
            }
            if (trimmed == "RANGES") {
                section = Section::kRanges;
                continue;
            }
            if (trimmed == "BOUNDS") {
                section = Section::kBounds;
                continue;
            }
            if (trimmed == "ENDATA") {
                break;
            }
        }

        switch (section) {
            case Section::kRows: {
                const std::string row_type = fixed_field(line, 1, 2);
                const std::string row_name = fixed_field(line, 4, 8);
                if (row_type.empty() || row_name.empty()) {
                    throw std::runtime_error(
                        "Malformed ROWS card in file: " + path.string());
                }

                const char type = row_type.front();
                if (type == 'N') {
                    if (raw.objective_row_name.empty()) {
                        raw.objective_row_name = row_name;
                    }
                    continue;
                }

                if (type != 'E' && type != 'L' && type != 'G') {
                    throw std::runtime_error(
                        "Unsupported row type '" + row_type + "' in file: " +
                        path.string());
                }

                if (raw.row_lookup.contains(row_name)) {
                    throw std::runtime_error(
                        "Duplicate row name '" + row_name + "' in file: " +
                        path.string());
                }

                const Index row_index = checked_index_cast(
                    raw.rows.size(),
                    "Row count exceeds Index range");
                raw.row_lookup.emplace(row_name, row_index);
                raw.rows.push_back({row_name, type});
                raw.rhs.push_back(0.0);
                raw.ranges.push_back(0.0);
                raw.has_range.push_back(false);
                break;
            }

            case Section::kColumns: {
                const std::string column_name = fixed_field(line, 4, 8);
                const std::string row_1 = fixed_field(line, 14, 8);
                const std::string value_1 = fixed_field(line, 24, 12);
                const std::string row_2 = fixed_field(line, 39, 8);
                const std::string value_2 = fixed_field(line, 49, 12);

                if (column_name.empty()) {
                    throw std::runtime_error(
                        "Malformed COLUMNS card in file: " + path.string());
                }
                if (row_1 == "'MARKER'") {
                    continue;
                }

                const Index column = ensure_column(&raw, column_name);
                if (!row_1.empty()) {
                    add_matrix_entry(
                        &raw,
                        column,
                        row_1,
                        parse_value(value_1, "COLUMNS"));
                }
                if (!row_2.empty()) {
                    add_matrix_entry(
                        &raw,
                        column,
                        row_2,
                        parse_value(value_2, "COLUMNS"));
                }
                break;
            }

            case Section::kRhs: {
                const std::string row_1 = fixed_field(line, 14, 8);
                const std::string value_1 = fixed_field(line, 24, 12);
                const std::string row_2 = fixed_field(line, 39, 8);
                const std::string value_2 = fixed_field(line, 49, 12);

                auto assign_rhs = [&](const std::string& row_name, const std::string& value) {
                    if (row_name.empty()) {
                        return;
                    }
                    const auto row_it = raw.row_lookup.find(row_name);
                    if (row_it == raw.row_lookup.end()) {
                        throw std::runtime_error(
                            "Unknown RHS row '" + row_name + "' in file: " +
                            path.string());
                    }
                    raw.rhs[static_cast<std::size_t>(row_it->second)] +=
                        parse_value(value, "RHS");
                };

                assign_rhs(row_1, value_1);
                assign_rhs(row_2, value_2);
                break;
            }

            case Section::kRanges: {
                const std::string row_1 = fixed_field(line, 14, 8);
                const std::string value_1 = fixed_field(line, 24, 12);
                const std::string row_2 = fixed_field(line, 39, 8);
                const std::string value_2 = fixed_field(line, 49, 12);

                auto assign_range =
                    [&](const std::string& row_name, const std::string& value) {
                        if (row_name.empty()) {
                            return;
                        }
                        const auto row_it = raw.row_lookup.find(row_name);
                        if (row_it == raw.row_lookup.end()) {
                            throw std::runtime_error(
                                "Unknown RANGES row '" + row_name + "' in file: " +
                                path.string());
                        }
                        raw.ranges[static_cast<std::size_t>(row_it->second)] =
                            parse_value(value, "RANGES");
                        raw.has_range[static_cast<std::size_t>(row_it->second)] = true;
                    };

                assign_range(row_1, value_1);
                assign_range(row_2, value_2);
                break;
            }

            case Section::kBounds: {
                const std::string bound_type = fixed_field(line, 1, 2);
                const std::string column_name = fixed_field(line, 14, 8);
                const std::string value = fixed_field(line, 24, 12);

                if (bound_type.empty() || column_name.empty()) {
                    throw std::runtime_error(
                        "Malformed BOUNDS card in file: " + path.string());
                }

                const Index column = ensure_column(&raw, column_name);
                VariableBounds& bounds = raw.bounds[static_cast<std::size_t>(column)];

                if (bound_type == "LO") {
                    bounds.lower = parse_value(value, "BOUNDS");
                    bounds.has_lower = true;
                } else if (bound_type == "UP") {
                    bounds.upper = parse_value(value, "BOUNDS");
                    bounds.has_upper = true;
                } else if (bound_type == "FX") {
                    const double fixed = parse_value(value, "BOUNDS");
                    bounds.lower = fixed;
                    bounds.upper = fixed;
                    bounds.has_lower = true;
                    bounds.has_upper = true;
                } else if (bound_type == "FR") {
                    bounds.has_lower = false;
                    bounds.has_upper = false;
                } else {
                    throw std::runtime_error(
                        "Unsupported bound type '" + bound_type + "' in file: " +
                        path.string());
                }
                break;
            }

            case Section::kNone:
                break;
        }
    }

    if (raw.problem_name.empty()) {
        raw.problem_name = path.stem().string();
    }
    if (raw.objective_row_name.empty()) {
        throw std::runtime_error("No objective row found in MPS file: " + path.string());
    }

    return raw;
}

std::vector<IntervalConstraint> build_interval_constraints(const RawModel& raw) {
    std::vector<IntervalConstraint> intervals(
        static_cast<std::size_t>(raw.rows.size()));

    for (std::size_t i = 0; i < raw.rows.size(); ++i) {
        IntervalConstraint interval;
        const double rhs = raw.rhs[i];
        const double range = raw.ranges[i];
        const bool has_range = raw.has_range[i];

        switch (raw.rows[i].type) {
            case 'E':
                if (!has_range) {
                    interval.has_lower = true;
                    interval.has_upper = true;
                    interval.lower = rhs;
                    interval.upper = rhs;
                    break;
                }
                interval.has_lower = true;
                interval.has_upper = true;
                if (range >= 0.0) {
                    interval.lower = rhs;
                    interval.upper = rhs + std::fabs(range);
                } else {
                    interval.lower = rhs - std::fabs(range);
                    interval.upper = rhs;
                }
                break;

            case 'L':
                interval.has_upper = true;
                interval.upper = rhs;
                if (has_range) {
                    interval.has_lower = true;
                    interval.lower = rhs - std::fabs(range);
                }
                break;

            case 'G':
                interval.has_lower = true;
                interval.lower = rhs;
                if (has_range) {
                    interval.has_upper = true;
                    interval.upper = rhs + std::fabs(range);
                }
                break;

            default:
                throw std::runtime_error("Unexpected row type while standardizing");
        }

        intervals[i] = std::move(interval);
    }

    return intervals;
}

void shift_interval_bounds(
    std::vector<IntervalConstraint>* intervals,
    const std::vector<SparseEntry>& entries,
    const double constant) {
    if (constant == 0.0) {
        return;
    }

    for (const SparseEntry& entry : entries) {
        IntervalConstraint& interval =
            (*intervals)[static_cast<std::size_t>(entry.row)];
        const double delta = entry.value * constant;
        if (interval.has_lower) {
            interval.lower -= delta;
        }
        if (interval.has_upper) {
            interval.upper -= delta;
        }
    }
}

Index append_standard_variable(
    std::vector<IntervalConstraint>* intervals,
    const std::vector<SparseEntry>& entries,
    const double multiplier,
    const double objective_value,
    std::vector<double>* objective) {
    const Index column = checked_index_cast(
        objective->size(),
        "Standardized column count exceeds Index range");
    objective->push_back(objective_value);

    for (const SparseEntry& entry : entries) {
        (*intervals)[static_cast<std::size_t>(entry.row)].entries.push_back(
            {column, multiplier * entry.value});
    }

    return column;
}

StandardizedLp standardize_model(const RawModel& raw) {
    std::vector<IntervalConstraint> intervals = build_interval_constraints(raw);
    std::vector<double> transformed_objective;
    transformed_objective.reserve(raw.column_names.size() * 2);
    double objective_offset = 0.0;

    for (std::size_t column = 0; column < raw.column_names.size(); ++column) {
        const VariableBounds& bounds = raw.bounds[column];
        const std::vector<SparseEntry>& entries = raw.columns[column];
        const double cost = raw.objective[column];

        if (bounds.has_lower && bounds.has_upper &&
            bounds.lower > bounds.upper &&
            !approximately_equal(bounds.lower, bounds.upper)) {
            throw std::runtime_error(
                "Invalid bounds on column '" + raw.column_names[column] + "'");
        }

        if (bounds.has_lower && bounds.has_upper &&
            approximately_equal(bounds.lower, bounds.upper)) {
            shift_interval_bounds(&intervals, entries, bounds.lower);
            objective_offset += cost * bounds.lower;
            continue;
        }

        if (bounds.has_lower) {
            shift_interval_bounds(&intervals, entries, bounds.lower);
            objective_offset += cost * bounds.lower;
            const Index shifted_column = append_standard_variable(
                &intervals,
                entries,
                1.0,
                cost,
                &transformed_objective);

            if (bounds.has_upper) {
                IntervalConstraint upper_bound_row;
                upper_bound_row.has_upper = true;
                upper_bound_row.upper = bounds.upper - bounds.lower;
                if (upper_bound_row.upper < 0.0 &&
                    !approximately_equal(upper_bound_row.upper, 0.0)) {
                    throw std::runtime_error(
                        "Negative shifted upper bound on column '" +
                        raw.column_names[column] + "'");
                }
                if (approximately_equal(upper_bound_row.upper, 0.0)) {
                    upper_bound_row.upper = 0.0;
                }
                upper_bound_row.entries.push_back({shifted_column, 1.0});
                intervals.push_back(std::move(upper_bound_row));
            }
            continue;
        }

        if (bounds.has_upper) {
            shift_interval_bounds(&intervals, entries, bounds.upper);
            objective_offset += cost * bounds.upper;
            append_standard_variable(
                &intervals,
                entries,
                -1.0,
                -cost,
                &transformed_objective);
            continue;
        }

        append_standard_variable(
            &intervals,
            entries,
            1.0,
            cost,
            &transformed_objective);
        append_standard_variable(
            &intervals,
            entries,
            -1.0,
            -cost,
            &transformed_objective);
    }

    std::vector<Triplet> triplets;
    std::vector<double> rhs;
    std::vector<double> standard_objective = transformed_objective;
    Index final_row = 0;

    auto append_zero_cost_column = [&]() {
        const Index column = checked_index_cast(
            standard_objective.size(),
            "Standardized column count exceeds Index range");
        standard_objective.push_back(0.0);
        return column;
    };

    auto append_row_entries = [&](const IntervalConstraint& interval, const Index row) {
        for (const auto& [column, value] : interval.entries) {
            triplets.push_back({row, column, value});
        }
    };

    for (const IntervalConstraint& interval : intervals) {
        if (!interval.has_lower && !interval.has_upper) {
            continue;
        }

        if (interval.has_lower && interval.has_upper) {
            if (interval.lower > interval.upper &&
                !approximately_equal(interval.lower, interval.upper)) {
                throw std::runtime_error("Inconsistent row interval after standardization");
            }

            if (approximately_equal(interval.lower, interval.upper)) {
                append_row_entries(interval, final_row);
                rhs.push_back(interval.lower);
                ++final_row;
                continue;
            }

            const Index range_column = append_zero_cost_column();
            append_row_entries(interval, final_row);
            triplets.push_back({final_row, range_column, -1.0});
            rhs.push_back(interval.lower);
            ++final_row;

            const Index slack_column = append_zero_cost_column();
            triplets.push_back({final_row, range_column, 1.0});
            triplets.push_back({final_row, slack_column, 1.0});
            rhs.push_back(interval.upper - interval.lower);
            ++final_row;
            continue;
        }

        const Index slack_column = append_zero_cost_column();
        append_row_entries(interval, final_row);
        if (interval.has_upper) {
            triplets.push_back({final_row, slack_column, 1.0});
            rhs.push_back(interval.upper);
        } else {
            triplets.push_back({final_row, slack_column, -1.0});
            rhs.push_back(interval.lower);
        }
        ++final_row;
    }

    CscMatrix matrix = CscMatrix::from_triplets(
        final_row,
        checked_index_cast(
            standard_objective.size(),
            "Standardized column count exceeds Index range"),
        triplets);

    return {
        raw.problem_name,
        LpModel(std::move(matrix), std::move(rhs), std::move(standard_objective)),
        objective_offset,
        checked_index_cast(raw.rows.size(), "Row count exceeds Index range"),
        checked_index_cast(raw.column_names.size(), "Column count exceeds Index range"),
    };
}

}  // namespace

StandardizedLp load_mps_as_standard_model(const std::filesystem::path& path) {
    return standardize_model(parse_mps_file(path));
}

std::string normalize_problem_name(std::string name) {
    const std::filesystem::path path(name);
    std::string extension = path.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (extension == ".mps" || extension == ".emps") {
        name = path.stem().string();
    }

    std::transform(
        name.begin(),
        name.end(),
        name.begin(),
        [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    return name;
}

}  // namespace lpsolver
