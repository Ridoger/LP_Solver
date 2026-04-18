.SUFFIXES:

CXX ?= c++
CPPFLAGS ?=
CXXFLAGS ?=
LDFLAGS ?=
LDLIBS ?=

# SuperLU is assumed to be installed with headers in /usr/include/superlu and
# the linker able to resolve libsuperlu.so via -lsuperlu.
SUPERLU_CPPFLAGS ?= -I/usr/include/superlu
SUPERLU_LDLIBS ?= -lsuperlu

CPPFLAGS += -Iinclude $(SUPERLU_CPPFLAGS)
CXXFLAGS += -std=c++20 -Wall -Wextra -Wpedantic -O2
LDLIBS += $(SUPERLU_LDLIBS)

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj
TEST_DIR := $(BUILD_DIR)/tests
DEMO_BIN := $(BUILD_DIR)/demo

# The demo entry point is fixed at app/main.cpp; library code lives under src/.
# Globs are evaluated when make starts. Rerun make after new .cpp files land.
COMMON_SRCS := $(wildcard src/*.cpp)
DEMO_SRC := app/main.cpp
TEST_SRCS := $(wildcard tests/*.cpp)

COMMON_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(COMMON_SRCS))
DEMO_OBJ := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(DEMO_SRC))
TEST_OBJS := $(patsubst tests/%.cpp,$(OBJ_DIR)/tests/%.o,$(TEST_SRCS))
TEST_BINS := $(patsubst tests/%.cpp,$(TEST_DIR)/%,$(TEST_SRCS))
DEPS := $(COMMON_OBJS:.o=.d) $(DEMO_OBJ:.o=.d) $(TEST_OBJS:.o=.d)

.PHONY: all demo tests run-demo clean
.SECONDARY: $(COMMON_OBJS) $(DEMO_OBJ) $(TEST_OBJS)

all: demo tests

demo: $(DEMO_BIN)

tests: $(TEST_BINS)

run-demo: demo
	./$(DEMO_BIN)

$(DEMO_BIN): $(DEMO_OBJ) $(COMMON_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEMO_OBJ) $(COMMON_OBJS) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_DIR)/%: $(OBJ_DIR)/tests/%.o $(COMMON_OBJS) | $(TEST_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(OBJ_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR) $(TEST_DIR):
	@mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
