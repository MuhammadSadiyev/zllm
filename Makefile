CC        ?= gcc
CFLAGS    ?= -O3 -march=native -fopenmp -Wall -Wextra
LDFLAGS   ?= -lm
BUILD_DIR := build

ifeq ($(OS),Windows_NT)
	MKDIR_BUILD = if not exist "$(BUILD_DIR)" mkdir "$(BUILD_DIR)"
	RM_CLEAN    = if exist "$(BUILD_DIR)" rmdir /s /q "$(BUILD_DIR)"
else
	MKDIR_BUILD = mkdir -p $(BUILD_DIR)
	RM_CLEAN    = rm -rf $(BUILD_DIR) __pycache__ python/zllm/__pycache__ tests/__pycache__ .pytest_cache
	LDFLAGS    += -ldl
endif

FFN_LIB     := $(BUILD_DIR)/libzllm_ffn.so
LM_HEAD_LIB := $(BUILD_DIR)/libzllm_lm_head.so
FFN_CLI     := $(BUILD_DIR)/bench_ffn_cli
LM_HEAD_CLI := $(BUILD_DIR)/bench_lm_head_cli
ZLLM_RUN    := $(BUILD_DIR)/zllm-run

.PHONY: all build test bench clean

all: build

$(FFN_LIB): csrc/bitplane_ffn.c csrc/common.h
	@$(MKDIR_BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/bitplane_ffn.c -o $@ $(LDFLAGS)

$(LM_HEAD_LIB): csrc/lm_head_screen.c csrc/common.h
	@$(MKDIR_BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/lm_head_screen.c -o $@ $(LDFLAGS)

$(FFN_CLI): csrc/bitplane_ffn.c csrc/common.h
	@$(MKDIR_BUILD)
	$(CC) $(CFLAGS) -DZLLM_BUILD_CLI csrc/bitplane_ffn.c -o $@ $(LDFLAGS)

$(LM_HEAD_CLI): csrc/lm_head_screen.c csrc/common.h
	@$(MKDIR_BUILD)
	$(CC) $(CFLAGS) -DZLLM_BUILD_CLI csrc/lm_head_screen.c -o $@ $(LDFLAGS)

$(ZLLM_RUN): csrc/zllm_runtime.c csrc/zllm_cuda.h csrc/common.h
	@$(MKDIR_BUILD)
	$(CC) $(CFLAGS) csrc/zllm_runtime.c -o $@ $(LDFLAGS)

build: $(FFN_LIB) $(LM_HEAD_LIB) $(FFN_CLI) $(LM_HEAD_CLI) $(ZLLM_RUN)

test: build
	pytest tests/test_smoke.py

bench: build
	./benchmarks/run_all.sh

clean:
	$(RM_CLEAN)
