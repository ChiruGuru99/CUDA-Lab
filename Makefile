NVCC ?= nvcc
ARCH ?= sm_75
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo

all: bin/reduction bin/sgemm

bin/reduction: cuda/reduction.cu cuda/common.cuh
	mkdir -p bin
	$(NVCC) $(FLAGS) $< -o $@

bin/sgemm: cuda/sgemm.cu cuda/common.cuh
	mkdir -p bin
	$(NVCC) $(FLAGS) $< -o $@ -lcublas

clean:
	rm -rf bin

.PHONY: all clean
