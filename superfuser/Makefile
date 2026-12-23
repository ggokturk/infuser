NVCC ?= nvcc
ARCH ?= 80
NVCCFLAGS ?= -O3 --use_fast_math

.PHONY: all buildcuda check-host clean
all: build/superfuser
buildcuda: all

build/superfuser: src/gpu.cu src/common.h Makefile
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -std=c++17 -Xcompiler=-fopenmp -arch=sm_$(ARCH) $< -o $@

build/check-partition: tests/partition.cpp src/common.h Makefile
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $< $(LDFLAGS) -o $@

check-host: build/check-partition
	./build/check-partition

clean:
	rm -f build/superfuser build/check-partition
