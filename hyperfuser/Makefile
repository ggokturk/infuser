CXXFLAGS ?= -O3 -funroll-loops -march=native
OMPFLAGS ?= -fopenmp

.PHONY: all clean
all: build/hyperfuser build/hyperfuser_fillrate

build/hyperfuser_fillrate: CPPFLAGS += -Dfillrate
build/hyperfuser build/hyperfuser_fillrate: src/main.cpp src/common.h src/sketch.h Makefile
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -mavx2 -msse4.2 -mpopcnt $(OMPFLAGS) $< $(LDFLAGS) -o $@

clean:
	rm -f build/hyperfuser build/hyperfuser_fillrate
