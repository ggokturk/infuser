CXXFLAGS ?= -O3 -march=native -Wall -Wextra
ifeq ($(shell uname -s),Darwin)
LIBOMP ?= $(shell brew --prefix libomp)
OMPFLAGS ?= -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp
else
OMPFLAGS ?= -fopenmp
endif

.PHONY: all check clean
all: build/infuser-mg

build/infuser-mg: src/main.cpp src/infusermg.cpp src/infusermg.h Makefile
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 src/main.cpp src/infusermg.cpp $(OMPFLAGS) $(LDFLAGS) -o $@

check: all
	python3 tests/check.py

clean:
	rm -f build/infuser-mg
