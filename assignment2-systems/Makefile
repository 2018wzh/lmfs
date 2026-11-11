CXX ?= g++
PYTHON ?= python3
CXXFLAGS ?= -std=c++17 -O2 -fPIC

CUDA_LIBDIR ?= $(shell $(PYTHON) -c 'import importlib.metadata as m; \
	print(m.distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia/cuda_runtime/lib").resolve())' \
	2>/dev/null || printf '%s' /usr/local/cuda/lib64)

TARGET := managed_allocator.so

all: $(TARGET)

$(TARGET): managed_allocator.cpp Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -shared $< -L"$(CUDA_LIBDIR)" \
		-Wl,-rpath,"$(CUDA_LIBDIR)" -l:libcudart.so.12 $(LDFLAGS) -o $@

clean:
	rm -f $(TARGET)

.PHONY: all clean
