CC ?= cc
NVCC ?= nvcc
UNAME := $(shell uname -s)
ARCH := $(shell uname -m)
HAS_NVCC := $(shell command -v $(NVCC) >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(ARCH),arm64)
  ARCH_FLAGS := -mcpu=native
else ifeq ($(ARCH),aarch64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS := -march=native
endif

CFLAGS ?= -O3 $(ARCH_FLAGS) -Wall -Wextra -fPIC
CUDA_ARCH ?= native
CUDA_FLAGS ?= -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler -fPIC,-Wall,-Wextra

ifeq ($(UNAME),Darwin)
  CPU_LIB := librhonet_cpu.dylib
  METAL_LIB := librhonet_metal.dylib
  CUDA_LIB :=
else
  CPU_LIB := librhonet_cpu.so
  METAL_LIB :=
  ifeq ($(HAS_NVCC),1)
    CUDA_LIB := librhonet_cuda.so
  else
    CUDA_LIB :=
  endif
endif

all: $(CPU_LIB) $(METAL_LIB) $(CUDA_LIB)

cuda: librhonet_cuda.so

$(CPU_LIB): rhonet_cpu.c
	$(CC) $(CFLAGS) -shared rhonet_cpu.c -o $@ -lpthread

librhonet_metal.dylib: rhonet_metal.m rhonet_metal.metal
	$(CC) -O3 -shared -fPIC -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation rhonet_metal.m -o $@

librhonet_cuda.so: rhonet_cuda.cu
	$(NVCC) $(CUDA_FLAGS) --shared rhonet_cuda.cu -o $@

clean:
	rm -f librhonet_cpu.dylib librhonet_cpu.so librhonet_metal.dylib librhonet_cuda.so

.PHONY: all cuda clean
