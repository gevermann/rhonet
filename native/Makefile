CC ?= clang
UNAME := $(shell uname -s)
ARCH := $(shell uname -m)

ifeq ($(ARCH),arm64)
  ARCH_FLAGS := -mcpu=native
else ifeq ($(ARCH),aarch64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS := -march=native
endif

CFLAGS ?= -O3 $(ARCH_FLAGS) -Wall -Wextra -fPIC

ifeq ($(UNAME),Darwin)
  CPU_LIB := librhonet_cpu.dylib
  METAL_LIB := librhonet_metal.dylib
else
  CPU_LIB := librhonet_cpu.so
  METAL_LIB :=
endif

all: $(CPU_LIB) $(METAL_LIB)

$(CPU_LIB): rhonet_cpu.c
	$(CC) $(CFLAGS) -shared rhonet_cpu.c -o $@ -lpthread

librhonet_metal.dylib: rhonet_metal.m rhonet_metal.metal
	$(CC) -O3 -shared -fPIC -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation rhonet_metal.m -o $@

clean:
	rm -f librhonet_cpu.dylib librhonet_cpu.so librhonet_metal.dylib
