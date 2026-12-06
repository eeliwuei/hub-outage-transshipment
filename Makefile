# Builds the C planner step used by policy3/planner3.py (loaded with ctypes as policy3/libplan3.so).
# Works with gcc or clang on Linux and macOS. The file name libplan3.so is kept on macOS as well,
# because planner3.py loads that exact name.
CC ?= cc
CFLAGS ?= -O3 -ffast-math -fno-finite-math-only -fPIC
# -march=native is not accepted by every compiler/CPU pair (e.g. older Apple clang on arm64).
NATIVE := $(shell echo 'int main(void){return 0;}' | $(CC) -march=native -x c - -o /dev/null 2>/dev/null && echo -march=native)

all: policy3/libplan3.so

policy3/libplan3.so: policy3/plan3.c
	$(CC) $(CFLAGS) $(NATIVE) -shared $< -o $@ -lm

clean:
	rm -f policy3/libplan3.so

.PHONY: all clean
