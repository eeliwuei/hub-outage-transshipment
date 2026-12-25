# Builds the C planner step used by policy3/planner3.py (loaded with ctypes as policy3/libplan3.so).
# Works with gcc or clang on Linux and macOS. The file name libplan3.so is kept on macOS as well,
# because planner3.py loads that exact name.
CC ?= cc
CFLAGS ?= -O3 -ffast-math -fno-finite-math-only -fPIC
# unit order cost compiled into the planner step; change it only together with "cost" in variant.json
ORDCOST ?= 10.0
# POD=1 builds the planner for the fee waiver (orders to a closed hub are not charged); use it only together with "pod": 1 in variant.json
POD ?=
# -march=native is not accepted by every compiler/CPU pair (e.g. older Apple clang on arm64).
NATIVE := $(shell echo 'int main(void){return 0;}' | $(CC) -march=native -x c - -o /dev/null 2>/dev/null && echo -march=native)

all: policy3/libplan3.so

policy3/libplan3.so: policy3/plan3.c
	$(CC) $(CFLAGS) $(NATIVE) -DORDCOST=$(ORDCOST) $(if $(filter 1,$(POD)),-DPOD) -shared $< -o $@ -lm

clean:
	rm -f policy3/libplan3.so

.PHONY: all clean
