# Builds the compiler with F1 of FortOS and with gfortran, and tests it. FortFront and FortOS stand beside ffc or are given.
FORTFRONT := ../../fortfront/frontend
FORTOS := ../../../fortos
CHAIN := $(FORTOS)/build/x86_64
RUN := $(CHAIN)/starter
B := ../build/compiler
.DELETE_ON_ERROR:

SHARED := $(FORTFRONT)/buffers.f90 $(FORTFRONT)/names.f90
IR := ir.f90 ir_text.f90 a2_output.f90
SOURCES := $(SHARED) $(IR) ir_to_a2.f90

all: $(B)/ir_to_a2 $(B)/host-ir_to_a2

$(B)/%.f90: $(SOURCES)
	@mkdir -p $(B)
	cat $^ > $@

# By the chain
$(B)/ir_to_a2: $(B)/ir_to_a2.f90
	$(RUN) $(CHAIN)/f1 < $< > $@.a2
	cat $@.a2 $(FORTOS)/chain/runtime.a2 | $(RUN) $(CHAIN)/a2 > $@

# By gfortran, with all checks
$(B)/host-ir_to_a2: $(B)/ir_to_a2.f90 $(FORTOS)/tests/host/bytes.f90
	@mkdir -p $@-files
	gfortran -std=f2018 -Wall -Werror -O1 -g -fcheck=all -fsanitize=undefined -fno-sanitize-recover -J $@-files -o $@ $^

test: test-compilers test-ir
test-compilers: all
	sh ../test/compiler/compilers.sh $(B)
test-ir: all
	python3 ../test/compiler/ir.py $(B) $(CHAIN)
