# Builds the compiler with F1 of FortOS and with gfortran, and tests it. FortFront and FortOS stand beside ffc or are given.
FORTFRONT := ../../fortfront/frontend
FORTOS := ../../../fortos
CHAIN := $(FORTOS)/build/x86_64
RUN := $(CHAIN)/starter
B := ../build/compiler
.DELETE_ON_ERROR:

SHARED := $(FORTFRONT)/buffers.f90 $(FORTFRONT)/names.f90
IR := ir.f90 ir_text.f90 a2_output.f90
WRITER := ir_writer.f90 data_image.f90
C := $(addprefix c/,c_words.f90 c_files.f90 c_tokens.f90 c_numbers.f90 c_preprocessor.f90 c_types.f90 c_tree.f90 c_output.f90 c_symbols.f90 c_data.f90 c_parser.f90)
PROGRAMS := ir_to_a2 c_to_a2

all: $(PROGRAMS:%=$(B)/%) $(PROGRAMS:%=$(B)/host-%)

$(B)/ir_to_a2.f90: $(SHARED) $(IR) ir_to_a2.f90
$(B)/c_to_a2.f90: $(SHARED) $(IR) $(WRITER) $(C) c/c_to_a2.f90
$(B)/%.f90:
	@mkdir -p $(B)
	cat $^ > $@

# By the chain
$(PROGRAMS:%=$(B)/%): $(B)/%: $(B)/%.f90
	$(RUN) $(CHAIN)/f1 < $< > $@.a2
	cat $@.a2 $(FORTOS)/chain/runtime.a2 | $(RUN) $(CHAIN)/a2 > $@

# By gfortran, with all checks
$(PROGRAMS:%=$(B)/host-%): $(B)/host-%: $(B)/%.f90 $(FORTOS)/tests/host/bytes.f90
	@mkdir -p $@-files
	gfortran -std=f2018 -Wall -Werror -O1 -g -fcheck=all -fsanitize=undefined -fno-sanitize-recover -J $@-files -o $@ $^

test: test-compilers test-ir test-c
test-compilers: all
	sh ../test/compiler/compilers.sh $(B)
test-ir: all
	python3 ../test/compiler/ir.py $(B) $(CHAIN)
test-c: all
	python3 ../test/compiler/c.py $(B) $(CHAIN)
