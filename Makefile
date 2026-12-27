# Builds the compiler with F1 of FortOS and with gfortran, and tests it. FortFront and fortrt stand beside ffc, FortOS two folders above, or they are given.
FORTFRONT := ../fortfront/src
FORTRT := ../fortrt/src
FORTOS := ../../fortos
CHAIN := $(FORTOS)/build/x86_64
RUN := $(CHAIN)/starter
B := build/compiler
vpath %.f90 src
.DELETE_ON_ERROR:

SHARED := $(FORTFRONT)/buffers.f90 $(FORTFRONT)/names.f90
IR := ir.f90 ir_text.f90 a2_output.f90
MODULE := $(FORTOS)/chain/webassembly/module_writer.f90 module_output.f90
WRITER := ir_writer.f90 data_image.f90 real_numbers.f90 used_procedures.f90
C := $(addprefix c/,c_words.f90 c_files.f90 c_tokens.f90 c_numbers.f90 c_preprocessor.f90 c_types.f90 c_tree.f90 c_output.f90 c_symbols.f90 c_data.f90 c_parser.f90)
FORTRAN := $(addprefix $(FORTFRONT)/,languages.f90 fixed_form.f90 fortran_tokens.f90 tree.f90 expressions.f90 syntax.f90 syntax_rules.f90 messages.f90 front_end.f90 symbols.f90 intrinsics.f90 constant_values.f90 array_sizes.f90 references.f90 constraints.f90 expression_types.f90 shared_names.f90 declarations.f90 labels.f90 transfers.f90 statements.f90 program_units.f90) \
           $(addprefix fortran/,fortran_layout.f90 assembly_calls.f90 fortran_values.f90 fortran_types.f90 fortran_transfer.f90 fortran_output.f90)
PROGRAMS := ir_to_a2 ir_to_module c_to_a2 fortran_to_a2

all: $(PROGRAMS:%=$(B)/%) $(PROGRAMS:%=$(B)/host-%)

$(B)/ir_to_a2.f90: $(SHARED) $(IR) ir_to_a2.f90
$(B)/ir_to_module.f90: $(SHARED) ir.f90 ir_text.f90 $(MODULE) ir_to_module.f90
$(B)/c_to_a2.f90: $(SHARED) $(IR) $(MODULE) $(WRITER) $(C) c/c_to_a2.f90
$(B)/fortran_to_a2.f90: $(SHARED) $(IR) $(WRITER) $(FORTRAN) fortran/fortran_to_a2.f90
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

# The Linux layer of FortOS as a module. FortOS knows if it is outdated.
$(CHAIN)/webassembly/linux: always
	$(MAKE) -C $(FORTOS) build/x86_64/webassembly/linux

test: test-compilers test-ir test-c test-fortran test-programs test-kernel
test-compilers: all
	sh test/compilers.sh $(B)
test-ir: all
	python3 test/ir.py $(B) $(CHAIN)
test-c: all $(CHAIN)/webassembly/linux
	python3 test/c.py $(B) $(CHAIN) $(FORTRT)
test-fortran: all
	python3 test/fortran.py $(B) $(FORTOS) $(FORTRT)
test-programs: all
	python3 test/programs.py $(B) $(FORTOS) $(FORTRT) $(FORTFRONT)/../test/programs
test-kernel: all
	python3 test/kernel.py $(B) $(FORTOS) $(FORTRT)

.PHONY: all always test test-compilers test-ir test-c test-fortran test-programs test-kernel
