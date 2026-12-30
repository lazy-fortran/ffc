# Builds the compiler from the seed and with gfortran, and tests it. F1 translates fortran_to_a2, and that one everything else.
# FortFront, fortrt and fortback stand beside ffc, or they are given. fortseed and fortback are downloaded at fixed commits.
# The archive of a release contains fortseed, FortFront, fortrt and fortback. In it make seed needs no other compiler and no network.
FORTSEED_COMMIT := 7d9b09cd2e762c7dbca5deb84c50078a3ee867e0
FORTSEED := $(if $(wildcard fortseed/f0.a2),fortseed,build/fortseed-$(FORTSEED_COMMIT))
SEED = $(FORTSEED)/build/x86_64
FORTFRONT := $(if $(wildcard fortfront/src),,../)fortfront/src
FORTRT := $(if $(wildcard fortrt/src),,../)fortrt/src
FORTBACK_COMMIT := d4641051f6084fb6b2e831ed53ed31361def4bf6
FORTBACK := $(if $(wildcard fortback/src),fortback/src,$(if $(wildcard ../fortback/src),../fortback/src,build/fortback-$(FORTBACK_COMMIT)/src))
B := build/compiler
vpath %.f90 src
.DELETE_ON_ERROR:
# gfortran takes a module file of this folder before those of -J, also an old one
STRAY := $(wildcard *.mod *.smod)
ifneq ($(STRAY),)
$(info removed module files of other builds: $(STRAY))
$(shell rm -f $(STRAY))
endif

SHARED := $(FORTFRONT)/buffers.f90 $(FORTFRONT)/names.f90
IR := $(addprefix $(FORTBACK)/,ir.f90 ir_text.f90 processor.f90 real_arithmetic.f90 fixed_data.f90 values.f90 edges.f90 memory.f90 branches.f90 copies.f90 promotion.f90 simplify.f90 temporaries.f90 loops.f90 fixed_conditions.f90 places.f90 addresses.f90 strides.f90 number_ranges.f90 vector_loops.f90 vector_lanes.f90 vector_places.f90 vector_code.f90 vectors.f90 bundles.f90 register_calls.f90 counters.f90 fused.f90 registers.f90 a2_lines.f90 \
  instructions.f90 wide_code.f90 machine_code.f90 optimiser.f90 a2_output.f90)
MODULE := module_writer.f90 module_output.f90
WRITER := $(B)/wide_numbers.f90 ir_writer.f90 data_image.f90 real_numbers.f90 stored_library.f90 used_procedures.f90
C := $(addprefix c/,c_words.f90 c_files.f90 c_tokens.f90 c_numbers.f90 c_preprocessor.f90 c_types.f90 c_tree.f90 c_output.f90 c_symbols.f90 c_initial_values.f90 c_parser.f90)
FRONT := $(addprefix $(FORTFRONT)/,languages.f90 fixed_form.f90 fortran_tokens.f90 tree.f90 expressions.f90 syntax.f90 syntax_rules.f90 messages.f90 clause_rules.f90 directive_constructs.f90 old_structures.f90 chosen_directives.f90 construct_ends.f90 front_end.f90 symbols.f90 region_rules.f90 declared_directives.f90 intrinsics.f90 gnu_procedures.f90 constant_values.f90 array_sizes.f90 references.f90) $(wildcard $(FORTFRONT)/part_checks.f90) $(FORTFRONT)/value_checks.f90 $(wildcard $(FORTFRONT)/argument_rules.f90) $(wildcard $(addprefix $(FORTFRONT)/,generic_names.f90 specification_checks.f90)) $(addprefix $(FORTFRONT)/,constraints.f90 storage_checks.f90 outer_calls.f90 expression_types.f90 argument_hints.f90 shared_names.f90 templates.f90 declarations.f90 branch_rules.f90 labels.f90) $(wildcard $(addprefix $(FORTFRONT)/,transfer_checks.f90 data_checks.f90)) $(addprefix $(FORTFRONT)/,transfers.f90 list_rules.f90 value_rules.f90 loop_rules.f90 body_rules.f90 directive_meaning.f90 statements.f90 program_units.f90)
FORTRAN := $(FRONT) $(B)/format_rules.f90 $(addprefix fortran/,fortran_layout.f90 completed_meaning.f90 shared_storage.f90 assembly_calls.f90 c_data.f90 c_calls.f90 run_time_checks.f90 fortran_values.f90 fortran_objects.f90 fortran_variables.f90 directive_output.f90 defined_transfer.f90 assigned_parts.f90 fortran_types.f90 fortran_transfer.f90 fortran_output.f90)
PROGRAMS := ir_to_a2 ir_to_module c_to_a2 store_library fortran_to_a2 object_file describe_file

all: $(PROGRAMS:%=$(B)/%) $(PROGRAMS:%=$(B)/host-%) $(B)/library.x86_64

$(B)/ir_to_a2.f90: $(SHARED) $(IR) $(FORTBACK)/../app/ir_to_a2.f90
$(B)/ir_to_module.f90: $(SHARED) $(FORTBACK)/ir.f90 $(FORTBACK)/ir_text.f90 $(MODULE) app/ir_to_module.f90
$(B)/c_to_a2.f90: $(SHARED) $(IR) $(MODULE) $(WRITER) $(C) app/c_to_a2.f90
$(B)/store_library.f90: $(SHARED) $(IR) $(WRITER) $(FORTRAN) $(addprefix $(FORTFRONT)/,directive_lines.f90 omp_directives.f90 module_interfaces.f90) app/store_library.f90
$(B)/fortran_to_a2.f90: $(SHARED) $(IR) $(WRITER) $(FORTRAN) app/fortran_to_a2.f90
$(B)/describe_file.f90: $(SHARED) $(FRONT) $(addprefix $(FORTFRONT)/,directive_lines.f90 omp_directives.f90 module_interfaces.f90) app/describe_file.f90
$(B)/object_file.f90: $(FORTFRONT)/buffers.f90 $(FORTBACK)/../app/object_file.f90
# The compiler calculates with 128 bits as the library does
$(B)/wide_numbers.f90: $(FORTRT)/fortrt_wide_numbers.f90
	@mkdir -p $(B)
	sed 's/fortrt_wide_numbers/wide_numbers/' $< > $@
$(B)/format_rules.f90: $(FORTRT)/fortrt_format_rules.f90
	@mkdir -p $(B)
	sed 's/fortrt_format_rules/format_rules/' $< > $@
$(B)/%.f90:
	@mkdir -p $(B)
	cat $^ > $@

define fetch
	@mkdir -p $(@D)
	git -C $(@D) init -q
	git -C $(@D) fetch -q --depth 1 https://github.com/lazy-fortran/$(1) $(2)
	git -C $(@D) -c advice.detachedHead=false checkout -q FETCH_HEAD
endef
ifeq ($(wildcard $(FORTBACK)/ir.f90),)
build/fortback-$(FORTBACK_COMMIT)/fpm.toml:
	$(call fetch,fortback,$(FORTBACK_COMMIT))
$(IR) $(FORTBACK)/../app/ir_to_a2.f90 $(FORTBACK)/../app/object_file.f90: | build/fortback-$(FORTBACK_COMMIT)/fpm.toml
endif

# From the seed
build/fortseed-$(FORTSEED_COMMIT)/f0.a2:
	$(call fetch,fortseed,$(FORTSEED_COMMIT))
$(SEED)/f0: $(FORTSEED)/f0.a2
	+$(MAKE) -C $(FORTSEED) ARCH=x86_64 all
$(SEED)/a2 $(SEED)/starter: | $(SEED)/f0 ;
$(FORTSEED)/first_stage.f90 $(FORTSEED)/tests/bytes.f90 $(FORTSEED)/tests/tools.f90: $(FORTSEED)/f0.a2
$(B)/f1: $(FORTSEED)/first_stage.f90 chain/f1.f90 $(SEED)/f0
	@mkdir -p $(B)
	cat $(FORTSEED)/first_stage.f90 chain/f1.f90 | $(SEED)/starter $(SEED)/f0 > $@.a2
	cat $@.a2 $(FORTSEED)/f0_runtime.a2 $(FORTSEED)/runtime.a2 | $(SEED)/starter $(SEED)/a2 > $@
$(B)/fortran_to_a2: $(B)/fortran_to_a2.f90 $(B)/f1 chain/f1_runtime.a2
	$(SEED)/starter $(B)/f1 < $< > $@.a2
	cat $@.a2 chain/f1_runtime.a2 $(FORTSEED)/runtime.a2 | $(SEED)/starter $(SEED)/a2 > $@
LIBRARY := $(addprefix $(FORTRT)/,$(shell cat src/fortran/library/files.txt))
LIBRARY_FORTOS := $(subst $(FORTRT)/fortrt_system.f90,$(FORTRT)/../fortos/fortrt_system.f90,$(LIBRARY))
START := src/program_start.a2 $(addprefix src/fortran/library/,memory.a2 system_call_x86_64.a2 float_state_x86_64.a2)
START_FORTOS := src/program_start.a2 $(addprefix src/fortran/library/,memory.a2 system_call_fortos.a2 float_state_x86_64.a2)
# The library is translated once. Only the program that does it needs its source, and a test compares both ways
$(B)/store_library: $(B)/store_library.f90 $(B)/fortran_to_a2 $(LIBRARY) $(START)
	cat $< $(LIBRARY) | $(SEED)/starter $(B)/fortran_to_a2 > $@.a2
	cat $(START) $@.a2 | $(SEED)/starter $(SEED)/a2 > $@
$(B)/library.x86_64: $(B)/store_library $(LIBRARY)
	cat $(LIBRARY) | $(SEED)/starter $(B)/store_library > $@
$(B)/library_fortos.x86_64: $(B)/store_library $(LIBRARY_FORTOS)
	cat $(LIBRARY_FORTOS) | $(SEED)/starter $(B)/store_library > $@
$(filter-out %/fortran_to_a2 %/store_library,$(PROGRAMS:%=$(B)/%)): $(B)/%: $(B)/%.f90 $(B)/fortran_to_a2 $(B)/library.x86_64 $(START)
	cat $< $(B)/library.x86_64 | $(SEED)/starter $(B)/fortran_to_a2 > $@.a2
	cat $(START) $@.a2 | $(SEED)/starter $(SEED)/a2 > $@

# Without another compiler: ffc, which F1 has built, builds itself. The result does so again and writes the same
.PHONY: seed run archive FORCE
seed: $(B)/ffc
	@echo "ffc, grown from the seed, translates itself to the same bytes. Next: make run FILE=hello.f90"
$(B)/ffc: $(B)/fortran_to_a2.f90 $(B)/fortran_to_a2 $(B)/library.x86_64 $(START)
	cat $< $(B)/library.x86_64 | $(SEED)/starter $(B)/fortran_to_a2 > $@.a2
	cat $(START) $@.a2 | $(SEED)/starter $(SEED)/a2 > $@
	cat $< $(B)/library.x86_64 | $(SEED)/starter $@ | cmp - $@.a2
# Translates the program FILE and runs it
run: $(B)/run
	@$(SEED)/starter $<
$(B)/run: $(FILE) $(B)/ffc FORCE
	@test -f "$(FILE)" || { echo "usage: make run FILE=hello.f90"; exit 1; }
	@cat $(FILE) $(B)/library.x86_64 | $(SEED)/starter $(B)/ffc > $@.a2
	@cat $(START) $@.a2 | $(SEED)/starter $(SEED)/a2 > $@

# One file with these sources and those of fortseed, FortFront, fortrt and fortback, texts only
RELEASE := 0.1.1
archive: $(FORTSEED)/f0.a2
	tar --format=ustar --mode='u=rwX,go=rX' --exclude=.git --exclude=.github --exclude=.gitignore --exclude=$(FORTSEED)/build --sort=name \
		--owner=0 --group=0 --numeric-owner --mtime='2026-12-28 00:00Z' --transform='s,^$(FORTSEED),fortseed,;s,^,ffc-$(RELEASE)/,' \
		-cf build/ffc-$(RELEASE).tar $$(git ls-files) $(FORTSEED) -C $(abspath $(FORTFRONT)/../..) fortfront/src fortfront/LICENSE \
		-C $(abspath $(FORTRT)/../..) fortrt/src fortrt/LICENSE \
		-C $(abspath $(FORTBACK)/../..) fortback/src fortback/LICENSE
	gzip -n9 < build/ffc-$(RELEASE).tar > build/ffc-$(RELEASE).tar.gz
	cd build && sha256sum ffc-$(RELEASE).tar.gz | tee ffc-$(RELEASE).tar.gz.sha256

# By gfortran, with all checks
$(PROGRAMS:%=$(B)/host-%): $(B)/host-%: $(B)/%.f90 $(FORTSEED)/tests/bytes.f90
	@mkdir -p $@-files
	gfortran -std=f2018 -Wall -Werror -O1 -g -fcheck=all -fsanitize=undefined -fno-sanitize-recover -J $@-files -o $@ $^

# The command ffc with all it needs in one folder, bin has it also under the name gfortran for build systems. FAST_FLAGS: for gfortran
H := build/ffc
FAST_FLAGS := -O2
DRIVER := $(addprefix src/driver/,driver_files.f90 driver_system.f90 driver_words.f90 library_parts.f90 driver_objects.f90 whole_program.f90 object_writer.f90 driver_sources.f90 \
  mistake_list.f90) app/ffc.f90
# fortcheck finds what -Wall warns about. It needs fpm 0.14, and without it there are no warnings
command: $(addprefix $(H)/,fortran_to_a2 describe_file libffc.a library.parts library_fortos.x86_64 fortos_start.a2 a2 starter ffc)
	$(if $(shell command -v fpm),-+$(MAKE) $(H)/fortcheck)
FORTCHECK_COMMIT := 353e956d0a8122a88040a8b467f32f17cdbd3189
build/fortcheck-$(FORTCHECK_COMMIT)/fpm.toml:
	$(call fetch,fortcheck,$(FORTCHECK_COMMIT))
$(H)/fortcheck: build/fortcheck-$(FORTCHECK_COMMIT)/fpm.toml
	cd $(<D) && fpm install --profile release --prefix $(abspath $(<D))/installed
	@mkdir -p $(H)
	cp $(<D)/installed/bin/fortcheck $@
$(H)/ffc: $(DRIVER)
	@mkdir -p $@-files $(H)/bin
	gfortran -std=f2018 -Wall -Werror $(FAST_FLAGS) -J $@-files -o $@ $^
	for name in ffc gfortran cc gcc c++ g++; do ln -sf ../ffc $(H)/bin/$$name; done
# Its library has names of its own, because fortrt can also be a part of the program
OWN_NAMES := sed '/w_public_system_call/!s/fortrt_/ffc_rt_/g'
$(addprefix $(H)/,fortran_to_a2 describe_file): $(H)/%: $(B)/%.f90 $(FORTBACK)/bytes.f90
	@mkdir -p $@-files
	$(OWN_NAMES) $< > $@-files/$*.f90
	gfortran -std=f2018 $(FAST_FLAGS) -J $@-files -o $@ $@-files/$*.f90 $(FORTBACK)/bytes.f90
# The library as an archive for object files of their own
$(H)/make_archive: src/driver/driver_files.f90 src/driver/object_writer.f90 app/make_archive.f90
	@mkdir -p $@-files
	gfortran -std=f2018 -Wall -Werror $(FAST_FLAGS) -J $@-files -o $@ $^
$(B)/members.a2: $(B)/store_library $(LIBRARY)
	(echo '!$$fo language(2023) output(object)'; cat $(LIBRARY)) | $(SEED)/starter $< > $@
# What nearly every program needs is one member, because the linker spends its time on their number
CORE := ffc_rt_stop.announce_text ffc_rt_format_rules.check_format ffc_rt_shapes.copy_box \
  $(addprefix ffc_rt_transfer.,begin start item items set_text set_number set_internal get_number second_letter finish finish_program) \
  $(addprefix ffc_rt_boxes.,refit gather scatter new_array copy_elements has_no_gaps)
$(H)/libffc.a: $(H)/make_archive $(H)/fortran_to_a2 $(B)/members.a2 $(H)/library.x86_64 $(H)/descriptors.f90 $(wildcard src/object_*.a2 src/fortran/library/*.a2)
	(echo '!$$fo language(2023) links(c) output(functions)'; cat $(H)/library.x86_64) | $(H)/fortran_to_a2 > $@.functions
	cat src/object_start.a2 $(addprefix src/fortran/library/,system_call_x86_64.a2 float_state_x86_64.a2) > $@.start
	$(OWN_NAMES) $(B)/members.a2 | sed '/^\.global ffc_rt_transfer\.begin$$/r src/object_finish.a2' > $@.members
	(echo '!$$fo language(2023) links(c) output(object)'; cat $(H)/descriptors.f90 $(H)/library.x86_64) | $(H)/fortran_to_a2 > $@.descriptors
	$(H)/make_archive $@.parts $@.functions $@.descriptors $@.start $@.members
	ld -r $(CORE:%=-u %) -o $@.core.o $@.parts
	nm --defined-only $@.core.o | sed 's/.* //' > $@.core_names
	$(H)/make_archive $@.parts -without=$@.core_names $@.functions $@.descriptors $@.start $@.members
	rm -f $@
	printf 'create %s\naddmod %s\naddlib %s\nsave\nend\n' $@ $@.core.o $@.parts | ar -M
# What files need of the library: the interfaces of its modules, of which each file gets those that it uses
$(H)/make_library_parts: $(addprefix src/driver/,driver_files.f90 driver_words.f90 library_parts.f90) app/make_library_parts.f90
	@mkdir -p $@-files
	gfortran -std=f2018 -Wall -Werror $(FAST_FLAGS) -J $@-files -o $@ $^
$(H)/library.parts: $(H)/make_library_parts $(H)/library.x86_64
	$^ $@
$(H)/library.x86_64: $(B)/library.x86_64
	@mkdir -p $(H)
	$(OWN_NAMES) $< > $@
$(H)/library_fortos.x86_64: $(B)/library_fortos.x86_64
	@mkdir -p $(H)
	$(OWN_NAMES) $< > $@
$(H)/fortos_start.a2: $(START_FORTOS)
	@mkdir -p $(H)
	cat $^ > $@
$(H)/a2: $(SEED)/a2
	@mkdir -p $(H)
	cp $< $@
$(H)/starter: $(SEED)/starter
	@mkdir -p $(H)
	cp $< $@
# Procedures of the library that C and programs without its modules call. The library stands behind them, as behind a program
$(H)/descriptors.f90: $(FORTRT)/fortrt_descriptors.f90 $(FORTRT)/fortrt_omp_external.f90
	@mkdir -p $(H)
	sed "s/use.* fortrt_omp_lib/use omp_lib/" $^ | $(OWN_NAMES) > $@

# F1 built by gfortran with all checks writes the same, and its test programs are rejected, stopped or give the right output
$(B)/host-f1: $(FORTSEED)/first_stage.f90 chain/f1.f90 $(FORTSEED)/tests/bytes.f90
	@mkdir -p $@-files
	gfortran -std=f2008 -Wall -Wextra -Werror -Wno-integer-division -fcheck=all -fsanitize=undefined -fno-sanitize-recover -J $@-files -o $@ $^
# The Fortran of F0 is a part of that of F1, so F1 translates itself
$(B)/f1-by-f1: $(FORTSEED)/first_stage.f90 chain/f1.f90 $(B)/f1 chain/f1_runtime.a2
	cat $(FORTSEED)/first_stage.f90 chain/f1.f90 | $(SEED)/starter $(B)/f1 > $@.a2
	cat $@.a2 chain/f1_runtime.a2 $(FORTSEED)/runtime.a2 | $(SEED)/starter $(SEED)/a2 > $@
F1_TESTS := $(patsubst test/f1/%.f90,$(B)/f1-tests/%.passed,$(wildcard test/f1/*.f90))
test-f1: $(F1_TESTS) $(B)/host-f1 $(B)/fortran_to_a2 $(B)/f1-by-f1
	$(B)/host-f1 < $(B)/fortran_to_a2.f90 | cmp - $(B)/fortran_to_a2.a2
	$(SEED)/starter $(B)/f1-by-f1 < $(B)/fortran_to_a2.f90 | cmp - $(B)/fortran_to_a2.a2
	@echo "F1 translates $(words $(F1_TESTS)) test programs correctly"
$(B)/f1-tests/rejected_%.passed: test/f1/rejected_%.f90 $(B)/f1
	@mkdir -p $(@D)
	$(SEED)/starter $(B)/f1 < $< > /dev/null 2> $@.error; test $$? = 1
	@test -s $@.error && touch $@
$(B)/f1-tests/%.program: test/f1/%.f90 $(B)/f1 chain/f1_runtime.a2
	@mkdir -p $(@D)
	$(SEED)/starter $(B)/f1 < $< > $@.a2
	cat $@.a2 chain/f1_runtime.a2 $(FORTSEED)/runtime.a2 | $(SEED)/starter $(SEED)/a2 > $@
$(B)/f1-tests/stopped_%.passed: $(B)/f1-tests/stopped_%.program
	$(SEED)/starter $< > /dev/null 2> $@.error; test $$? = 2
	@test -s $@.error && touch $@
$(B)/f1-tests/%.passed: $(B)/f1-tests/%.program test/f1/%.expected test/f1/%.input
	$(SEED)/starter $< < test/f1/$*.input | cmp - test/f1/$*.expected
	@touch $@

test: test-f1 test-random test-compilers test-ir test-c test-fortran test-rejected test-programs test-command
# Random programs with F1 and with gfortran, which have to print the same. The first number is shown
$(B)/random_programs: $(FORTSEED)/tests/tools.f90 test/random/random_programs.f90
	@mkdir -p $@-files
	gfortran -std=f2018 -Wall -Werror -Wno-integer-division -O1 -J $@-files -o $@ $^
test-random: $(B)/f1 $(SEED)/a2 $(B)/random_programs
	@mkdir -p $(B)/random && cp $(B)/f1 $(SEED)/a2 $(B)/random
	RUN=$(SEED)/starter FORTSEED=$(abspath $(FORTSEED)) RUNTIME="chain/f1_runtime.a2 $(FORTSEED)/runtime.a2" $(B)/random_programs $(B)/random
test-compilers: all
	sh test/compilers.sh $(B)
test-ir: all
	python3 test/ir.py $(B) $(SEED)
test-c: all
	python3 test/c.py $(B) $(SEED) $(FORTRT)
test-fortran: all $(B)/random_programs
	python3 test/fortran.py $(B) $(FORTSEED) $(FORTRT)
# Programs that ffc cannot translate end with status 1 and the message in .expected
test-rejected: $(B)/host-fortran_to_a2 $(B)/library.x86_64
	@mkdir -p $(B)/rejected
	@for file in test/rejected/*.f90; do name=$$(basename $$file .f90); \
	  cat $$file $(B)/library.x86_64 | $(B)/host-fortran_to_a2 > /dev/null 2> $(B)/rejected/$$name; status=$$?; \
	  test $$status = 1 && grep -qF "$$(cat test/rejected/$$name.expected)" $(B)/rejected/$$name || \
	    { echo "$$name: status $$status"; cat $(B)/rejected/$$name; exit 1; }; done
	@echo "rejected programs get their message"
test-fortran-core: all $(B)/test-fortran
	@parts=; for part in 1 2 3 4 5 6 7 8; do mkdir -p $(B)/test-work/fortran/$$part; \
	  $(B)/test-fortran $(B) $(FORTSEED) $(FORTRT) $(CURDIR)/src $$part 8 $(FILTER) & parts="$$parts $$!"; done; \
	failed=0; for part in $$parts; do wait $$part || failed=1; done; exit $$failed
$(B)/test-fortran: test/harness.f90 test/fortran.f90
	@mkdir -p $(B)/test-work/modules
	gfortran -std=f2018 -Wall -Werror -O1 -J $(B)/test-work/modules -o $@ test/harness.f90 test/fortran.f90
# The command ffc builds a program as fpm, CMake and Make do
test-command: command $(H)/fortcheck
	@mkdir -p $(B)/command
	gfortran -std=f2018 -Wall -Werror -o $(B)/command/test test/command.f90
	$(B)/command/test $(abspath $(H)/bin/gfortran) $(B)/command $(abspath test/command)
test-programs: all
	python3 test/programs.py $(B) $(SEED) $(FORTFRONT)/../test/programs

.PHONY: all command test test-f1 test-random test-compilers test-ir test-c test-fortran test-rejected test-programs test-command
