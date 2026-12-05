submodule (session_program_lowering_impl) top
    !! `top` procedures, moved out of `session_program_lowering_top.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

contains

    subroutine lower_program_to_liric_exe(arena, root_index, output_path, &
                                          error_msg, include_paths, link_objects, &
                                          backend, opt_level, lazy_mode)

        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        character(len=*), intent(in) :: output_path
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=*), intent(in), optional :: include_paths(:)
        character(len=*), intent(in), optional :: link_objects(:)
        integer, intent(in), optional :: backend
        integer, intent(in), optional :: opt_level
        logical, intent(in), optional :: lazy_mode
        call lower_program_to_liric_path(arena, root_index, output_path, &
                                         .true., error_msg, include_paths, &
                                         link_objects, backend, opt_level, &
                                         lazy_mode)
    end subroutine lower_program_to_liric_exe
    subroutine lower_program_to_liric_object(arena, root_index, output_path, &
                                             error_msg, include_paths, backend, &
                                             opt_level, lazy_mode)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        character(len=*), intent(in) :: output_path
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=*), intent(in), optional :: include_paths(:)
        integer, intent(in), optional :: backend
        integer, intent(in), optional :: opt_level
        logical, intent(in), optional :: lazy_mode
        call lower_program_to_liric_path(arena, root_index, output_path, &
                                         .false., error_msg, include_paths, &
                                         backend=backend, opt_level=opt_level, &
                                         lazy_mode=lazy_mode)
    end subroutine lower_program_to_liric_object
    subroutine lower_program_to_liric_path(arena, root_index, output_path, &
                                           emit_executable, error_msg, &
                                           include_paths, link_objects, backend, &
                                           opt_level, lazy_mode)
        type(ast_arena_t), target, intent(in) :: arena
        integer, intent(in) :: root_index
        character(len=*), intent(in) :: output_path
        character(len=*), intent(in), optional :: include_paths(:)
        character(len=*), intent(in), optional :: link_objects(:)
        integer, intent(in), optional :: backend
        integer, intent(in), optional :: opt_level
        logical, intent(in), optional :: lazy_mode
        logical, intent(in) :: emit_executable
        character(len=:), allocatable, intent(out) :: error_msg
        type(lowering_context_t) :: context
        type(lr_operand_desc_t) :: return_value
        type(lr_session_config_t) :: session_config
        integer(c_int32_t) :: argc_vreg
        integer(c_int32_t) :: argv_vreg
        logical :: needs_main
        call validate_program(arena, root_index, error_msg, lazy_mode)
        if (len_trim(error_msg) > 0) return
        ! Linking an executable needs a main program unit. A procedure-only root
        ! supplies none, so say so instead of emitting a do-nothing main (#416).
        ! A module-only unit keeps its established no-op executable (#284).
        if (emit_executable .and. unit_is_procedure_only(arena, root_index)) then
            error_msg = 'no main program unit: a procedure-only translation '// &
                'unit compiles to an object (-c), not an executable'
            return
        end if
        session_config = lr_session_config_t()
        if (present(backend)) then
            select case (backend)
            case (1, 3)
                session_config%backend = int(backend, c_int)
            case default
                error_msg = 'unsupported codegen backend'
                return
            end select
        end if
        if (present(opt_level)) session_config%opt_level = int(opt_level, c_int)
        call liric_session_create(context%session, error_msg, session_config)
        if (len_trim(error_msg) > 0) return
        ! The runtime reaches an emitted executable by being linked into it
        ! (see emit_executable_output and ffc_runtime_link, #565), not by
        ! installing a separately built archive into the session. Nothing is
        ! configured here, so there is no unset-configuration case and no
        ! inline-runtime fallback to fall into.
        allocate(context%symbols(16))
        allocate(context%derived_types(8))
        allocate(context%module_exports(4))
        allocate(context%function_names(8))
        allocate(context%function_value_kinds(8))
        context%function_value_kinds = VALUE_I32
        context%arena => arena
        if (present(lazy_mode)) context%lazy_mode = lazy_mode
        call expand_subroutine_entries(context, error_msg)
        if (len_trim(error_msg) > 0) return
        ! A module-only unit compiled to an object is linked beside the main and
        ! sibling module objects. Tag its per-unit .ffc content globals with a
        ! prefix derived from the output path so their counter-numbered names do
        ! not collide across those objects at link time (#284).
        if (.not. emit_executable .and. &
            .not. unit_defines_main(arena, root_index)) then
            context%unit_symbol_prefix = unit_prefix_from_path(output_path)
        end if
        context%root_index = root_index
        if (present(include_paths)) then
            context%include_paths = include_paths
            context%include_path_count = size(include_paths)
        else
            allocate (character(len=1) :: context%include_paths(0))
            context%include_path_count = 0
        end if
        needs_main = emit_executable .or. unit_defines_main(arena, root_index)
        context%unit_is_module_only = .not. needs_main
        if (.not. prepare_liric_print_runtime(context%session, &
                                              context%i32_print_format_id, &
                                              context%str_print_format_id, &
                                              error_msg, &
                                              context%i64_print_format_id, &
                                              context%i8_print_format_id, &
                                              context%i16_print_format_id)) then
            call destroy(context%session)
            return
        end if
        if (.not. synthesize_real8_printer(context%session, error_msg)) then
            call destroy(context%session)
            return
        end if
        if (.not. synthesize_real4_printer(context%session, error_msg)) then
            call destroy(context%session)
            return
        end if
        if (.not. synthesize_get_arg_helper(context%session, error_msg)) then
            call destroy(context%session)
            return
        end if
        if (.not. synthesize_complex4_printer(context%session, error_msg)) then
            call destroy(context%session)
            return
        end if
        if (.not. synthesize_complex8_printer(context%session, error_msg)) then
            call destroy(context%session)
            return
        end if
        call check_dummy_intent_definitions(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call collect_program_parameters(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call collect_derived_type_definitions(arena, root_index, context, &
                                              error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! A multi-unit source stores its explicit PROGRAM below the container,
        ! while collect_derived_type_definitions handles only the container's
        ! direct children.  Register types declared in that nested program
        ! before declaration metadata resolves their uses (#2888).
        call collect_nested_program_derived_types(arena, root_index, context, &
                                                  error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Parameterized derived types (#411): every declaration naming a PDT
        ! with constant actual parameters gets a concrete cached layout.
        call instantiate_pdt_declarations(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Vtables are const globals with relocations: like every other global
        ! with a data-section initializer they must exist before any procedure
        ! body is compiled (#420). They come after PDT instantiation so an
        ! instantiated layout is a registered type by the time its vtable is
        ! emitted.
        call emit_type_vtables(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call collect_module_exports(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call collect_internal_function_names(arena, root_index, context, &
                                             error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Resolve every scalar/array declaration by FortFront identity before
        ! any procedure or main body emits executable code (#457). Storage is
        ! still materialized in the active procedure; this pass only records
        ! declaration metadata and rejects identity conflicts.
        call collect_resolved_declarations(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Internal procedures are emitted before the main body, so ordinary
        ! local declarations have not populated the parent symbol table yet.
        ! Materialise storage for any declaration whose FortFront binding is
        ! referenced from a host scope before lowering those procedures (#330).
        call collect_host_associated_symbols(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call collect_statement_functions(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Saved-local globals must exist before any function body is compiled:
        ! a global created mid-compile is direct-address patched and skips its
        ! data-section initializer, so emit them all up front (#1541).
        call emit_saved_local_globals(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! COMMON-block globals share the same up-front emission requirement so
        ! BLOCK DATA initialisers reach the data section (#1578, #1900).
        call emit_common_block_globals(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! EQUIVALENCE groups share storage; emit their globals up front for the
        ! same data-section reason as COMMON (#280, issue_1745).
        call emit_equivalence_globals(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call assert_declaration_collection_complete(context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Record which Lazy procedures FortFront monomorphized, before any call
        ! is lowered against the untyped original they left behind (#437).
        call collect_lazy_specializations(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! An intrinsic passed as an actual argument needs a reference-ABI thunk,
        ! and a thunk is a function: emit them before any procedure body (#606).
        call emit_intrinsic_procedure_thunks(arena, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call lower_internal_functions(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Globals must exist before module procedures so their bodies can bind
        ! module variables to the interned global address (#263).
        call lower_module_variables(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! Seed inferred symbols from FortFront type info for variables with no
        ! explicit declaration (#262). Runs after module variables so USE-imported
        ! names are already in the symbol table and not shadowed by inferred seeds.
        call collect_inferred_symbols(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! A bare module compiled on its own may USE another module resolved from
        ! a .fmod. Its procedures reference those imports, so process the module
        ! USE statements before lowering the procedure bodies (#284).
        call import_bare_module_use_dependencies(arena, root_index, context, &
                                                 error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        call lower_module_procedures(arena, root_index, context, error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        ! A bare-module or block-data object defines no main. Emitting one would
        ! collide with the linked program's main when the object is a separate
        ! compilation prerequisite (#284), so it is skipped for object output.
        if (needs_main) then
            if (.not. begin_i32_main(context%session, error_msg, argc_vreg, &
                                     argv_vreg)) then
                call destroy(context%session)
                return
            end if
            context%argc_value = i32_vreg(context%session, argc_vreg)
            context%argv_value = ptr_vreg(context%session, argv_vreg)
            context%has_command_args = .true.
            call materialize_host_character_globals(context, error_msg)
            if (len_trim(error_msg) > 0) then
                call destroy(context%session)
                return
            end if
        end if
        call lower_program_return(arena, root_index, context, return_value, &
                                  error_msg)
        if (len_trim(error_msg) > 0) then
            call destroy(context%session)
            return
        end if
        if (needs_main .and. .not. context%current_block_terminated) then
            if (.not. emit_ret_i32_operand(context%session, return_value, &
                                                           error_msg)) then
                call destroy(context%session)
                return
            end if
        end if
        if (emit_executable) then
            if (.not. emit_executable_output(context%session, output_path, &
                                             link_objects, .true., &
                                             error_msg)) then
                call destroy(context%session)
                return
            end if
        else
            if (needs_main) then
                if (.not. finish_and_emit_object(context%session, output_path, &
                                                                 error_msg)) then
                    call destroy(context%session)
                    return
                end if
            else
                if (.not. emit_object_no_active_function(context%session, &
                        output_path, error_msg)) then
                    call destroy(context%session)
                    return
                end if
            end if
            ! Emit a sibling .fmod for each module compiled with -c.
            if (context%module_export_count > 0) then
                call emit_module_fmod_artifacts(arena, context, output_path, &
                                                error_msg)
                if (len_trim(error_msg) > 0) then
                    call destroy(context%session)
                    return
                end if
            end if
        end if
        call destroy(context%session)
        call set_empty(error_msg)
    end subroutine lower_program_to_liric_path

    subroutine collect_nested_program_derived_types(arena, root_index, context, &
                                                    error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: i, j, type_index
        character(len=:), allocatable :: node_type
        integer, allocatable :: body_indices(:)

        call set_empty(error_msg)
        do i = 1, arena%size
            if (i == root_index .or. .not. node_exists(arena, i)) cycle
            node_type = get_node_type_at(arena, i)
            if (node_type /= 'program_node' .and. node_type /= 'program') cycle
            select type (program => arena%entries(i)%node)
            type is (program_node)
                if (.not. allocated(program%body_indices)) cycle
                body_indices = program%body_indices
            class default
                cycle
            end select
            ! Do not call collect_derived_type_definitions here: that routine
            ! resets the table, which would discard module types already
            ! registered from the other direct child of the container.
            call reserve_derived_type_names(arena, body_indices, context)
            do j = 1, size(body_indices)
                if (.not. node_exists(arena, body_indices(j))) cycle
                select type (decl => arena%entries(body_indices(j))%node)
                type is (derived_type_node)
                    call lower_derived_type_definition(decl, context, error_msg)
                    if (len_trim(error_msg) > 0) return
                    type_index = find_derived_type(context, trim(decl%name))
                    if (type_index > 0 .and. context%derived_types(type_index)% &
                        layout_registered) then
                        call emit_type_info_constant(context, type_index, error_msg)
                        if (len_trim(error_msg) > 0) return
                    end if
                end select
            end do
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine collect_nested_program_derived_types

    subroutine assert_declaration_collection_complete(context, error_msg)
        !! Executable lowering may only begin after all declaration bindings
        !! have been collected. Keep this guard at the transition from global
        !! setup to procedure/body emission so new lowering paths cannot bypass
        !! the scoped declaration model (#332).
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable, intent(out) :: error_msg

        if (.not. context%declaration_collection_complete) then
            error_msg = 'executable lowering started before declaration collection completed'
            return
        end if
        call set_empty(error_msg)
    end subroutine assert_declaration_collection_complete

    function unit_prefix_from_path(path) result(prefix)
        ! A short, bounded, collision-resistant token for a module object's
        ! per-unit .ffc content globals, derived from a djb2 hash of the output
        ! path. Bounded length keeps the emitted symbol names inside their fixed
        ! buffers; distinct objects in one link have distinct paths, hence
        ! distinct prefixes (#284).
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: prefix
        integer(c_int64_t) :: hash
        integer :: i
        character(len=8) :: hex

        hash = 5381_c_int64_t
        do i = 1, len_trim(path)
            hash = iand(hash * 33_c_int64_t + int(iachar(path(i:i)), c_int64_t), &
                        int(z'FFFFFFFF', c_int64_t))
        end do
        write (hex, '(Z8.8)') int(hash, c_int32_t)
        prefix = 'u'//hex//'.'
    end function unit_prefix_from_path

    logical function unit_defines_main(arena, root_index) result(has_main)
        ! Whether the compilation unit contains a main program that requires a
        ! `main` symbol. A bare module or block-data unit does not; a
        ! multi-unit container does only when it holds a program node.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        character(len=:), allocatable :: node_type, ff_error
        integer, allocatable :: body_indices(:)
        integer :: i

        node_type = get_node_type_at(arena, root_index)
        if (node_type == 'module_node' .or. node_type == 'module' .or. &
            is_submodule_unit(node_type) .or. &
            node_type == 'block_data_node' .or. node_type == 'block_data') then
            has_main = .false.
            return
        end if
        if (node_type == 'multi_unit_container') then
            has_main = .false.
            call get_unit_body_indices(arena, root_index, body_indices, ff_error)
            if (len_trim(ff_error) > 0 .or. .not. allocated(body_indices)) return
            do i = 1, size(body_indices)
                if (is_program_node(arena, body_indices(i))) then
                    has_main = .true.
                    return
                end if
            end do
            return
        end if
        ! A source holding nothing but top-level procedures parses as a program
        ! whose body is exactly those procedure definitions. It is a
        ! procedure-only translation unit, not a main program (#416): emitting
        ! main would collide with the driver it links against.
        if (unit_is_procedure_only(arena, root_index)) then
            has_main = .false.
            return
        end if
        has_main = .true.
    end function unit_defines_main

    logical function unit_is_procedure_only(arena, root_index) result(procs_only)
        ! Whether the root holds top-level procedure definitions and nothing
        ! else: no main program, no module, no executable statement (#416).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        character(len=:), allocatable :: node_type, ff_error
        integer, allocatable :: body_indices(:)
        integer :: i
        integer :: allowed_programs

        procs_only = .false.
        node_type = get_node_type_at(arena, root_index)
        if (node_type /= 'program_node' .and. node_type /= 'program' .and. &
            node_type /= 'multi_unit_container') return
        call get_unit_body_indices(arena, root_index, body_indices, ff_error)
        if (len_trim(ff_error) > 0) return
        if (.not. allocated(body_indices)) return
        if (size(body_indices) == 0) return
        do i = 1, size(body_indices)
            if (.not. body_index_is_procedure_def(arena, body_indices(i))) return
        end do
        ! An explicit (even empty) PROGRAM unit keeps its own program node in
        ! the arena beside the wrapper FortFront builds for the file, so the
        ! source does define a main program and is not procedure-only.
        allowed_programs = 0
        if (node_type /= 'multi_unit_container') allowed_programs = 1
        if (program_node_count(arena) > allowed_programs) return
        procs_only = .true.
    end function unit_is_procedure_only

    integer function program_node_count(arena) result(count)
        ! How many PROGRAM units the arena holds, including the wrapper node
        ! FortFront synthesizes for a file with no explicit program.
        type(ast_arena_t), intent(in) :: arena
        integer :: i

        count = 0
        do i = 1, arena%size
            if (.not. node_exists(arena, i)) cycle
            if (is_program_node(arena, i)) count = count + 1
        end do
    end function program_node_count

    logical function body_index_is_procedure_def(arena, node_index) result(is_proc)
        ! Whether a program-body entry defines a procedure rather than a
        ! declaration or executable statement.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index

        is_proc = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (nd => arena%entries(node_index)%node)
        type is (function_def_node)
            is_proc = .true.
        type is (subroutine_def_node)
            is_proc = .true.
        end select
    end function body_index_is_procedure_def

    subroutine import_bare_module_use_dependencies(arena, root_index, context, &
                                                   error_msg)
        ! Import the USE dependencies of a module-only compilation unit (a bare
        ! module or a container of modules with no main program). Its procedure
        ! bodies reference entities of the used modules, resolved from their
        ! .fmod artefacts, so the imports must register before the bodies are
        ! lowered (#284). A unit that defines a main program keeps its existing
        ! body-walk USE handling and is left untouched.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: node_type, ff_error
        integer, allocatable :: body_indices(:)
        integer :: i

        call set_empty(error_msg)
        if (unit_defines_main(arena, root_index)) return
        node_type = get_node_type_at(arena, root_index)
        if (node_type == 'module_node' .or. node_type == 'module') then
            call import_one_module_use_statements(arena, root_index, context, &
                                                  error_msg)
            return
        end if
        call get_unit_body_indices(arena, root_index, body_indices, ff_error)
        if (len_trim(ff_error) > 0 .or. .not. allocated(body_indices)) return
        do i = 1, size(body_indices)
            node_type = get_node_type_at(arena, body_indices(i))
            if (node_type /= 'module_node' .and. node_type /= 'module') cycle
            call import_one_module_use_statements(arena, body_indices(i), &
                                                  context, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine import_bare_module_use_dependencies

    subroutine import_one_module_use_statements(arena, module_index, context, &
                                                error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: module_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: mod_name, ff_error
        integer, allocatable :: decl_indices(:), proc_indices(:)
        integer :: i

        call set_empty(error_msg)
        call get_module_body_info(arena, module_index, mod_name, decl_indices, &
                                  proc_indices, ff_error)
        if (len_trim(ff_error) > 0) then
            error_msg = ff_error
            return
        end if
        if (.not. allocated(decl_indices)) return
        do i = 1, size(decl_indices)
            if (.not. node_exists(arena, decl_indices(i))) cycle
            call import_module_use_at_index(arena, decl_indices(i), context, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine import_one_module_use_statements

    subroutine import_module_use_at_index(arena, node_index, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        select type (node => arena%entries(node_index)%node)
        type is (use_statement_node)
            if (.not. module_use_is_resolvable(arena, context, node)) return
            call import_module_derived_types(arena, node, context, error_msg)
        end select
    end subroutine import_module_use_at_index

    logical function module_use_is_resolvable(arena, context, use_node) &
            result(resolvable)
        ! Whether a bare module's USE target can be imported: defined in this
        ! unit, an intrinsic module, or resolvable from a .fmod on the include
        ! path. An unresolvable USE in a module-only object is tolerated (as it
        ! was before separate-compilation import), so a module that merely names
        ! an absent module still compiles; a genuine reference to a missing
        ! entity fails later at its own site (#284).
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(in) :: context
        type(use_statement_node), intent(in) :: use_node
        character(len=:), allocatable :: lowered, name

        resolvable = .false.
        if (.not. allocated(use_node%module_name)) return
        name = trim(use_node%module_name)
        lowered = lowercase_text(name)
        if (find_module_export_index(context, lowered) > 0) resolvable = .true.
        if (module_defined_in_unit(arena, lowered)) resolvable = .true.
        if (is_intrinsic_module(name)) resolvable = .true.
        if (len_trim(find_fmod_on_path(context, name)) > 0) resolvable = .true.
    end function module_use_is_resolvable

    logical function emit_executable_output(session, output_path, &
                                            link_objects, close_main, &
                                            error_msg) result(ok)
        ! Emit the executable, statically linking any separately compiled
        ! prerequisite objects (#284). close_main finishes the session's main.
        type(liric_session_t), intent(inout) :: session
        character(len=*), intent(in) :: output_path
        character(len=*), intent(in), optional :: link_objects(:)
        logical, intent(in) :: close_main
        character(len=:), allocatable, intent(out) :: error_msg
        integer, parameter :: PATH_BUFFER_LEN = 4096
        character(len=:), allocatable :: runtime_input
        character(len=PATH_BUFFER_LEN), allocatable :: inputs(:)
        integer :: n, i

        ok = .false.
        ! Every emitted executable is linked against the ffc runtime, so a
        ! lowered runtime call always resolves. There is no unlinked variant
        ! and no inline fallback: when the runtime cannot be provided, this
        ! fails by name (#565).
        call ffc_runtime_link_input(runtime_input, error_msg)
        if (len_trim(error_msg) > 0) return
        if (len_trim(runtime_input) > PATH_BUFFER_LEN) then
            error_msg = 'ffc runtime link input path is too long: '// &
                runtime_input
            return
        end if

        n = 0
        if (present(link_objects)) n = size(link_objects)
        allocate (inputs(n + 1))
        do i = 1, n
            inputs(i) = link_objects(i)
        end do
        inputs(n + 1) = runtime_input

        if (close_main) then
            ok = finish_and_emit_exe_objects(session, output_path, inputs, &
                                             error_msg)
        else
            ok = emit_exe_objects(session, output_path, inputs, error_msg)
        end if
    end function emit_executable_output

    subroutine link_objects_to_liric_exe(output_path, link_objects, error_msg)
        ! ffc a.o b.o -o prog: no source to lower, only the objects (one of
        ! them holding the main program) and the runtime to link.
        character(len=*), intent(in) :: output_path
        character(len=*), intent(in) :: link_objects(:)
        character(len=:), allocatable, intent(out) :: error_msg
        type(liric_session_t) :: session
        type(lr_session_config_t) :: session_config

        session_config = lr_session_config_t()
        call liric_session_create(session, error_msg, session_config)
        if (len_trim(error_msg) > 0) return
        if (emit_executable_output(session, output_path, link_objects, &
                                   .false., error_msg)) call set_empty(error_msg)
        call destroy(session)
    end subroutine link_objects_to_liric_exe
    subroutine validate_program(arena, root_index, error_msg, lazy_mode)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        character(len=:), allocatable, intent(out) :: error_msg
        logical, intent(in), optional :: lazy_mode
        logical :: is_lazy
        is_lazy = .false.
        if (present(lazy_mode)) is_lazy = lazy_mode
        if (root_index <= 0) then
            error_msg = 'FortFront did not return a root program index'
            return
        end if
        if (.not. node_exists(arena, root_index)) then
            error_msg = 'FortFront root index does not reference an AST node'
            return
        end if
        if (get_node_type_at(arena, root_index) == 'program_node' .or. &
            get_node_type_at(arena, root_index) == 'program') then
            continue
        else if (get_node_type_at(arena, root_index) == &
                 'mixed_construct_container') then
            ! Lazy source mixing a top-level procedure with bare main-program
            ! statements parses to a mixed_construct_container. It lowers like a
            ! program: explicit procedures become contained functions, implicit
            ! statements become the main body (#266, #275). Constructs the body
            ! still rejects (derived types, modules) keep their own diagnostics.
            continue
        else if (get_node_type_at(arena, root_index) == &
                 'multi_unit_container') then
            ! Several top-level units parsed from one source (a module plus its
            ! program, separate compilation tests). FortFront aggregates them
            ! under this container (#2830). lower_program_return walks the body,
            ! lowering the nested program and emitting module diagnostics.
            continue
        else if (get_node_type_at(arena, root_index) == 'module_node' .or. &
                 get_node_type_at(arena, root_index) == 'module') then
            ! A bare module unit is accepted only when it declares no symbols;
            ! lower_program_return walks the body and emits targeted diagnostics
            ! for module-defined procedures, types, and constants.
            continue
        else if (is_submodule_unit(get_node_type_at(arena, root_index))) then
            ! A submodule compiled as its own unit contributes only its module
            ! procedures, emitted under the parent module's mangling; the unit
            ! itself has no main program, so it lowers to an empty main exactly
            ! as a bare module unit does (#297).
            continue
        else if (get_node_type_at(arena, root_index) == 'block_data_node' .or. &
                 get_node_type_at(arena, root_index) == 'block_data') then
            ! A standalone BLOCK DATA unit only initialises COMMON storage; with
            ! no program to consume it, it lowers to an empty main (#2809).
            continue
        else
            call unsupported_feature_error('program unit', &
                                           get_node_line(arena, root_index), &
                                           get_node_column(arena, root_index), &
                                           'direct LIRIC session only lowers '// &
                                           'top-level programs', error_msg)
            return
        end if
        call check_array_constructor_type_specs(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_boz_in_array_constructors(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_boz_literal_contexts(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_assumed_size_dimension_order(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_intrinsic_external_conflict(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_function_result_save(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_duplicate_contained_procedures(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_bit_intrinsic_arg_ranges(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_scope_nonconstant_bounds(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_derived_type_names_not_intrinsic(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_character_length_specs(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_gcc_calling_convention_assignments(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_scope_class_declarations(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_automatic_storage_association(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_data_statement_restrictions(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_data_source_forms(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_format_specifications(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_array_constructor_compatibility(arena, error_msg, is_lazy)
        if (len_trim(error_msg) > 0) return
        call check_pointer_target_contracts(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_declaration_conflicts(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_constant_initialization_exprs(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_constant_expression_overflow(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_alloc_pointer_targets(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_generic_interface_forms(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_storage_association_restrictions(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_purity_attribute_restrictions(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_result_and_entry_rules(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_derived_type_definition_forms(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_private_component_access(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_data_allocatable_components(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_io_control_source(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_namelist_members(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call check_array_shape_expressions(arena, error_msg)
        if (len_trim(error_msg) > 0) return
        call set_empty(error_msg)
    end subroutine validate_program
    subroutine lower_program_return(arena, root_index, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: root_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: mod_name, ff_error
        integer, allocatable :: body_indices(:), mod_declaration_indices(:), &
                                mod_procedure_indices(:)
        integer :: i
        integer :: j
        logical :: has_executable_statements
        logical :: has_nested_program
        logical :: data_flushed
        value = i32_immediate(context%session, 0_c_int64_t)
        context%current_block_terminated = .false.
        has_executable_statements = .false.
        has_nested_program = .false.
        call set_empty(error_msg)
        if (get_node_type_at(arena, root_index) == 'program_node' .or. &
            get_node_type_at(arena, root_index) == 'program' .or. &
            get_node_type_at(arena, root_index) == 'mixed_construct_container' .or. &
            get_node_type_at(arena, root_index) == 'multi_unit_container') then
            call get_unit_body_indices(arena, root_index, body_indices, ff_error)
            if (len_trim(ff_error) > 0) then
                error_msg = ff_error
                return
            end if
            if (.not. allocated(body_indices)) return
            ! Check if there's a program_node in the body (multi-unit source)
            has_nested_program = .false.
            do i = 1, size(body_indices)
                if (is_program_node(arena, body_indices(i))) then
                    has_nested_program = .true.
                    exit
                end if
            end do
            ! A body carrying statement labels needs GOTO-aware lowering: labels
            ! become LIRIC blocks and scalar locals move to memory so values
            ! survive arbitrary branch edges without manual phi placement (#270).
            if (body_has_statement_labels(arena, body_indices)) then
                call lower_labeled_program_body(arena, body_indices, &
                                                has_nested_program, context, &
                                                value, error_msg)
                return
            end if
            ! Process body elements. DATA statements are specification-class:
            ! they initialise variables before execution begins regardless of
            ! their textual position, so they are deferred and flushed once,
            ! ahead of the first executable statement (#2349/#2251/#2252).
            data_flushed = .false.
            do i = 1, size(body_indices)
                if (is_internal_procedure_entry(arena, body_indices(i))) cycle
                if (is_submodule_unit(get_node_type_at(arena, body_indices(i)))) then
                    ! A submodule's procedures are emitted upstream against the
                    ! parent module (#292); the unit itself carries no body code.
                    cycle
                end if
                if (get_node_type_at(arena, body_indices(i)) == 'module_node' .or. &
                    get_node_type_at(arena, body_indices(i)) == 'module') then
                    ! A module unit contributes no in-body statement: its
                    ! procedures and variables are emitted upstream by
                    ! lower_module_procedures / lower_module_variables. A file of
                    ! one or more top-level modules with no main program then
                    ! lowers to a no-op main, matching gfortran's own empty-object
                    ! result for a module-only unit (#275, #284).
                    cycle
                end if
                ! FortFront expands each DATA statement into the data_statement
                ! node plus suppress_codegen assignments at the DATA's textual
                ! position. Both are skipped here; DATA values are applied once
                ! by flush_data_statements as program initialisation so source
                ! ordering against executable assignments matches gfortran.
                if (is_data_statement_at(arena, body_indices(i))) cycle
                if (is_suppressed_assignment_at(arena, body_indices(i))) cycle
                if (.not. data_flushed .and. &
                    .not. is_specification_statement_at(arena, body_indices(i))) then
                    call flush_data_statements(arena, body_indices, context, &
                                               error_msg, .true.)
                    if (len_trim(error_msg) > 0) return
                    data_flushed = .true.
                end if
                call lower_statement(arena, body_indices(i), context, &
                                     value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (context%current_block_terminated) return
                has_executable_statements = .true.
            end do
            if (.not. data_flushed) then
                call flush_data_statements(arena, body_indices, context, error_msg, &
                                           .true.)
                if (len_trim(error_msg) > 0) return
            end if
        else if (get_node_type_at(arena, root_index) == 'module_node' .or. &
                 get_node_type_at(arena, root_index) == 'module') then
            call get_module_body_info(arena, root_index, &
                                      mod_name, mod_declaration_indices, &
                                      mod_procedure_indices, ff_error)
            if (len_trim(ff_error) > 0) then
                error_msg = ff_error
                return
            end if
            call lower_module_unit(arena, mod_name, mod_declaration_indices, &
                                   mod_procedure_indices, context, error_msg)
        else if (is_submodule_unit(get_node_type_at(arena, root_index))) then
            ! A submodule compiled as its own unit emits only its module
            ! procedures, which lower_module_procedures already emitted under
            ! the parent module's mangling; the unit itself has no body (#297).
            call set_empty(error_msg)
        else if (get_node_type_at(arena, root_index) == 'block_data_node' .or. &
                 get_node_type_at(arena, root_index) == 'block_data') then
            ! A standalone BLOCK DATA unit emits no executable code; its COMMON
            ! initialisers were folded into the slot globals by the pre-pass and
            ! the empty main just returns 0 (#2809).
            call set_empty(error_msg)
        else
            error_msg = 'ffc direct-session lowering only supports a program node'
        end if
    end subroutine lower_program_return

    subroutine lower_module_unit(arena, mod_name, declaration_indices, &
                                 procedure_indices, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: mod_name
        integer, intent(in) :: declaration_indices(:)
        integer, intent(in) :: procedure_indices(:)
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: node_type
        integer :: i, value_kind, status

        ! A module of compile-time exports (named constants and derived-type
        ! definitions) lowers to no runtime code: the constants are folded at
        ! use sites and the types are layout-only. Module procedures are emitted
        ! upstream by lower_module_procedures (#119, #263), and supported scalar
        ! module variables are given globals by lower_module_variables (#263).
        ! Here the walk diagnoses any module declaration that is neither a named
        ! constant nor a supported scalar variable (e.g. a module array), which
        ! still has no storage. An empty module is a no-op.
        do i = 1, size(declaration_indices)
            if (.not. node_exists(arena, declaration_indices(i))) cycle
            node_type = get_node_type_at(arena, declaration_indices(i))
            if (node_type == 'implicit_statement_node' .or. &
                node_type == 'implicit_statement' .or. &
                node_type == 'derived_type_node' .or. &
                node_type == 'derived_type') cycle
            if (node_type == 'declaration') then
                if (module_declaration_is_parameter(arena, &
                                                    declaration_indices(i))) cycle
                if (module_declaration_is_procedure(arena, &
                                                    declaration_indices(i))) cycle
                call module_variable_kind(arena, declaration_indices(i), &
                                          value_kind, status, context, error_msg)
                if (status /= MODVAR_OK) return
            end if
        end do
        call set_empty(error_msg)
    end subroutine lower_module_unit

    logical function module_declaration_is_parameter(arena, node_index)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index

        module_declaration_is_parameter = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (decl => arena%entries(node_index)%node)
        type is (declaration_node)
            module_declaration_is_parameter = decl%is_parameter
        end select
    end function module_declaration_is_parameter

    logical function module_declaration_is_procedure(arena, node_index)
        ! A module-level PROCEDURE declaration statement (procedure(iface) :: p)
        ! names an external procedure with an explicit interface. It has no
        ! module-variable storage, so the module walk must not diagnose it as an
        ! unsupported variable (#364).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index

        module_declaration_is_procedure = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (decl => arena%entries(node_index)%node)
        type is (declaration_node)
            if (decl%is_pointer) return
            module_declaration_is_procedure = declaration_names_procedure(decl)
        end select
    end function module_declaration_is_procedure
    recursive subroutine lower_statement(arena, node_index, context, value, &
                                         error_msg)
        ! A statement owns the character result temporaries created while it is
        ! lowered, and releases them once it is done. Doing it here, around the
        ! whole dispatch, covers every consumer of a character-returning call
        ! at one point and survives the early returns below. Nested statements
        ! inside a construct take their own mark, so a construct never releases
        ! a temporary belonging to the statement that contains it.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: release_error
        character(len=:), allocatable :: label
        integer(c_int32_t) :: label_block
        logical :: found
        integer :: temp_mark, array_mark

        if (context%in_labeled_body) then
            label = get_node_stmt_label(arena, node_index)
            if (len_trim(label) > 0) then
                label_block = find_label_block(context, label, found)
                if (found) then
                    if (.not. context%current_block_terminated) then
                        if (.not. emit_liric_br(context%session, label_block, &
                                                error_msg)) return
                    end if
                    if (.not. set_liric_block(context%session, label_block, &
                                              error_msg)) return
                    context%current_block_id = label_block
                    context%current_block_terminated = .false.
                end if
            else if (context%current_block_terminated) then
                ! Unlabeled code after a GOTO or RETURN is unreachable, and
                ! its block is already closed.
                value = i32_immediate(context%session, 0_c_int64_t)
                call set_empty(error_msg)
                return
            end if
        end if
        temp_mark = char_temp_mark(context)
        array_mark = context%array_temp_count
        call define_image_selector_stats(arena, node_index, context, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_statement_body(arena, node_index, context, value, error_msg)
        if (len_trim(error_msg) > 0) then
            context%char_temp_count = min(context%char_temp_count, temp_mark)
            context%array_temp_count = min(context%array_temp_count, array_mark)
            return
        end if
        call release_char_temps_since(context, temp_mark, release_error)
        if (len_trim(release_error) > 0) error_msg = release_error
        call release_array_temps_since(context, array_mark, release_error)
        if (len_trim(release_error) > 0) error_msg = release_error
    end subroutine lower_statement

    recursive subroutine lower_statement_body(arena, node_index, context, value, &
                                              error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: node_type
        logical :: enum_handled
        integer :: format_start
        character(len=:), allocatable :: recovered_format
        type(lr_operand_desc_t) :: exit_args(1)
        integer, allocatable :: loop_targets(:)
        type(symbol_t), allocatable :: loop_entry_symbols(:)
        context%current_block_terminated = .false.
        value = i32_immediate(context%session, 0_c_int64_t)
        if (.not. node_exists(arena, node_index)) then
            error_msg = 'program body index does not reference an AST node'
            return
        end if
        if (is_subroutine_call_statement(arena, node_index)) then
            call lower_subroutine_call(arena, node_index, context, error_msg)
            return
        end if
        node_type = get_node_type_at(arena, node_index)
        if (node_type == 'module_node' .or. node_type == 'module' .or. &
            is_submodule_unit(node_type)) then
            call set_empty(error_msg)
            return
        end if
        if (node_type == 'program_node' .or. node_type == 'program') then
            call lower_program_body(arena, get_node_as_program(arena, node_index), &
                                    context, value, error_msg)
            return
        end if
        select type (node => arena%entries(node_index)%node)
        type is (parameter_declaration_node)
            call lower_parameter_declaration(node, context, error_msg)
        type is (declaration_node)
            call lower_declaration(node, node_index, context, error_msg)
        type is (assignment_node)
            call lower_assignment(arena, node, context, error_msg)
        type is (pointer_assignment_node)
            call lower_pointer_assignment(arena, node, context, error_msg)
        type is (nullify_node)
            call lower_nullify(arena, node, context, error_msg)
        type is (data_statement_node)
            call lower_data_statement(arena, node, context, error_msg)
        type is (open_statement_node)
            if (allocated(node%unit_spec)) &
                call check_io_spec_types(node%unit_spec, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call lower_open(arena, node, context, error_msg)
        type is (close_statement_node)
            if (allocated(node%unit_spec)) &
                call check_io_spec_types(node%unit_spec, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call lower_close(node, context, error_msg)
        type is (rewind_statement_node)
            if (allocated(node%unit_spec)) &
                call check_io_spec_types(node%unit_spec, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call lower_rewind(node, context, error_msg)
        type is (inquire_statement_node)
            if (allocated(node%spec_list)) &
                call check_io_spec_types(node%spec_list, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call lower_inquire(arena, node, context, error_msg)
        type is (print_statement_node)
            if (runtime_formatted_print_applies(arena, node, context)) then
                call lower_runtime_formatted_print(arena, node_index, node, &
                                                   context, error_msg)
            else
                call lower_print(arena, node, context, error_msg)
            end if
        type is (read_statement_node)
            if (allocated(node%io_control_list)) then
                call check_io_spec_types(node%io_control_list, context, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            if (is_namelist_read(node, context)) then
                call lower_namelist_read(node, context, error_msg)
                return
            end if
            if (runtime_uf_read_applies(arena, node, context)) then
                call lower_runtime_uf_read(arena, node, context, error_msg)
                return
            end if
            if (runtime_read_applies(arena, node, context)) then
                call lower_runtime_read(arena, node_index, node, context, &
                                        error_msg)
                return
            end if
            if (is_internal_read(node, context)) then
                call lower_internal_read(arena, node, context, error_msg)
                return
            end if
            if (is_stdin_read(node)) then
                call lower_read_stdin(arena, node, context, error_msg)
                return
            end if
            if (is_file_unit_read(node, context)) then
                call lower_read_file(arena, node, context, error_msg)
                return
            end if
            ! FortFront can recover a malformed literal format expression as
            ! the read unit, leaving no format_spec or format-expression node.
            call check_concatenated_format_source(arena, error_msg)
            if (len_trim(error_msg) > 0) return
            if (allocated(node%unit_spec)) then
                format_start = index(node%unit_spec, '(')
                if (format_start > 0) then
                    recovered_format = trim(node%unit_spec(format_start:))
                    do while (len_trim(recovered_format) > 0)
                        if (recovered_format(len_trim(recovered_format): &
                            len_trim(recovered_format)) /= '''' .and. &
                            recovered_format(len_trim(recovered_format): &
                            len_trim(recovered_format)) /= '"') exit
                        recovered_format = recovered_format(:len_trim( &
                            recovered_format) - 1)
                    end do
                    if (trim(recovered_format) == '(A') then
                        call set_empty(error_msg)
                        return
                    end if
                end if
            end if
            call unsupported_feature_error('read statement', node%line, &
                                           node%column, &
                                           'direct LIRIC session does not '// &
                                           'support this read form yet', &
                                           error_msg)
        type is (write_statement_node)
            if (allocated(node%io_control_list)) then
                call check_io_spec_types(node%io_control_list, context, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            if (is_namelist_write(node, context)) then
                call lower_namelist_write(node, context, error_msg)
            else if (runtime_uf_write_applies(arena, node, context)) then
                call lower_runtime_uf_write(arena, node, context, error_msg)
            else if (runtime_formatted_write_applies(arena, node, context)) then
                call lower_runtime_formatted_write(arena, node_index, node, &
                                                   context, error_msg)
            else if (is_internal_write(node, context)) then
                call lower_internal_write(arena, node, context, error_msg)
            else if (is_stdout_write(node)) then
                call lower_write_stdout(arena, node, context, error_msg)
            else if (is_file_unit_write(node, context)) then
                call lower_write_file(arena, node, context, error_msg)
            else
                call unsupported_feature_error('write statement', node%line, &
                                               node%column, &
                                               'direct LIRIC session only '// &
                                               'supports minimal print output, '// &
                                               'internal write, and file write '// &
                                               '(#247)', error_msg)
            end if
        type is (allocate_statement_node)
            ! allocate(<type> :: x) on a class(*) allocatable populates the
            ! polymorphic descriptor; everything else uses the array path.
            ! #382: invalid stat=/errmsg= status specifiers are rejected
            ! before any allocation is lowered.
            call validate_allocate_status_specifiers(arena, node, context, &
                                                     error_msg)
            if (len_trim(error_msg) > 0) return
            if (allocate_targets_class_star(arena, node, context)) then
                call lower_class_star_allocate(arena, node, context, error_msg)
            else
                call lower_allocate_statement(arena, node, context, error_msg)
            end if
        type is (deallocate_statement_node)
            call lower_deallocate_statement(arena, node, context, error_msg)
        type is (return_node)
            if (context%in_internal_subroutine) then
                call lower_alternate_return(arena, node_index, context, &
                                            error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_ret_void(context%session, error_msg)) return
                context%current_block_terminated = .true.
            else if (context%in_internal_function) then
                call lower_function_return(node, context, error_msg)
            else
                ! A RETURN in the main program terminates execution normally;
                ! the generated main has the C-style integer result ABI, so
                ! return zero just as an implicit end-of-program return does.
                if (.not. emit_ret_i32_operand(context%session, &
                    i32_immediate(context%session, 0_c_int64_t), error_msg)) return
                context%current_block_terminated = .true.
            end if
        type is (stop_node)
            call lower_stop(arena, node, context, value, error_msg)
            if (len_trim(error_msg) == 0) then
                call emit_stop_banner(node, value, context, error_msg)
                if (len_trim(error_msg) > 0) return
                if (context%in_internal_function .or. &
                    context%in_internal_subroutine) then
                    ! stop terminates the whole program. From a contained
                    ! procedure, call libc exit() rather than returning the
                    ! code (which would only return from the procedure).
                    exit_args(1) = value
                    if (.not. emit_void_call(context%session, 'exit', exit_args, &
                                             error_msg)) return
                    if (context%in_internal_subroutine) then
                        if (.not. emit_ret_void(context%session, error_msg)) return
                    else
                        if (.not. emit_ret_i32_operand(context%session, value, &
                                                       error_msg)) return
                    end if
                else
                    if (.not. emit_ret_i32_operand(context%session, value, &
                                                                   error_msg)) return
                end if
                context%current_block_terminated = .true.
            end if
        type is (error_stop_node)
            call lower_error_stop(arena, node, context, value, error_msg)
            if (len_trim(error_msg) == 0) then
                call emit_error_stop_banner(arena, node, value, context, error_msg)
                if (len_trim(error_msg) > 0) return
                ! ERROR STOP always terminates the whole program with the error
                ! code (default 1). From a contained procedure use libc exit();
                ! at top level return the code.
                if (context%in_internal_function .or. &
                    context%in_internal_subroutine) then
                    exit_args(1) = value
                    if (.not. emit_void_call(context%session, 'exit', exit_args, &
                                             error_msg)) return
                    if (context%in_internal_subroutine) then
                        if (.not. emit_ret_void(context%session, error_msg)) return
                    else
                        if (.not. emit_ret_i32_operand(context%session, value, &
                                                       error_msg)) return
                    end if
                else
                    if (.not. emit_ret_i32_operand(context%session, value, &
                                                   error_msg)) return
                end if
                context%current_block_terminated = .true.
            end if
        type is (exit_node)
            if (.not. context%in_loop) then
                call unsupported_feature_error('exit statement', node%line, &
                                               node%column, &
                                               'direct LIRIC session only '// &
                                               'supports exit inside a loop', &
                                               error_msg)
                return
            end if
            call lower_loop_branch(context, .false., node%label, error_msg)
            if (len_trim(error_msg) > 0) return
            context%current_block_terminated = .true.
            context%current_block_exited_loop = .true.
        type is (cycle_node)
            if (.not. context%in_loop) then
                call unsupported_feature_error('cycle statement', node%line, &
                                               node%column, &
                                               'direct LIRIC session only '// &
                                               'supports cycle inside a loop', &
                                               error_msg)
                return
            end if
            call lower_loop_branch(context, .true., node%label, error_msg)
            if (len_trim(error_msg) > 0) return
            context%current_block_terminated = .true.
            context%current_block_exited_loop = .true.
        type is (if_node)
            call lower_if(arena, node, context, value, error_msg)
        type is (do_loop_node)
            if (allocated(node%body_indices)) then
                call enter_loop_state(arena, node%body_indices, context, &
                                      loop_targets, loop_entry_symbols)
            else
                call enter_loop_state(arena, [integer ::], context, &
                                      loop_targets, loop_entry_symbols)
            end if
            if (node%is_concurrent) then
                call lower_do_concurrent(arena, node, context, value, error_msg)
            else
                call lower_do_loop(arena, node, context, value, error_msg)
            end if
            if (len_trim(error_msg) > 0) return
            call leave_loop_state(context, loop_targets, loop_entry_symbols, &
                                  error_msg)
        type is (do_while_node)
            if (allocated(node%body_indices)) then
                call enter_loop_state(arena, node%body_indices, context, &
                                      loop_targets, loop_entry_symbols)
            else
                call enter_loop_state(arena, [integer ::], context, &
                                      loop_targets, loop_entry_symbols)
            end if
            call lower_do_while(arena, node, context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            call leave_loop_state(context, loop_targets, loop_entry_symbols, &
                                  error_msg)
        type is (select_case_node)
            call lower_select_case(arena, node, context, error_msg)
        type is (select_type_node)
            call lower_select_type(arena, node_index, context, error_msg)
        type is (select_rank_node)
            call lower_select_rank(arena, node, context, error_msg)
        type is (associate_node)
            call lower_associate(arena, node, node_index, context, error_msg)
        type is (block_construct_node)
            call lower_block_construct(arena, node, context, error_msg)
        type is (where_node)
            call lower_where_construct(arena, node, context, error_msg)
        type is (where_stmt_node)
            call lower_where_stmt(arena, node, context, error_msg)
        type is (forall_node)
            call lower_forall(arena, node, context, error_msg)
        type is (derived_type_node)
            call lower_derived_type_definition(node, context, error_msg)
        type is (use_statement_node)
            call import_module_derived_types(arena, node, context, error_msg)
        type is (interface_block_node)
            call lower_interface_block(arena, node, context, error_msg)
        type is (pause_node)
            ! PAUSE writes a banner to stderr and waits on stdin; end-of-input
            ! terminates the job, matching gfortran (#280).
            call lower_pause(node, context, error_msg)
        type is (image_control_node)
            call lower_image_control(arena, node, context, error_msg)
        type is (continue_node)
            ! CONTINUE is a no-op; it commonly only anchors a statement label
            ! that a GOTO targets (the labeled-body driver owns the branch).
            call set_empty(error_msg)
        type is (goto_node)
            call lower_goto(arena, node_index, context, error_msg)
        type is (common_block_node)
            ! Reaching the COMMON statement during the body walk rebinds its
            ! variables to their shared slot globals (#1578, #2809).
            call bind_common_block_symbols(arena, node, node_index, context, &
                                           error_msg)
        type is (comment_node)
            ! An EQUIVALENCE statement still survives as a comment; reaching it
            ! rebinds its members onto the shared group global (#280). Any other
            ! comment carries no executable semantics.
            if (is_equivalence_text(node%text)) then
                call bind_equivalence_symbols(arena, context, error_msg)
            else
                call set_empty(error_msg)
            end if
        type is (enum_node)
            ! An ENUM definition binds named integer constants; it emits no code
            ! at its position. The enumerators are bound here so later
            ! expressions resolve them (#1826).
            call lower_enum_block(arena, node_index, context, error_msg, &
                                  enum_handled)
        type is (block_data_node)
            ! A BLOCK DATA unit only initialises COMMON storage; its values were
            ! folded into the slot globals by the pre-pass, so it emits no code.
            call set_empty(error_msg)
        type is (namelist_statement_node)
            ! A NAMELIST declaration emits no code; it records the group's
            ! member list so a later WRITE(unit, nml=group) can format them.
            call record_namelist_group(node, context, error_msg)
        type is (statement_function_node)
            ! A statement-function definition emits no code on its own; it was
            ! recorded at setup and is inlined at each call site.
            call set_empty(error_msg)
        type is (end_statement_node)
            ! The implicit-program terminator carries no executable semantics.
            call set_empty(error_msg)
        class default
            node_type = get_node_type_at(arena, node_index)
            if (len_trim(node_type) == 0) node_type = 'unknown'
            if (node_type == 'format_statement') then
                ! A FORMAT statement is non-executable: it only labels a format
                ! specification for a later data transfer statement, so it emits
                ! no code at its position (#391).
                call set_empty(error_msg)
            else
                call unsupported_statement_node(arena, node_index, node_type, &
                                                error_msg)
            end if
        end select
    end subroutine lower_statement_body

    subroutine unsupported_statement_node(arena, node_index, node_type, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        character(len=*), intent(in) :: node_type
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: column
        integer :: line
        line = get_node_line(arena, node_index)
        column = get_node_column(arena, node_index)
        select case (trim(node_type))
        case ('implicit_statement')
            call set_empty(error_msg)
        case ('comment')
            ! Comments carry no executable semantics; skip them.
            call set_empty(error_msg)
        case ('continue_node')
            ! CONTINUE is a no-op statement (often only a loop label target).
            call set_empty(error_msg)
        case ('directive')
            ! OpenMP/OpenACC directives are conditional-compilation comments.
            ! The gfortran reference is built without -fopenmp/-fopenacc, so it
            ! also ignores them; lowering them as no-ops keeps output matching.
            call set_empty(error_msg)
        case ('intrinsic_statement')
            ! INTRINSIC only marks names as intrinsic procedures; no code.
            call set_empty(error_msg)
        case ('include_statement')
            call unsupported_feature_error('include statement', line, column, &
                                           'direct LIRIC session does not '// &
                                           'expand source include files', &
                                           error_msg)
        case ('use_statement')
            call unsupported_feature_error('use statement', line, column, &
                                           'direct LIRIC session does not '// &
                                           'support module imports', error_msg)
        case ('interface_block')
            call unsupported_feature_error('interface block', line, column, &
                                           'direct LIRIC session does not '// &
                                           'support generic or explicit '// &
                                           'interfaces', error_msg)
        case default
            call unsupported_feature_error('statement node: '//trim(node_type), &
                                           line, column, &
                                           'direct LIRIC session does not '// &
                                           'support this AST node', error_msg)
        end select
    end subroutine unsupported_statement_node
    recursive subroutine lower_statement_list(arena, node_indices, context, value, &
                                    terminated, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_indices(:)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        logical, intent(out) :: terminated
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: i
        terminated = .false.
        value = i32_immediate(context%session, 0_c_int64_t)
        call set_empty(error_msg)
        do i = 1, size(node_indices)
            ! A nested procedure definition (an internal procedure of the unit
            ! whose body this is) is lowered separately, not as an in-body
            ! statement. Skip it here so a procedure that contains internals is
            ! lowered the same way a program-contained procedure is.
            if (is_internal_procedure_entry(arena, node_indices(i))) cycle
            call lower_statement(arena, node_indices(i), context, value, error_msg)
            if (len_trim(error_msg) > 0) return
            terminated = context%current_block_terminated
            ! A later labeled statement can still be reached by a GOTO.
            if (terminated .and. .not. context%in_labeled_body) return
        end do
    end subroutine lower_statement_list


end submodule top
