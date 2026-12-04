submodule (session_program_lowering_impl) allocatable
    !! `allocatable` procedures, moved out of `session_program_lowering_allocatable.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

contains

    subroutine validate_allocate_status_specifiers(arena, node, context, error_msg)
        ! #382: an ALLOCATE stat= specifier must name a scalar INTEGER
        ! variable and errmsg= must name a scalar default CHARACTER variable.
        ! Only resolved plain identifiers carry enough information here; other
        ! forms (array elements, components) stay with the existing handling.
        type(ast_arena_t), intent(in) :: arena
        type(allocate_statement_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: sym
        logical :: is_scalar

        call set_empty(error_msg)

        call resolve_status_specifier_symbol(arena, node%stat_var_index, &
                                             context, sym, is_scalar)
        if (sym > 0) then
            if (.not. is_scalar) then
                call allocate_status_error(node, 'stat', &
                    'a scalar INTEGER variable', error_msg)
                return
            end if
            if (context%symbols(sym)%value_kind /= VALUE_I32 .and. &
                context%symbols(sym)%value_kind /= VALUE_I64) then
                call allocate_status_error(node, 'stat', &
                    'a scalar INTEGER variable', error_msg)
                return
            end if
        end if

        call resolve_status_specifier_symbol(arena, node%errmsg_var_index, &
                                             context, sym, is_scalar)
        if (sym > 0) then
            if (.not. is_scalar) then
                call allocate_status_error(node, 'errmsg', &
                    'a scalar default CHARACTER variable', error_msg)
                return
            end if
            if (context%symbols(sym)%value_kind /= VALUE_CHARACTER) then
                call allocate_status_error(node, 'errmsg', &
                    'a scalar default CHARACTER variable', error_msg)
                return
            end if
        end if
    end subroutine validate_allocate_status_specifiers

    subroutine resolve_status_specifier_symbol(arena, node_index, context, &
                                               symbol_index, is_scalar)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: symbol_index
        logical, intent(out) :: is_scalar
        character(len=:), allocatable :: name, local_error

        symbol_index = 0
        is_scalar = .true.
        if (node_index <= 0) return
        if (.not. is_identifier(arena, node_index)) return
        call get_identifier_name(arena, node_index, name, local_error)
        if (len_trim(local_error) > 0) return
        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) return
        if (context%symbols(symbol_index)%is_array) is_scalar = .false.
        if (context%symbols(symbol_index)%array_rank > 0) is_scalar = .false.
    end subroutine resolve_status_specifier_symbol

    subroutine allocate_status_error(node, specifier, requirement, error_msg)
        type(allocate_statement_node), intent(in) :: node
        character(len=*), intent(in) :: specifier
        character(len=*), intent(in) :: requirement
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=64) :: location

        write (location, '(" at line ",I0,", column ",I0)') node%line, node%column
        error_msg = 'ALLOCATE '//specifier//'= must be '//requirement// &
                    trim(location)
    end subroutine allocate_status_error

    subroutine lower_allocatable_declaration(node, context, error_msg, &
                                             value_kind_override)
        ! integer/real/logical/character, allocatable :: a(:), a(:,:), a(:,:,:), or a(:,:,:,:)
        type(declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(in), optional :: value_kind_override
        integer :: i, rank, value_kind, character_length, symbol_index

        if (present(value_kind_override)) then
            value_kind = value_kind_override
            call set_empty(error_msg)
        else
            call declaration_value_kind(node, value_kind, error_msg, context)
            if (len_trim(error_msg) > 0) return
        end if
        if (value_kind /= VALUE_I32 .and. value_kind /= VALUE_F32 .and. &
            value_kind /= VALUE_F64 .and. value_kind /= VALUE_LOGICAL .and. &
            value_kind /= VALUE_CHARACTER .and. value_kind /= VALUE_C4 .and. &
            value_kind /= VALUE_C8 .and. value_kind /= VALUE_CLASS_STAR) then
            call unsupported_feature_error('allocatable declaration', &
                node%line, node%column, &
                'direct LIRIC session supports integer, real, logical, complex, '// &
                'and fixed-length character allocatable arrays only', error_msg)
            return
        end if

        character_length = 0
        if (value_kind == VALUE_CHARACTER) then
            call declaration_character_length(context, node, character_length, &
                                              error_msg)
            if (len_trim(error_msg) > 0) return
            if (character_length <= 0) then
                call unsupported_feature_error('allocatable declaration', &
                    node%line, node%column, &
                    'direct LIRIC session supports a fixed-length '// &
                    'character(len=N), allocatable array; a deferred-length '// &
                    'character(len=:) array element type is not supported', &
                    error_msg)
                return
            end if
        end if

        rank = 1
        if (allocated(node%dimension_indices)) then
            rank = size(node%dimension_indices)
            if (rank < 1 .or. rank > 4) then
                call unsupported_feature_error('allocatable declaration', &
                    node%line, node%column, &
                    'direct LIRIC session supports rank-1 through rank-4 '// &
                    'allocatables', error_msg)
                return
            end if
            if (rank == 2 .and. value_kind == VALUE_CHARACTER) then
                call unsupported_feature_error('allocatable declaration', &
                    node%line, node%column, &
                    'direct LIRIC session supports rank-1 character '// &
                    'allocatable arrays only', error_msg)
                return
            end if
            if (rank == 3 .and. value_kind /= VALUE_I32 .and. &
                value_kind /= VALUE_F32 .and. value_kind /= VALUE_F64 .and. &
                value_kind /= VALUE_LOGICAL) then
                call unsupported_feature_error('allocatable declaration', &
                    node%line, node%column, 'rank-3 allocatables support only '// &
                    'integer, real, and logical element kinds', error_msg)
                return
            end if
            if (rank == 3 .and. node%is_target) then
                call unsupported_feature_error('allocatable declaration', &
                    node%line, node%column, 'rank-3 allocatable TARGET is not '// &
                    'supported by the owner descriptor path', error_msg)
                return
            end if
            if (rank == 4 .and. value_kind /= VALUE_I32 .and. &
                value_kind /= VALUE_F32 .and. value_kind /= VALUE_F64 .and. &
                value_kind /= VALUE_LOGICAL) then
                call unsupported_feature_error('allocatable declaration', &
                    node%line, node%column, 'rank-4 allocatables support only '// &
                    'integer, real, and logical element kinds', error_msg)
                return
            end if
            if (rank == 4 .and. node%is_target) then
                call unsupported_feature_error('allocatable declaration', &
                    node%line, node%column, 'rank-4 allocatable TARGET is not '// &
                    'supported by the owner descriptor path', error_msg)
                return
            end if
        end if
        if (value_kind == VALUE_CLASS_STAR .and. rank /= 1) then
            call unsupported_feature_error('allocatable declaration', node%line, &
                node%column, 'class(*) allocatable arrays currently support '// &
                'rank 1 only', error_msg)
            return
        end if

        if (node%is_multi_declaration .and. allocated(node%var_names)) then
            do i = 1, size(node%var_names)
                if (value_kind == VALUE_CLASS_STAR) then
                    call declare_class_star_array(context, node%var_names(i), &
                                                  error_msg)
                else
                    call declare_allocatable(context, node%var_names(i), rank, &
                                             value_kind, error_msg)
                end if
                if (len_trim(error_msg) > 0) return
                if (value_kind == VALUE_CHARACTER) then
                    symbol_index = find_symbol_compat(context, node%var_names(i))
                    if (symbol_index > 0) &
                        context%symbols(symbol_index)%character_length = &
                            character_length
                end if
            end do
        else if (allocated(node%var_name)) then
            if (value_kind == VALUE_CLASS_STAR) then
                call declare_class_star_array(context, node%var_name, error_msg)
            else
                call declare_allocatable(context, node%var_name, rank, value_kind, &
                                         error_msg)
            end if
            if (len_trim(error_msg) == 0 .and. value_kind == VALUE_CHARACTER) then
                symbol_index = find_symbol_compat(context, node%var_name)
                if (symbol_index > 0) &
                    context%symbols(symbol_index)%character_length = &
                        character_length
            end if
        else
            error_msg = 'allocatable declaration did not expose a variable name'
        end if
    end subroutine lower_allocatable_declaration

    subroutine declare_class_star_array(context, name, error_msg)
        ! A rank-1 class(*) allocatable uses the canonical array descriptor for
        ! storage and shape, plus one local slot for its dynamic type id.
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index
        type(lr_operand_desc_t) :: type_id

        call declare_allocatable(context, name, 1, VALUE_CLASS_STAR, error_msg, &
                                 4_c_int64_t)
        if (len_trim(error_msg) > 0) return
        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) then
            error_msg = 'class(*) allocatable array was not declared: '//trim(name)
            return
        end if
        context%symbols(symbol_index)%deferred_data = &
            context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_alloca_bytes(context%session, &
                i64_immediate(context%session, 8_c_int64_t), type_id, error_msg)) &
            return
        context%symbols(symbol_index)%deferred_length = type_id
        if (.not. emit_i64_store(context%session, &
                i64_immediate(context%session, 0_c_int64_t), type_id, error_msg)) &
            return
        call set_empty(error_msg)
    end subroutine declare_class_star_array

    subroutine lower_allocate_statement(arena, node, context, error_msg)
        ! allocate(a(N)) or allocate(a(M,N)) for one integer allocatable.
        ! N and M may be runtime integer expressions. Multi-variable and
        ! Rank-one lower:upper forms carry their bounds in the descriptor.
        type(ast_arena_t), intent(in) :: arena
        type(allocate_statement_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: size_index1, size_index2, size_index3, size_index4, symbol_index
        integer :: dynamic_type_index
        logical :: handled, no_shape

        if (.not. allocated(node%var_indices) .or. size(node%var_indices) < 1) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, 'allocate statement has no target variable', &
                error_msg)
            return
        end if
        if (size(node%var_indices) > 1) then
            call lower_multi_var_allocate(arena, node, context, error_msg)
            return
        end if
        no_shape = .not. allocated(node%shape_indices)
        if (allocated(node%shape_indices)) no_shape = size(node%shape_indices) == 0

        if (allocated(node%type_spec)) then
            call lower_allocate_deferred_char_array(arena, node, context, &
                                                    handled, error_msg)
            if (len_trim(error_msg) > 0) return
            if (handled) then
                call set_alloc_stat_zero(arena, node, context, error_msg)
                return
            end if
        end if

        if (node%mold_expr_index <= 0 .and. node%source_expr_index <= 0) then
            call lower_allocate_array_component(arena, node%var_indices(1), &
                                                context, handled, error_msg)
            if (len_trim(error_msg) > 0) return
            if (handled) return
            call lower_allocate_scalar_component(arena, node%var_indices(1), &
                                                 context, handled, error_msg)
            if (len_trim(error_msg) > 0) return
            if (handled) return
        end if

        if (node%mold_expr_index > 0 .or. node%source_expr_index > 0) then
            call lower_allocate_mold_source(arena, node, context, error_msg)
            return
        end if

        ! allocate(<type-spec> :: x): no shape, the element type/length lives in
        ! node%type_spec as a string. Route by the type-spec text.
        if (allocated(node%type_spec)) then
            if (len_trim(node%type_spec) > 0 .and. &
                is_identifier(arena, node%var_indices(1)) .and. &
                no_shape) then
                call lower_allocate_type_spec(arena, node, context, error_msg)
                return
            end if
        end if

        ! allocate(x) for a bare scalar allocatable: no shape at all.
        if (is_identifier(arena, node%var_indices(1)) .and. &
            no_shape) then
            call get_identifier_name(arena, node%var_indices(1), name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = find_symbol_compat(context, name)
            if (symbol_index > 0) then
                if (context%symbols(symbol_index)%is_allocatable .and. &
                    context%symbols(symbol_index)%array_rank == 0) then
                    call lower_allocate_scalar(symbol_index, context, error_msg)
                    return
                end if
                ! allocate(p) for a scalar POINTER: give the pointer fresh
                ! heap storage and mark it associated (F2018 9.7.1.1).
                if (context%symbols(symbol_index)%is_pointer .and. &
                    .not. context%symbols(symbol_index)%is_array) then
                    if (context%symbols(symbol_index)%is_class_pointer) then
                        if (context%symbols(symbol_index)%derived_type_index > 0) then
                            if (len_trim(context%derived_types(context%symbols( &
                                symbol_index)%derived_type_index)%final_proc_name) > 0) then
                                error_msg = 'class pointer allocation of a finalizable '// &
                                    'type has unsupported ownership/finalization'
                                return
                            end if
                        end if
                    end if
                    call lower_allocate_scalar(symbol_index, context, error_msg)
                    if (len_trim(error_msg) == 0) &
                        context%symbols(symbol_index)%is_associated = .true.
                    return
                end if
            end if
        end if

        call allocate_target(arena, node, name, size_index1, size_index2, &
                             size_index3, size_index4, error_msg)
        if (len_trim(error_msg) > 0) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, trim(error_msg), error_msg)
            return
        end if

        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, 'allocate target is not declared: '//trim(name), &
                error_msg)
            return
        end if
        if (.not. context%symbols(symbol_index)%is_allocatable) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, 'allocate target is not an allocatable array: '// &
                trim(name), error_msg)
            return
        end if

        if (context%symbols(symbol_index)%is_derived) then
            dynamic_type_index = 0
            if (allocated(node%type_spec)) then
                if (len_trim(node%type_spec) > 0) then
                    dynamic_type_index = find_derived_type(context, &
                        trim(lowercase_text(node%type_spec)))
                    if (dynamic_type_index <= 0) then
                        call unsupported_feature_error('allocate statement', node%line, &
                            node%column, 'unknown derived type in allocate type-spec: '// &
                            trim(node%type_spec), error_msg)
                        return
                    end if
                    if (.not. context%symbols(symbol_index)%is_polymorphic .and. &
                        dynamic_type_index /= &
                        context%symbols(symbol_index)%derived_type_index) then
                        call unsupported_feature_error('allocate statement', node%line, &
                            node%column, 'allocate type-spec does not match the declared '// &
                            'type of '//trim(name), error_msg)
                        return
                    end if
                    if (context%symbols(symbol_index)%is_polymorphic .and. &
                        .not. derived_type_extends(context, dynamic_type_index, &
                            context%symbols(symbol_index)%derived_type_index)) then
                        call unsupported_feature_error('allocate statement', node%line, &
                            node%column, 'allocate type-spec is not compatible with '// &
                            'the declared polymorphic type of '//trim(name), error_msg)
                        return
                    end if
                end if
            end if
            if (size_index4 > 0) then
                call lower_allocate_derived_array(arena, size_index1, size_index2, &
                    symbol_index, context, error_msg, dynamic_type_index, &
                    size_index3, size_index4)
            else if (size_index3 > 0) then
                call lower_allocate_derived_array(arena, size_index1, size_index2, &
                    symbol_index, context, error_msg, dynamic_type_index, size_index3)
            else
                call lower_allocate_derived_array(arena, size_index1, size_index2, &
                                                   symbol_index, context, error_msg, &
                                                   dynamic_type_index)
            end if
        else if (context%symbols(symbol_index)%array_rank == 3) then
            call lower_allocate_i32_3d(arena, size_index1, size_index2, &
                                       size_index3, symbol_index, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size_3d(arena, size_index1, &
                    size_index2, size_index3, symbol_index, context)
        else if (context%symbols(symbol_index)%array_rank == 4) then
            call lower_allocate_i32_4d(arena, size_index1, size_index2, &
                                       size_index3, size_index4, symbol_index, &
                                       context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size_4d(arena, size_index1, &
                    size_index2, size_index3, size_index4, symbol_index, context)
        else if (context%symbols(symbol_index)%array_rank == 2) then
            call lower_allocate_i32_2d(arena, size_index1, size_index2, &
                                       symbol_index, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size_2d(arena, size_index1, &
                                                    size_index2, symbol_index, &
                                                    context)
        else
            call lower_allocate_i32_1d(arena, size_index1, symbol_index, &
                                       context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size(arena, size_index1, &
                                                    symbol_index, context)
            if (len_trim(error_msg) == 0 .and. &
                context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) &
                call init_allocatable_character_blanks(context, symbol_index, &
                                                       error_msg)
        end if
        if (len_trim(error_msg) == 0) &
            call set_alloc_stat_zero(arena, node, context, error_msg)
    end subroutine lower_allocate_statement

    subroutine lower_multi_var_allocate(arena, node, context, error_msg)
        ! allocate(a(N), b(N), c(M,K), ...): allocate each target independently.
        ! Each target carries its own shape in its call_or_subscript subscripts.
        ! The shared type-spec / mold= / source= forms are single-target only and
        ! stay unsupported here (they previously errored for any multi-target
        ! allocate, so declining them regresses nothing).
        type(ast_arena_t), intent(in) :: arena
        type(allocate_statement_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: k
        logical :: handled

        call set_empty(error_msg)
        if (node%mold_expr_index > 0 .or. node%source_expr_index > 0) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, 'multi-variable allocate with mold= or source= is '// &
                'not supported', error_msg)
            return
        end if

        do k = 1, size(node%var_indices)
            call lower_one_allocate_var(arena, node%var_indices(k), context, &
                                        handled, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. handled) then
                call unsupported_feature_error('allocate statement', node%line, &
                    node%column, 'unsupported target in multi-variable allocate', &
                    error_msg)
                return
            end if
        end do
        call set_alloc_stat_zero(arena, node, context, error_msg)
    end subroutine lower_multi_var_allocate

    subroutine lower_one_allocate_var(arena, vi, context, handled, error_msg)
        ! Allocate a single target within a multi-variable allocate. Handles an
        ! allocatable array/scalar component, a bare scalar allocatable, and the
        ! rank-1/rank-2/rank-3/rank-4 integer/real/logical/character array a(N)[,(M)[,P[,Q]]] form.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: vi
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: symbol_index, size_index1, size_index2, size_index3, size_index4

        handled = .false.
        call set_empty(error_msg)

        call lower_allocate_array_component(arena, vi, context, handled, error_msg)
        if (len_trim(error_msg) > 0) return
        if (handled) return
        call lower_allocate_scalar_component(arena, vi, context, handled, error_msg)
        if (len_trim(error_msg) > 0) return
        if (handled) return

        if (is_identifier(arena, vi)) then
            call get_identifier_name(arena, vi, name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = find_symbol_compat(context, name)
            if (symbol_index <= 0) return
            if (context%symbols(symbol_index)%is_allocatable .and. &
                context%symbols(symbol_index)%array_rank == 0) then
                call lower_allocate_scalar(symbol_index, context, error_msg)
                handled = len_trim(error_msg) == 0
            end if
            return
        end if

        call allocate_var_target(arena, vi, name, size_index1, size_index2, &
                                 size_index3, size_index4, error_msg)
        if (len_trim(error_msg) > 0) then
            call set_empty(error_msg)
            return
        end if
        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) return
        if (.not. context%symbols(symbol_index)%is_allocatable) return

        if (context%symbols(symbol_index)%array_rank == 3) then
            call lower_allocate_i32_3d(arena, size_index1, size_index2, &
                                       size_index3, symbol_index, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size_3d(arena, size_index1, &
                    size_index2, size_index3, symbol_index, context)
        else if (context%symbols(symbol_index)%array_rank == 4) then
            call lower_allocate_i32_4d(arena, size_index1, size_index2, &
                                       size_index3, size_index4, symbol_index, &
                                       context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size_4d(arena, size_index1, &
                    size_index2, size_index3, size_index4, symbol_index, context)
        else if (context%symbols(symbol_index)%array_rank == 2) then
            call lower_allocate_i32_2d(arena, size_index1, size_index2, &
                                       symbol_index, context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size_2d(arena, size_index1, &
                                                    size_index2, symbol_index, &
                                                    context)
        else
            call lower_allocate_i32_1d(arena, size_index1, symbol_index, &
                                       context, error_msg)
            if (len_trim(error_msg) == 0) &
                call record_allocatable_static_size(arena, size_index1, &
                                                    symbol_index, context)
            if (len_trim(error_msg) == 0 .and. &
                context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) &
                call init_allocatable_character_blanks(context, symbol_index, &
                                                       error_msg)
        end if
        handled = len_trim(error_msg) == 0
    end subroutine lower_one_allocate_var

    subroutine allocate_var_target(arena, vi, name, size_index1, size_index2, &
                                   size_index3, size_index4, error_msg)
        ! Extract the array name and rank-1/rank-2/rank-3/rank-4 shape expressions from a single
        ! allocate target node a(N) or a(M,K) (a call_or_subscript). size_index2
        ! is 0 for rank-1.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: vi
        character(len=:), allocatable, intent(out) :: name
        integer, intent(out) :: size_index1, size_index2, size_index3, size_index4
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        size_index1 = 0
        size_index2 = 0
        size_index3 = 0
        size_index4 = 0
        if (.not. node_exists(arena, vi)) then
            error_msg = 'allocate target is not an AST node'
            return
        end if
        select type (v => arena%entries(vi)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(v%name) .or. .not. allocated(v%arg_indices)) then
                error_msg = 'allocate target must name an array with a size'
                return
            end if
            if (size(v%arg_indices) < 1 .or. size(v%arg_indices) > 4) then
                error_msg = 'only rank-1 through rank-4 allocate is supported'
                return
            end if
            name = v%name
            size_index1 = v%arg_indices(1)
            if (size(v%arg_indices) == 2) size_index2 = v%arg_indices(2)
            if (size(v%arg_indices) == 3) then
                size_index2 = v%arg_indices(2)
                size_index3 = v%arg_indices(3)
            end if
            if (size(v%arg_indices) == 4) then
                size_index2 = v%arg_indices(2)
                size_index3 = v%arg_indices(3)
                size_index4 = v%arg_indices(4)
            end if
        class default
            error_msg = 'allocate target must be a scalar array name'
        end select
    end subroutine allocate_var_target

    subroutine set_alloc_stat_zero(arena, node, context, error_msg)
        ! A successful allocate sets an optional stat= integer variable to 0.
        ! Best-effort: an unresolved or non-integer stat target is left untouched
        ! rather than raising an error.
        use, intrinsic :: iso_c_binding, only: c_int64_t
        type(ast_arena_t), intent(in) :: arena
        type(allocate_statement_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: sym

        call set_empty(error_msg)
        if (node%stat_var_index <= 0) return
        if (.not. is_identifier(arena, node%stat_var_index)) return
        call get_identifier_name(arena, node%stat_var_index, name, error_msg)
        if (len_trim(error_msg) > 0) then
            call set_empty(error_msg)
            return
        end if
        sym = find_symbol_compat(context, name)
        if (sym <= 0) return
        if (context%symbols(sym)%value_kind /= VALUE_I32) return
        call assign_i32_to_symbol(context, sym, &
            i32_immediate(context%session, 0_c_int64_t), error_msg)
    end subroutine set_alloc_stat_zero

    subroutine lower_allocate_type_spec(arena, node, context, error_msg)
        ! allocate(<type-spec> :: x): the element type/length comes from the
        ! type-spec STRING, not a shape expression. A character type-spec sizes
        ! a deferred-length character scalar; a derived type-spec allocates one
        ! instance of a scalar allocatable derived variable.
        type(ast_arena_t), intent(in) :: arena
        type(allocate_statement_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name, spec_lc
        integer :: symbol_index, spec_type_index

        call set_empty(error_msg)
        spec_type_index = 0
        if (.not. node_exists(arena, node%var_indices(1)) .or. &
            .not. is_identifier(arena, node%var_indices(1))) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, 'type-spec allocate target must be a scalar name', &
                error_msg)
            return
        end if
        call get_identifier_name(arena, node%var_indices(1), name, error_msg)
        if (len_trim(error_msg) > 0) return

        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, 'allocate target is not declared: '//trim(name), &
                error_msg)
            return
        end if

        spec_lc = lowercase_text(trim(adjustl(node%type_spec)))
        if (len(spec_lc) >= 9) then
            if (spec_lc(1:9) == 'character') then
                call lower_allocate_char_type_spec(context, node, symbol_index, &
                                                   name, error_msg)
                return
            end if
        end if

        ! Otherwise treat the type-spec as a derived type name: allocate(t :: x)
        ! mallocs one instance and default-inits it, identical to the bare
        ! allocate(x) form for a scalar allocatable derived variable.
        if (context%symbols(symbol_index)%is_derived .and. &
            (context%symbols(symbol_index)%is_allocatable .or. &
             context%symbols(symbol_index)%is_class_pointer) .and. &
            context%symbols(symbol_index)%array_rank == 0) then
            ! allocate(t :: x) names the dynamic type explicitly. For a class
            ! allocatable it may be an extension of the declared type, in which
            ! case that extension's layout is allocated and recorded (#421).
            spec_type_index = find_derived_type(context, trim(spec_lc))
            if (spec_type_index > 0) then
                if (.not. derived_type_extends(context, spec_type_index, &
                        context%symbols(symbol_index)%derived_type_index)) then
                    error_msg = 'allocate type-spec "'//trim(spec_lc)// &
                        '" is not type compatible with "'//trim(name)// &
                        '" of declared type "'// &
                        trim(context%derived_types(context%symbols( &
                            symbol_index)%derived_type_index)%name)//'"'
                    return
                end if
            end if
            if (context%symbols(symbol_index)%is_class_pointer) then
                if (spec_type_index <= 0) then
                    error_msg = 'class pointer ALLOCATE requires a known derived '// &
                        'type-spec'
                    return
                end if
                if (len_trim(context%derived_types(spec_type_index)%final_proc_name) > 0) then
                    error_msg = 'class pointer allocation of a finalizable type has '// &
                        'unsupported ownership/finalization'
                    return
                end if
                call lower_allocate_scalar_derived(symbol_index, context, error_msg, &
                                                    spec_type_index)
                if (len_trim(error_msg) == 0) &
                    context%symbols(symbol_index)%is_associated = .true.
                return
            end if
            call lower_allocate_scalar_derived(symbol_index, context, error_msg, &
                                               spec_type_index)
            return
        end if
        if (context%symbols(symbol_index)%is_derived) then
            call set_empty(error_msg)
            return
        end if
        call unsupported_feature_error('allocate statement', node%line, &
            node%column, 'unsupported type-spec allocate for: '//trim(name), &
            error_msg)
    end subroutine lower_allocate_type_spec

    subroutine lower_allocate_char_type_spec(context, node, symbol_index, name, &
                                             error_msg)
        ! allocate(character(len=<expr>) :: str): malloc len+1 bytes (room for a
        ! trailing NUL so %s prints stay bounded), store the data pointer and the
        ! length into str's deferred {data,len} descriptor. Mirrors the malloc /
        ! store path in lower_deferred_concat_assignment.
        use, intrinsic :: iso_c_binding, only: c_int64_t
        type(lowering_context_t), intent(inout) :: context
        type(allocate_statement_node), intent(in) :: node
        integer, intent(in) :: symbol_index
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: len_i32, len_i64, bytes_i64, data_ptr
        character(len=:), allocatable :: len_expr
        integer :: io_stat, spec_len

        if (.not. context%symbols(symbol_index)%is_deferred_character) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, 'character type-spec allocate requires a '// &
                'character(len=:), allocatable target: '//trim(name), error_msg)
            return
        end if

        call extract_type_spec_len(node%type_spec, len_expr, error_msg)
        if (len_trim(error_msg) > 0) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, trim(error_msg), error_msg)
            return
        end if

        call lower_type_spec_len_value(context, len_expr, len_i32, error_msg)
        if (len_trim(error_msg) > 0) then
            call unsupported_feature_error('allocate statement', node%line, &
                node%column, trim(error_msg), error_msg)
            return
        end if
        if (context%symbols(symbol_index)%character_length > 0) then
            ! A fixed-declared allocatable scalar keeps its declared width:
            ! the type-spec must restate it, not a different length.
            spec_len = parse_unsigned_integer_text(trim(len_expr), io_stat)
            if (io_stat /= 0 .or. spec_len /= &
                context%symbols(symbol_index)%character_length) then
                call unsupported_feature_error('allocate statement', node%line, &
                    node%column, 'character type-spec allocate length must '// &
                    'match the declared length of: '//trim(name), error_msg)
                return
            end if
        end if

        ! bytes = len + 1 (trailing NUL), computed in i64.
        if (.not. emit_liric_i32_to_i64(context%session, len_i32, len_i64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, len_i64, &
                i64_immediate(context%session, 1_c_int64_t), bytes_i64, &
                error_msg)) return
        ! An explicit allocate over an already-allocated deferred character is
        ! an error in standard Fortran; releasing first keeps the descriptor
        ! from silently leaking its former owned block if it happens anyway.
        call release_owned_character_storage(context, symbol_index, error_msg)
        if (len_trim(error_msg) > 0) return

        if (.not. emit_malloc(context%session, bytes_i64, data_ptr, error_msg)) &
            return

        if (.not. emit_ptr_store(context%session, data_ptr, &
                context%symbols(symbol_index)%deferred_data, error_msg)) return
        if (.not. emit_i64_store(context%session, len_i64, &
                context%symbols(symbol_index)%deferred_length, error_msg)) return
        ! capacity is the requested length: the extra byte is the trailing NUL
        ! the printers rely on, not usable character storage.
        call set_character_storage(context, symbol_index, len_i64, &
                                   LOWERING_CHARACTER_STORAGE_OWNED, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(symbol_index)%value = data_ptr
        context%symbols(symbol_index)%has_character_value = .true.
        call set_empty(error_msg)
    end subroutine lower_allocate_char_type_spec

    subroutine extract_type_spec_len(type_spec, len_expr, error_msg)
        ! Pull the length expression out of a "character(len=<expr>)" or
        ! "character(<expr>)" type-spec string, balancing parentheses so a nested
        ! call like len(input) survives intact.
        character(len=*), intent(in) :: type_spec
        character(len=:), allocatable, intent(out) :: len_expr
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: spec_lc
        integer :: open_paren, start, depth, i, content_end

        call set_empty(error_msg)
        len_expr = ''
        spec_lc = lowercase_text(trim(adjustl(type_spec)))
        open_paren = index(spec_lc, '(')
        if (open_paren <= 0) then
            error_msg = 'character type-spec without a length'
            return
        end if

        ! Find the inner content up to the matching close paren.
        start = open_paren + 1
        depth = 1
        content_end = 0
        do i = start, len(spec_lc)
            if (spec_lc(i:i) == '(') then
                depth = depth + 1
            else if (spec_lc(i:i) == ')') then
                depth = depth - 1
                if (depth == 0) then
                    content_end = i - 1
                    exit
                end if
            end if
        end do
        if (content_end < start) then
            error_msg = 'malformed character type-spec length'
            return
        end if

        ! Drop a leading "len=" if present; keep the original (cased) text so a
        ! variable name resolves with its real spelling.
        block
            character(len=:), allocatable :: inner, inner_lc
            integer :: eq_pos
            inner = trim(adjustl(type_spec(open_paren + 1:open_paren + 1 + &
                                            (content_end - start))))
            inner_lc = lowercase_text(inner)
            if (len(inner_lc) >= 4) then
                if (inner_lc(1:4) == 'len=') then
                    inner = trim(adjustl(inner(5:)))
                end if
            end if
            len_expr = inner
        end block
        if (len_trim(len_expr) == 0) error_msg = 'empty character type-spec length'
    end subroutine extract_type_spec_len

    subroutine lower_type_spec_len_value(context, len_expr, value, error_msg)
        ! Lower a type-spec length expression string to an i32 operand. Supports
        ! an integer literal, a bare integer variable, and len(<name>) of a
        ! character symbol. More complex expressions stay unsupported here.
        use, intrinsic :: iso_c_binding, only: c_int64_t
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: len_expr
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: expr, expr_lc, inner_name
        type(lr_operand_desc_t) :: data_ptr
        integer(c_int64_t) :: literal
        integer :: symbol_index, ios, open_paren, close_paren

        call set_empty(error_msg)
        expr = trim(adjustl(len_expr))
        expr_lc = lowercase_text(expr)

        ! Integer literal.
        if (verify(trim(expr), '0123456789') == 0 .and. len_trim(expr) > 0) then
            read (expr, *, iostat=ios) literal
            if (ios /= 0) then
                error_msg = 'invalid integer length in character type-spec'
                return
            end if
            value = i32_immediate(context%session, literal)
            return
        end if

        ! len(<name>) of a character symbol.
        if (len(expr_lc) > 4) then
            if (expr_lc(1:4) == 'len(') then
                open_paren = index(expr, '(')
                close_paren = index(expr, ')', back=.true.)
                if (close_paren <= open_paren + 1) then
                    error_msg = 'malformed len() in character type-spec'
                    return
                end if
                inner_name = trim(adjustl(expr(open_paren + 1:close_paren - 1)))
                symbol_index = find_symbol_compat(context, inner_name)
                if (symbol_index <= 0 .or. &
                    context%symbols(max(symbol_index, 1))%value_kind /= &
                    VALUE_CHARACTER) then
                    error_msg = 'len() argument is not a character variable: '// &
                                trim(inner_name)
                    return
                end if
                call char_length_operands(context, symbol_index, data_ptr, &
                                          value, error_msg)
                return
            end if
        end if

        ! Bare integer variable.
        if (verify(trim(expr), &
            'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_') &
            == 0) then
            symbol_index = find_symbol_compat(context, trim(expr))
            if (symbol_index <= 0) then
                error_msg = 'length variable is not declared: '//trim(expr)
                return
            end if
            if (context%symbols(symbol_index)%value_kind /= VALUE_I32) then
                error_msg = 'length variable is not integer: '//trim(expr)
                return
            end if
            if (context%symbols(symbol_index)%has_address .and. &
                context%symbols(symbol_index)%is_reference) then
                if (.not. emit_i32_load(context%session, &
                    context%symbols(symbol_index)%address, value, error_msg)) &
                    return
            else
                value = context%symbols(symbol_index)%value
            end if
            return
        end if

        error_msg = 'unsupported character type-spec length expression: '// &
                    trim(expr)
    end subroutine lower_type_spec_len_value

    subroutine lower_allocate_mold_source(arena, node, context, error_msg)
        ! allocate(b, mold=a) / allocate(c, source=a): give the target the same
        ! shape as the mold/source allocatable. SOURCE also copies the element
        ! bytes; MOLD leaves contents undefined. Rank-1 still uses its recorded
        ! constant extent, while rank-2/rank-3/rank-4 read all extents from the
        ! source descriptor.
        type(ast_arena_t), intent(in) :: arena
        type(allocate_statement_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: target_name, source_name
        integer :: target_sym, source_sym, source_expr, n
        logical :: copy_values
        type(lr_operand_desc_t) :: n_i32, dst_desc, src_desc, dst_data, src_data
        type(lr_operand_desc_t) :: extent1, extent2, extent3, extent4
        type(lr_operand_desc_t) :: total12, total123, total_i32
        type(lr_operand_desc_t) :: total_i64, bytes_i64

        copy_values = node%source_expr_index > 0
        if (copy_values) then
            source_expr = node%source_expr_index
        else
            source_expr = node%mold_expr_index
        end if

        if (.not. is_identifier(arena, node%var_indices(1))) then
            error_msg = 'mold/source allocate target must be a scalar array name'
            return
        end if
        call get_identifier_name(arena, node%var_indices(1), target_name, error_msg)
        if (len_trim(error_msg) > 0) return
        target_sym = find_symbol_compat(context, target_name)
        if (target_sym > 0) then
            if (context%symbols(target_sym)%is_allocatable .and. &
                context%symbols(target_sym)%array_rank == 0) then
                call lower_scalar_allocate_mold_source(arena, node, target_sym, &
                    context, error_msg)
                return
            end if
        end if
        if (is_identifier(arena, source_expr)) then
            call get_identifier_name(arena, source_expr, source_name, error_msg)
            if (len_trim(error_msg) > 0) return
            source_sym = find_symbol_compat(context, source_name)
            if (source_sym > 0) then
                if (context%symbols(source_sym)%is_array .and. &
                    .not. context%symbols(source_sym)%is_allocatable) then
                    call lower_allocate_array_expression_source(arena, source_expr, &
                        target_sym, context, copy_values, error_msg)
                    return
                end if
            end if
        end if
        if (.not. is_identifier(arena, source_expr)) then
            if (target_sym <= 0 .or. .not. context%symbols(target_sym)%is_allocatable) &
                    then
                error_msg = 'mold/source allocate references an undeclared variable'
                return
            end if
            call lower_allocate_array_expression_source(arena, source_expr, &
                target_sym, context, copy_values, error_msg)
            return
        end if
        if (.not. is_identifier(arena, source_expr)) then
            error_msg = 'mold/source must name an allocatable array'
            return
        end if
        call get_identifier_name(arena, source_expr, source_name, error_msg)
        if (len_trim(error_msg) > 0) return

        target_sym = find_symbol_compat(context, target_name)
        source_sym = find_symbol_compat(context, source_name)
        if (target_sym <= 0 .or. source_sym <= 0) then
            error_msg = 'mold/source allocate references an undeclared variable'
            return
        end if
        if (.not. context%symbols(target_sym)%is_allocatable .or. &
            .not. context%symbols(source_sym)%is_allocatable) then
            error_msg = 'mold/source allocate requires allocatable operands'
            return
        end if
        if (context%symbols(target_sym)%array_rank /= &
                context%symbols(source_sym)%array_rank) then
            error_msg = 'mold/source allocate requires matching array ranks'
            return
        end if
        if (context%symbols(source_sym)%array_rank == 4) then
            call allocatable_descriptor_extent_i32(context, source_sym, 1, &
                extent1, error_msg)
            if (len_trim(error_msg) > 0) return
            call allocatable_descriptor_extent_i32(context, source_sym, 2, &
                extent2, error_msg)
            if (len_trim(error_msg) > 0) return
            call allocatable_descriptor_extent_i32(context, source_sym, 3, &
                extent3, error_msg)
            if (len_trim(error_msg) > 0) return
            call allocatable_descriptor_extent_i32(context, source_sym, 4, &
                extent4, error_msg)
            if (len_trim(error_msg) > 0) return

            call lower_allocate_i32_4d_operands(extent1, extent2, extent3, &
                extent4, target_sym, context, error_msg)
            if (len_trim(error_msg) > 0) return
            context%symbols(target_sym)%allocatable_static_size = 0

            if (.not. copy_values) then
                call set_empty(error_msg)
                return
            end if

            dst_desc = context%symbols(target_sym)%allocatable_descriptor_address
            src_desc = context%symbols(source_sym)%allocatable_descriptor_address
            if (.not. emit_ptr_load(context%session, dst_desc, dst_data, &
                    error_msg)) return
            if (.not. emit_ptr_load(context%session, src_desc, src_data, &
                    error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, &
                    extent2, total12, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, total12, &
                    extent3, total123, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, total123, &
                    extent4, n_i32, error_msg)) return
            if (.not. emit_liric_i32_to_i64(context%session, n_i32, total_i64, &
                    error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                    i64_immediate(context%session, int(allocatable_elem_size( &
                        context%symbols(source_sym)%value_kind), c_int64_t)), &
                    bytes_i64, error_msg)) return
            ! Contiguous descriptor storage is leftmost-index-first, so this
            ! byte copy preserves Fortran's column-major SOURCE order.
            if (.not. emit_memcpy(context%session, dst_data, src_data, &
                    bytes_i64, error_msg)) return
            call set_empty(error_msg)
            return
        end if
        if (context%symbols(source_sym)%array_rank == 3) then
            call allocatable_descriptor_extent_i32(context, source_sym, 1, &
                extent1, error_msg)
            if (len_trim(error_msg) > 0) return
            call allocatable_descriptor_extent_i32(context, source_sym, 2, &
                extent2, error_msg)
            if (len_trim(error_msg) > 0) return
            call allocatable_descriptor_extent_i32(context, source_sym, 3, &
                extent3, error_msg)
            if (len_trim(error_msg) > 0) return

            call lower_allocate_i32_3d_operands(extent1, extent2, extent3, &
                target_sym, context, error_msg)
            if (len_trim(error_msg) > 0) return
            context%symbols(target_sym)%allocatable_static_size = 0

            if (.not. copy_values) then
                call set_empty(error_msg)
                return
            end if

            dst_desc = context%symbols(target_sym)%allocatable_descriptor_address
            src_desc = context%symbols(source_sym)%allocatable_descriptor_address
            if (.not. emit_ptr_load(context%session, dst_desc, dst_data, &
                    error_msg)) return
            if (.not. emit_ptr_load(context%session, src_desc, src_data, &
                    error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, &
                    extent2, total_i32, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, total_i32, &
                    extent3, n_i32, error_msg)) return
            if (.not. emit_liric_i32_to_i64(context%session, n_i32, total_i64, &
                    error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                    i64_immediate(context%session, int(allocatable_elem_size( &
                        context%symbols(source_sym)%value_kind), c_int64_t)), &
                    bytes_i64, error_msg)) return
            ! Descriptor storage is contiguous in leftmost-index-first order,
            ! which is Fortran's column-major order.
            if (.not. emit_memcpy(context%session, dst_data, src_data, &
                    bytes_i64, error_msg)) return
            call set_empty(error_msg)
            return
        end if
        if (context%symbols(source_sym)%array_rank == 2) then
            call allocatable_descriptor_extent_i32(context, source_sym, 1, &
                extent1, error_msg)
            if (len_trim(error_msg) > 0) return
            call allocatable_descriptor_extent_i32(context, source_sym, 2, &
                extent2, error_msg)
            if (len_trim(error_msg) > 0) return

            call lower_allocate_i32_2d_operands(extent1, extent2, target_sym, &
                context, error_msg)
            if (len_trim(error_msg) > 0) return
            context%symbols(target_sym)%allocatable_static_size = 0

            if (.not. copy_values) then
                call set_empty(error_msg)
                return
            end if

            dst_desc = context%symbols(target_sym)%allocatable_descriptor_address
            src_desc = context%symbols(source_sym)%allocatable_descriptor_address
            if (.not. emit_ptr_load(context%session, dst_desc, dst_data, &
                    error_msg)) return
            if (.not. emit_ptr_load(context%session, src_desc, src_data, &
                    error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, &
                    extent2, n_i32, error_msg)) return
            if (.not. emit_liric_i32_to_i64(context%session, n_i32, total_i64, &
                    error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                    i64_immediate(context%session, int(allocatable_elem_size( &
                        context%symbols(source_sym)%value_kind), c_int64_t)), &
                    bytes_i64, error_msg)) return
            if (.not. emit_memcpy(context%session, dst_data, src_data, &
                    bytes_i64, error_msg)) return
            call set_empty(error_msg)
            return
        end if
        if (context%symbols(source_sym)%array_rank /= 1) then
            error_msg = 'mold/source allocate supports only rank-1 and rank-2 arrays'
            return
        end if
        n = context%symbols(source_sym)%allocatable_static_size
        if (n <= 0) then
            error_msg = 'mold/source allocate requires a constant source extent'
            return
        end if

        n_i32 = i32_immediate(context%session, int(n, c_int64_t))
        call lower_allocate_i32_1d_operand(n_i32, target_sym, context, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(target_sym)%allocatable_static_size = n

        if (.not. copy_values) then
            call set_empty(error_msg)
            return
        end if

        dst_desc = context%symbols(target_sym)%allocatable_descriptor_address
        src_desc = context%symbols(source_sym)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, dst_desc, dst_data, error_msg)) &
            return
        if (.not. emit_ptr_load(context%session, src_desc, src_data, error_msg)) &
            return
        if (.not. emit_memcpy(context%session, dst_data, src_data, &
                i64_immediate(context%session, int(n, c_int64_t) * &
                    allocatable_elem_size(context%symbols(source_sym)%value_kind)), &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_allocate_mold_source

    subroutine lower_allocate_array_expression_source(arena, source_expr, &
                                                       target_sym, context, &
                                                       copy_values, error_msg)
        !! SOURCE= may be an array-valued expression, not only an allocatable
        !! array name.  Infer its fixed extent, allocate the target, and reuse
        !! the ordinary whole-array evaluator to materialise the values.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: source_expr, target_sym
        type(lowering_context_t), intent(inout) :: context
        logical, intent(in) :: copy_values
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: extent, rank, d
        integer :: shape(4)
        logical :: known
        logical :: shape_known
        type(array_expr_plan_t) :: plan
        type(lr_operand_desc_t) :: n_i32
        type(lr_operand_desc_t) :: extents(4)

        call set_empty(error_msg)
        rank = context%symbols(target_sym)%array_rank
        call array_expression_static_shape(arena, source_expr, context, rank, &
                                           shape, shape_known)
        if (.not. shape_known .or. rank < 1 .or. rank > 4) then
            error_msg = 'mold/source allocate requires a fixed-shape source expression'
            return
        end if
        if (rank /= context%symbols(target_sym)%array_rank) then
            error_msg = 'mold/source allocate requires matching array ranks'
            return
        end if
        do d = 1, rank
            if (shape(d) <= 0) then
                error_msg = 'mold/source allocate requires a positive source shape'
                return
            end if
            extents(d) = i32_immediate(context%session, int(shape(d), c_int64_t))
        end do

        if (rank == 2) then
            call lower_allocate_i32_2d_operands(extents(1), extents(2), &
                target_sym, context, error_msg)
        else if (rank == 3) then
            call lower_allocate_i32_3d_operands(extents(1), extents(2), &
                extents(3), target_sym, context, error_msg)
        else if (rank == 4) then
            call lower_allocate_i32_4d_operands(extents(1), extents(2), &
                extents(3), extents(4), target_sym, context, error_msg)
        else
            call array_expression_static_extent(arena, source_expr, context, &
                                                extent, known)
            if (.not. known .or. extent <= 0) then
                error_msg = 'mold/source allocate requires a constant source extent'
                return
            end if
            n_i32 = i32_immediate(context%session, int(extent, c_int64_t))
            call lower_allocate_i32_1d_operand(n_i32, target_sym, context, &
                                                error_msg)
        end if
        if (len_trim(error_msg) > 0) return
        context%symbols(target_sym)%allocatable_static_size = 1
        do d = 1, rank
            context%symbols(target_sym)%allocatable_static_size = &
                context%symbols(target_sym)%allocatable_static_size * shape(d)
            context%symbols(target_sym)%array_dim_sizes(d) = shape(d)
        end do
        if (.not. copy_values) return

        call build_array_expression(context, target_sym, source_expr, plan, &
                                    error_msg)
        if (len_trim(error_msg) > 0) return
        plan%rank = rank
        plan%extents = 0
        plan%extents(1:rank) = shape(1:rank)
        call validate_conformability(plan, error_msg)
        if (len_trim(error_msg) > 0) return
        call emit_array_expression_assignment(arena, plan, context, error_msg)
    end subroutine lower_allocate_array_expression_source

    recursive subroutine array_expression_static_shape(arena, expr_index, &
                                                       context, rank, shape, known)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: rank
        integer, intent(out) :: shape(4)
        logical, intent(out) :: known
        integer :: left_index, right_index, line, column, left_rank, right_rank
        integer :: left_shape(4), right_shape(4), sym, d
        character(len=:), allocatable :: name, op, err

        rank = 0
        shape = 0
        known = .false.
        if (.not. node_exists(arena, expr_index)) return
        if (is_identifier(arena, expr_index)) then
            call get_identifier_name(arena, expr_index, name, err)
            if (len_trim(err) > 0) return
            sym = find_symbol_compat(context, name)
            if (sym <= 0) return
            if (context%symbols(sym)%is_allocatable) return
            if (context%symbols(sym)%array_rank < 1 .or. &
                context%symbols(sym)%array_rank > 4) return
            if (context%symbols(sym)%is_runtime_array .or. &
                any(context%symbols(sym)%has_runtime_dim_size)) return
            rank = context%symbols(sym)%array_rank
            shape(1:rank) = context%symbols(sym)%array_dim_sizes(1:rank)
            known = all(shape(1:rank) > 0)
            return
        end if
        if (is_binary_op(arena, expr_index)) then
            call get_binary_op_info(arena, expr_index, op, left_index, &
                                    right_index, line, column, err)
            if (len_trim(err) > 0) return
            call array_expression_static_shape(arena, left_index, context, &
                                               left_rank, left_shape, known)
            if (.not. known) then
                call array_expression_static_shape(arena, right_index, context, &
                                                   right_rank, right_shape, known)
                if (known) then
                    rank = right_rank
                    shape = right_shape
                end if
                return
            end if
            call array_expression_static_shape(arena, right_index, context, &
                                               right_rank, right_shape, known)
            if (.not. known) then
                rank = left_rank
                shape = left_shape
                known = .true.
                return
            end if
            if (left_rank /= right_rank) then
                known = .false.
                return
            end if
            do d = 1, left_rank
                if (left_shape(d) /= right_shape(d)) then
                    known = .false.
                    return
                end if
            end do
            rank = left_rank
            shape = left_shape
            return
        end if
        select type (node => arena%entries(expr_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(node%arg_indices)) return
            if (.not. is_contained_elemental_array_call(arena, expr_index, context) &
                .and. .not. is_elemental_user_call(arena, expr_index, context) &
                .and. .not. is_array_result_call(arena, expr_index, context)) return
            do d = 1, size(node%arg_indices)
                call array_expression_static_shape(arena, node%arg_indices(d), &
                    context, rank, shape, known)
                if (known) return
            end do
        type is (array_literal_node)
            if (.not. allocated(node%element_indices)) return
            rank = 1
            shape(1) = size(node%element_indices)
            known = shape(1) > 0
        end select
    end subroutine array_expression_static_shape

    recursive subroutine array_expression_static_extent(arena, expr_index, &
                                                         context, extent, known)
        !! Recover the element count of the small fixed-shape expressions that
        !! SOURCE= can evaluate here: constructors, identifiers, elemental
        !! calls, and conforming binary expressions.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: extent
        logical, intent(out) :: known
        integer :: i, left_index, right_index, line, column, sym
        integer :: left_extent, right_extent
        integer, allocatable :: flat(:)
        character(len=:), allocatable :: op, name, err

        extent = 0
        known = .false.
        if (.not. node_exists(arena, expr_index)) return

        select type (node => arena%entries(expr_index)%node)
        type is (array_literal_node)
            if (.not. allocated(node%element_indices)) return
            allocate (flat(0))
            call flatten_constructor_elements(arena, node%element_indices, flat, err)
            if (len_trim(err) > 0) return
            extent = size(flat)
            known = .true.
            return
        type is (call_or_subscript_node)
            if (.not. allocated(node%arg_indices)) return
            do i = 1, size(node%arg_indices)
                call array_expression_static_extent(arena, node%arg_indices(i), &
                    context, extent, known)
                if (known) return
            end do
            return
        end select

        if (is_identifier(arena, expr_index)) then
            call get_identifier_name(arena, expr_index, name, err)
            if (len_trim(err) > 0) return
            sym = find_symbol_compat(context, name)
            if (sym <= 0) return
            if (context%symbols(sym)%is_allocatable) then
                extent = context%symbols(sym)%allocatable_static_size
            else if (context%symbols(sym)%array_rank == 1) then
                extent = context%symbols(sym)%array_dim_sizes(1)
                if (extent <= 0) extent = context%symbols(sym)%array_size
            end if
            known = extent > 0
            return
        end if

        if (.not. is_binary_op(arena, expr_index)) return
        call get_binary_op_info(arena, expr_index, op, left_index, right_index, &
                                line, column, err)
        if (len_trim(err) > 0) return
        call array_expression_static_extent(arena, left_index, context, &
                                            left_extent, known)
        if (.not. known) then
            call array_expression_static_extent(arena, right_index, context, &
                                                right_extent, known)
            if (known) extent = right_extent
            return
        end if
        call array_expression_static_extent(arena, right_index, context, &
                                            right_extent, known)
        if (known .and. left_extent /= right_extent) then
            extent = 0
            known = .false.
            return
        end if
        extent = left_extent
    end subroutine array_expression_static_extent

    subroutine record_allocatable_static_size(arena, size_index, symbol_index, &
                                              context)
        ! Remember the rank-1 allocation extent when it is a compile-time
        ! constant; this lets whole-array print unroll without a runtime loop.
        ! A non-constant size leaves the size unknown (0), keeping print xfail.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        integer(c_int64_t) :: n
        character(len=:), allocatable :: eval_err

        context%symbols(symbol_index)%allocatable_static_size = 0
        call eval_i32_constant(arena, size_index, context, n, eval_err)
        if (len_trim(eval_err) == 0 .and. n >= 0_c_int64_t) &
            context%symbols(symbol_index)%allocatable_static_size = int(n)
    end subroutine record_allocatable_static_size

    subroutine record_allocatable_static_size_2d(arena, size_index1, size_index2, &
                                                 symbol_index, context)
        ! Remember the total rank-2 element count (M*N) when both extents are
        ! compile-time constants, so a whole-array scalar broadcast can unroll
        ! over the flat storage. A non-constant extent leaves the size 0.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index1, size_index2
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        integer(c_int64_t) :: m, n
        character(len=:), allocatable :: err1, err2

        context%symbols(symbol_index)%allocatable_static_size = 0
        call eval_i32_constant(arena, size_index1, context, m, err1)
        call eval_i32_constant(arena, size_index2, context, n, err2)
        if (len_trim(err1) == 0 .and. len_trim(err2) == 0 .and. &
            m >= 0_c_int64_t .and. n >= 0_c_int64_t) &
            context%symbols(symbol_index)%allocatable_static_size = int(m * n)
    end subroutine record_allocatable_static_size_2d

    subroutine record_allocatable_static_size_3d(arena, size_index1, size_index2, &
                                                 size_index3, symbol_index, context)
        ! Remember the total rank-3 element count when all three extents are
        ! compile-time constants.  Runtime-shaped owners retain zero and use
        ! their descriptor extents for SIZE and whole-copy operations.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index1, size_index2, size_index3
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        integer(c_int64_t) :: m, n, p
        character(len=:), allocatable :: err1, err2, err3

        context%symbols(symbol_index)%allocatable_static_size = 0
        call eval_i32_constant(arena, size_index1, context, m, err1)
        call eval_i32_constant(arena, size_index2, context, n, err2)
        call eval_i32_constant(arena, size_index3, context, p, err3)
        if (len_trim(err1) == 0 .and. len_trim(err2) == 0 .and. &
            len_trim(err3) == 0 .and. m >= 0_c_int64_t .and. &
            n >= 0_c_int64_t .and. p >= 0_c_int64_t) then
            context%symbols(symbol_index)%allocatable_static_size = int(m*n*p)
        end if
    end subroutine record_allocatable_static_size_3d

    subroutine record_allocatable_static_size_4d(arena, size_index1, size_index2, &
                                                 size_index3, size_index4, symbol_index, context)
        ! Remember the total rank-4 element count when all four extents are
        ! compile-time constants. Runtime-shaped owners retain zero and use
        ! their descriptor extents for SIZE and whole-copy operations.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index1, size_index2, size_index3, size_index4
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        integer(c_int64_t) :: m, n, p, q
        character(len=:), allocatable :: err1, err2, err3, err4

        context%symbols(symbol_index)%allocatable_static_size = 0
        call eval_i32_constant(arena, size_index1, context, m, err1)
        call eval_i32_constant(arena, size_index2, context, n, err2)
        call eval_i32_constant(arena, size_index3, context, p, err3)
        call eval_i32_constant(arena, size_index4, context, q, err4)
        if (len_trim(err1) == 0 .and. len_trim(err2) == 0 .and. &
            len_trim(err3) == 0 .and. len_trim(err4) == 0 .and. &
            m >= 0_c_int64_t .and. n >= 0_c_int64_t .and. &
            p >= 0_c_int64_t .and. q >= 0_c_int64_t) then
            context%symbols(symbol_index)%allocatable_static_size = int(m*n*p*q)
        end if
    end subroutine record_allocatable_static_size_4d

    subroutine allocate_target(arena, node, name, size_index1, size_index2, &
                               size_index3, size_index4, error_msg)
        ! Extract the variable name and size expression(s). allocate parses
        ! a(N), a(M,N), a(M,N,P), or a(M,N,P,Q) as a call_or_subscript in var_indices (or as an
        ! identifier in var_indices with shape in shape_indices for rank-1).
        ! size_index2 is 0 for rank-1 allocations.
        type(ast_arena_t), intent(in) :: arena
        type(allocate_statement_node), intent(in) :: node
        character(len=:), allocatable, intent(out) :: name
        integer, intent(out) :: size_index1, size_index2, size_index3, size_index4
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        size_index1 = 0
        size_index2 = 0
        size_index3 = 0
        size_index4 = 0
        if (.not. node_exists(arena, node%var_indices(1))) then
            error_msg = 'allocate target is not an AST node'
            return
        end if
        if (is_identifier(arena, node%var_indices(1))) then
            call get_identifier_name(arena, node%var_indices(1), name, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. allocated(node%shape_indices) .or. &
                size(node%shape_indices) < 1 .or. &
                size(node%shape_indices) > 4) then
                error_msg = 'only rank-1 through rank-4 allocate is supported '// &
                            'for bare-identifier form'
                return
            end if
            size_index1 = node%shape_indices(1)
            if (size(node%shape_indices) >= 2) size_index2 = node%shape_indices(2)
            if (size(node%shape_indices) == 3) size_index3 = node%shape_indices(3)
            if (size(node%shape_indices) == 4) size_index4 = node%shape_indices(4)
            return
        end if
        select type (v => arena%entries(node%var_indices(1))%node)
        type is (call_or_subscript_node)
            if (.not. allocated(v%name) .or. .not. allocated(v%arg_indices)) then
                error_msg = 'allocate target must name an array with a size'
                return
            end if
            if (size(v%arg_indices) < 1 .or. size(v%arg_indices) > 4) then
                error_msg = 'only rank-1 through rank-4 allocate is supported'
                return
            end if
            name = v%name
            size_index1 = v%arg_indices(1)
            if (size(v%arg_indices) == 2) size_index2 = v%arg_indices(2)
            if (size(v%arg_indices) == 3) then
                size_index2 = v%arg_indices(2)
                size_index3 = v%arg_indices(3)
            end if
            if (size(v%arg_indices) == 4) then
                size_index2 = v%arg_indices(2)
                size_index3 = v%arg_indices(3)
                size_index4 = v%arg_indices(4)
            end if
        type is (array_slice_node)
            if (v%array_index <= 0 .or. v%num_dimensions < 1 .or. &
                v%num_dimensions > 4) then
                error_msg = 'allocate target must name an array with a size'
                return
            end if
            call get_identifier_name(arena, v%array_index, name, error_msg)
            if (len_trim(error_msg) > 0) return
            size_index1 = v%bounds_indices(1)
            if (v%num_dimensions == 2) size_index2 = v%bounds_indices(2)
            if (v%num_dimensions == 3) then
                size_index2 = v%bounds_indices(2)
                size_index3 = v%bounds_indices(3)
            end if
            if (v%num_dimensions == 4) then
                size_index2 = v%bounds_indices(2)
                size_index3 = v%bounds_indices(3)
                size_index4 = v%bounds_indices(4)
            end if
        class default
            error_msg = 'allocate target must be a scalar array name ('// &
                        trim(arena%entries(node%var_indices(1))%node_type)//')'
        end select
    end subroutine allocate_target

    subroutine lower_allocate_i32_1d(arena, size_index, symbol_index, context, &
                                     error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: n_i32, lower_i64

        call lower_allocate_dimension(arena, size_index, context, n_i32, &
                                      lower_i64, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_allocate_i32_1d_operand(n_i32, symbol_index, context, &
                                          error_msg, lower_i64)
    end subroutine lower_allocate_i32_1d

    subroutine allocate_dimension_indices(arena, node_index, lower_index, &
                                           upper_index, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        integer, intent(out) :: lower_index, upper_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: stride_index

        lower_index = 0
        upper_index = node_index
        stride_index = 0
        call set_empty(error_msg)
        if (.not. node_exists(arena, node_index)) then
            error_msg = 'ALLOCATE dimension requires an upper bound'
            return
        end if
        select type (bound => arena%entries(node_index)%node)
        type is (range_expression_node)
            lower_index = bound%start_index
            upper_index = bound%end_index
            stride_index = bound%stride_index
        type is (array_bounds_node)
            lower_index = bound%lower_bound_index
            upper_index = bound%upper_bound_index
            stride_index = bound%stride_index
        end select
        if (upper_index <= 0) then
            error_msg = 'ALLOCATE dimension requires an upper bound'
        else if (stride_index > 0) then
            error_msg = 'ALLOCATE dimension cannot have a stride'
        end if
    end subroutine allocate_dimension_indices

    subroutine lower_allocate_dimension(arena, node_index, context, extent_i32, &
                                        lower_i64, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: extent_i32, lower_i64
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: lower_index, upper_index
        type(lr_operand_desc_t) :: lower_i32, upper_i32, upper_i64, difference
        type(lr_operand_desc_t) :: requested_extent, extent_i64, nonempty
        type(lr_operand_desc_t) :: requested_lower

        call allocate_dimension_indices(arena, node_index, lower_index, &
                                         upper_index, error_msg)
        if (len_trim(error_msg) > 0) return
        lower_i64 = i64_immediate(context%session, 1_c_int64_t)
        if (lower_index > 0) then
            call lower_i32_expression(arena, lower_index, context, lower_i32, &
                                       error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, lower_i32, &
                        lower_i64, error_msg, sign_extend=.true.)) return
        end if
        call lower_i32_expression(arena, upper_index, context, upper_i32, &
                                   error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, upper_i32, upper_i64, &
                                       error_msg, sign_extend=.true.)) return
        if (.not. emit_i64_binary(context%session, LR_OP_SUB, upper_i64, &
                                  lower_i64, difference, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, difference, &
                i64_immediate(context%session, 1_c_int64_t), requested_extent, &
                error_msg)) return
        if (.not. emit_liric_i64_icmp(context%session, LR_CMP_SGT, &
                requested_extent, i64_immediate(context%session, 0_c_int64_t), &
                nonempty, error_msg)) return
        call select_value(context, nonempty, requested_extent, &
                          i64_immediate(context%session, 0_c_int64_t), &
                          extent_i64, error_msg)
        if (len_trim(error_msg) > 0) return
        ! Empty allocated arrays have intrinsic bounds 1:0.
        requested_lower = lower_i64
        call select_value(context, nonempty, requested_lower, &
                          i64_immediate(context%session, 1_c_int64_t), &
                          lower_i64, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i64_to_i32(context%session, extent_i64, extent_i32, &
                                       error_msg)) return
    end subroutine lower_allocate_dimension

    subroutine lower_allocate_i32_2d(arena, size_index1, size_index2, &
                                     symbol_index, context, error_msg)
        ! data = malloc(M*N*4); descriptor: ptr, lower1=1, upper1=M,
        !                                       lower2=1, upper2=N.
        ! Convert M and N to i64 before arithmetic so the i32 values are
        ! not consumed by the multiply before they are stored in the descriptor.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index1, size_index2
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: m_i32, n_i32, m_i64, n_i64
        type(lr_operand_desc_t) :: total_i64, data_ptr, descriptor
        type(lr_operand_desc_t) :: extents_i64(2)

        call lower_i32_expression(arena, size_index1, context, m_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, m_i32, m_i64, error_msg)) &
            return
        call lower_i32_expression(arena, size_index2, context, n_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, error_msg)) &
            return

        ! count = M * N; the element size goes to the runtime separately so
        ! the byte product is formed and range-checked there (#428).
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, m_i64, n_i64, &
                total_i64, error_msg)) return
        if (.not. emit_malloc(context%session, total_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, &
                    allocatable_elem_size( &
                        context%symbols(symbol_index)%value_kind)))) return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, &
                error_msg)) return
        ! Unit lower bounds with extents M and N, plus column-major strides.
        extents_i64(1) = m_i64
        extents_i64(2) = n_i64
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            context%symbols(symbol_index)%value_kind, 2, extents_i64, error_msg)
    end subroutine lower_allocate_i32_2d

    subroutine lower_allocate_i32_3d(arena, size_index1, size_index2, size_index3, &
                                     symbol_index, context, error_msg)
        ! data = malloc(M*N*P*element_size); descriptor carries all three
        ! unit-lower-bound extents and contiguous column-major strides.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index1, size_index2, size_index3
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: m_i32, n_i32, p_i32
        type(lr_operand_desc_t) :: m_i64, n_i64, p_i64, total_i64
        type(lr_operand_desc_t) :: mn_i64, data_ptr, descriptor
        type(lr_operand_desc_t) :: extents_i64(3)

        call lower_i32_expression(arena, size_index1, context, m_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, size_index2, context, n_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, size_index3, context, p_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, m_i32, m_i64, error_msg)) &
            return
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, error_msg)) &
            return
        if (.not. emit_liric_i32_to_i64(context%session, p_i32, p_i64, error_msg)) &
            return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, m_i64, n_i64, &
                mn_i64, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, mn_i64, p_i64, &
                total_i64, error_msg)) return
        if (.not. emit_malloc(context%session, total_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, &
                    allocatable_elem_size(context%symbols(symbol_index)%value_kind)))) &
            return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, error_msg)) &
            return
        extents_i64(1) = m_i64
        extents_i64(2) = n_i64
        extents_i64(3) = p_i64
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            context%symbols(symbol_index)%value_kind, 3, extents_i64, error_msg)
    end subroutine lower_allocate_i32_3d

    subroutine lower_allocate_i32_4d(arena, size_index1, size_index2, size_index3, &
                                     size_index4, symbol_index, context, error_msg)
        ! data = malloc(M*N*P*Q*element_size); descriptor carries all four
        ! unit-lower-bound extents and contiguous column-major strides.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index1, size_index2, size_index3, size_index4
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: m_i32, n_i32, p_i32, q_i32
        type(lr_operand_desc_t) :: m_i64, n_i64, p_i64, q_i64, total_i64
        type(lr_operand_desc_t) :: mn_i64, mnp_i64, data_ptr, descriptor
        type(lr_operand_desc_t) :: extents_i64(4)

        call lower_i32_expression(arena, size_index1, context, m_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, size_index2, context, n_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, size_index3, context, p_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, size_index4, context, q_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, m_i32, m_i64, error_msg)) &
            return
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, error_msg)) &
            return
        if (.not. emit_liric_i32_to_i64(context%session, p_i32, p_i64, error_msg)) &
            return
        if (.not. emit_liric_i32_to_i64(context%session, q_i32, q_i64, error_msg)) &
            return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, m_i64, n_i64, &
                mn_i64, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, mn_i64, p_i64, &
                mnp_i64, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, mnp_i64, q_i64, &
                total_i64, error_msg)) return
        if (.not. emit_malloc(context%session, total_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, &
                    allocatable_elem_size(context%symbols(symbol_index)%value_kind)))) &
            return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, error_msg)) &
            return
        extents_i64(1) = m_i64
        extents_i64(2) = n_i64
        extents_i64(3) = p_i64
        extents_i64(4) = q_i64
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            context%symbols(symbol_index)%value_kind, 4, extents_i64, error_msg)
    end subroutine lower_allocate_i32_4d

    module subroutine lower_allocate_i32_extents(extents, symbol_index, context, &
                                                 error_msg)
        type(lr_operand_desc_t), intent(in) :: extents(:)
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg

        select case (size(extents))
        case (1)
            call lower_allocate_i32_1d_operand(extents(1), symbol_index, context, &
                                               error_msg)
        case (2)
            call lower_allocate_i32_2d_operands(extents(1), extents(2), &
                                                symbol_index, context, error_msg)
        case (3)
            call lower_allocate_i32_3d_operands(extents(1), extents(2), &
                                                extents(3), symbol_index, context, &
                                                error_msg)
        case (4)
            call lower_allocate_i32_4d_operands(extents(1), extents(2), &
                                                extents(3), extents(4), &
                                                symbol_index, context, error_msg)
        case default
            error_msg = 'runtime allocation supports ranks 1 to 4'
        end select
    end subroutine lower_allocate_i32_extents

    subroutine lower_allocate_i32_1d_operand(n_i32, symbol_index, context, &
                                            error_msg, lower_i64)
        type(lr_operand_desc_t), intent(in) :: n_i32
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), intent(in), optional :: lower_i64
        type(lr_operand_desc_t) :: n_i64, data_ptr
        type(lr_operand_desc_t) :: descriptor
        type(lr_operand_desc_t) :: extents_i64(1), lowers_i64(1)

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, error_msg)) &
            return
        ! The element count and the element size go to the runtime separately,
        ! so the product is formed and range-checked there (#428). The former
        ! i32 multiply here silently wrapped for a large extent.
        if (.not. emit_malloc(context%session, n_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, &
                    int(allocatable_elem_size( &
                        context%symbols(symbol_index)%value_kind), &
                        c_int64_t)))) return

        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, &
                error_msg)) return
        extents_i64(1) = n_i64
        lowers_i64(1) = i64_immediate(context%session, 1_c_int64_t)
        if (present(lower_i64)) lowers_i64(1) = lower_i64
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            context%symbols(symbol_index)%value_kind, 1, extents_i64, error_msg, &
            lowers_i64=lowers_i64)
    end subroutine lower_allocate_i32_1d_operand

    subroutine lower_allocate_i32_2d_operands(m_i32, n_i32, symbol_index, &
                                              context, error_msg)
        ! Runtime-shape counterpart of lower_allocate_i32_2d: m_i32 and n_i32
        ! have already been read from an array descriptor, so no AST bound is
        ! available to lower here.
        type(lr_operand_desc_t), intent(in) :: m_i32, n_i32
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: m_i64, n_i64, total_i64
        type(lr_operand_desc_t) :: data_ptr, descriptor
        type(lr_operand_desc_t) :: extents_i64(2)

        if (.not. emit_liric_i32_to_i64(context%session, m_i32, m_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, m_i64, n_i64, &
                total_i64, error_msg)) return
        if (.not. emit_malloc(context%session, total_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, &
                    allocatable_elem_size( &
                        context%symbols(symbol_index)%value_kind)))) return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, &
                error_msg)) return
        extents_i64(1) = m_i64
        extents_i64(2) = n_i64
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            context%symbols(symbol_index)%value_kind, 2, extents_i64, error_msg)
    end subroutine lower_allocate_i32_2d_operands

    subroutine lower_allocate_i32_3d_operands(m_i32, n_i32, p_i32, symbol_index, &
                                              context, error_msg)
        ! Runtime-shape counterpart of lower_allocate_i32_3d. The extents have
        ! already been read from an owner descriptor, so no AST bounds exist.
        type(lr_operand_desc_t), intent(in) :: m_i32, n_i32, p_i32
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: m_i64, n_i64, p_i64, mn_i64, total_i64
        type(lr_operand_desc_t) :: data_ptr, descriptor
        type(lr_operand_desc_t) :: extents_i64(3)

        if (.not. emit_liric_i32_to_i64(context%session, m_i32, m_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, p_i32, p_i64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, m_i64, n_i64, &
                mn_i64, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, mn_i64, p_i64, &
                total_i64, error_msg)) return
        if (.not. emit_malloc(context%session, total_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, &
                    allocatable_elem_size(context%symbols(symbol_index)%value_kind)))) &
            return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, error_msg)) &
            return
        extents_i64(1) = m_i64
        extents_i64(2) = n_i64
        extents_i64(3) = p_i64
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            context%symbols(symbol_index)%value_kind, 3, extents_i64, error_msg)
    end subroutine lower_allocate_i32_3d_operands

    subroutine lower_allocate_i32_4d_operands(m_i32, n_i32, p_i32, q_i32, &
                                              symbol_index, context, error_msg)
        ! Runtime-shape counterpart of lower_allocate_i32_4d. The extents have
        ! already been read from an owner descriptor, so no AST bounds exist.
        type(lr_operand_desc_t), intent(in) :: m_i32, n_i32, p_i32, q_i32
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: m_i64, n_i64, p_i64, q_i64
        type(lr_operand_desc_t) :: mn_i64, mnp_i64, total_i64
        type(lr_operand_desc_t) :: data_ptr, descriptor
        type(lr_operand_desc_t) :: extents_i64(4)

        if (.not. emit_liric_i32_to_i64(context%session, m_i32, m_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, p_i32, p_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, q_i32, q_i64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, m_i64, n_i64, &
                mn_i64, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, mn_i64, p_i64, &
                mnp_i64, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, mnp_i64, q_i64, &
                total_i64, error_msg)) return
        if (.not. emit_malloc(context%session, total_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, &
                    allocatable_elem_size(context%symbols(symbol_index)%value_kind)))) &
            return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, error_msg)) &
            return
        extents_i64(1) = m_i64
        extents_i64(2) = n_i64
        extents_i64(3) = p_i64
        extents_i64(4) = q_i64
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            context%symbols(symbol_index)%value_kind, 4, extents_i64, error_msg)
    end subroutine lower_allocate_i32_4d_operands

    subroutine lower_allocatable_constructor_assignment(arena, ctor, symbol_index, &
                                                       context, error_msg)
        ! a = [e1, e2, ...] where a is a 1-D allocatable of integer, real, or
        ! logical elements (B2c). Preserve bounds when the allocated extent
        ! matches; otherwise allocate N elements with the constructor's bounds.
        type(ast_arena_t), intent(in) :: arena
        type(array_literal_node), intent(in) :: ctor
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: elem_addr, value
        type(lr_operand_desc_t) :: descriptor, data_ptr
        integer :: i, n, vk
        integer(c_int64_t) :: stride
        integer, allocatable :: flat(:), source_symbols(:), source_offsets(:)
        type(lr_operand_desc_t), allocatable :: values(:), re_values(:), im_values(:)

        if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) then
            call lower_character_allocatable_constructor(arena, ctor, &
                symbol_index, context, error_msg)
            return
        end if
        if (.not. allocated(ctor%element_indices)) then
            error_msg = 'array constructor has no elements'
            return
        end if
        call expand_allocatable_constructor_elements(arena, ctor%element_indices, &
            context, flat, source_symbols, source_offsets, error_msg)
        if (len_trim(error_msg) > 0) return
        n = size(flat)
        if (n <= 0) then
            error_msg = 'array constructor has no elements'
            return
        end if
        vk = context%symbols(symbol_index)%value_kind

        ! Materialize every RHS value before freeing the old allocation. Lazy
        ! array constructors permit a whole array operand, e.g. [x, 3], and
        ! Fortran evaluates that operand from the pre-assignment value.
        allocate(values(n))
        if (vk == VALUE_C4 .or. vk == VALUE_C8) then
            allocate(re_values(n), im_values(n))
        end if
        do i = 1, n
            if (source_symbols(i) > 0) then
                if (vk == VALUE_C4 .or. vk == VALUE_C8) then
                    call load_complex_array_linear_element(context, &
                        source_symbols(i), source_offsets(i), vk, re_values(i), &
                        im_values(i), error_msg)
                else
                    call load_array_linear_element(context, source_symbols(i), &
                        int(source_offsets(i), c_int64_t), values(i), error_msg)
                end if
            else if (vk == VALUE_C4) then
                call eval_c4_rhs(arena, flat(i), context, re_values(i), &
                                 im_values(i), error_msg)
            else if (vk == VALUE_C8) then
                call eval_c8_rhs(arena, flat(i), context, re_values(i), &
                                 im_values(i), error_msg)
            else
                call lower_allocatable_element_value(arena, flat(i), vk, context, &
                                                     values(i), error_msg)
            end if
            if (len_trim(error_msg) > 0) return
        end do

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        call ensure_allocatable_assignment_extent(symbol_index, n, context, &
                                                   error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(symbol_index)%allocatable_static_size = n

        ! Constructor elements occupy consecutive storage positions regardless
        ! of the retained Fortran lower bound.
        vk = context%symbols(symbol_index)%value_kind
        stride = allocatable_elem_size(vk)
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        do i = 1, n
            if (vk == VALUE_C4) then
                call store_allocatable_complex_element(context, symbol_index, &
                    i - 1, vk, re_values(i), im_values(i), error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            else if (vk == VALUE_C8) then
                call store_allocatable_complex_element(context, symbol_index, &
                    i - 1, vk, re_values(i), im_values(i), error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            end if
            value = values(i)
            if (.not. emit_ptr_offset(context%session, data_ptr, &
                    int(i - 1, c_int64_t) * stride, elem_addr, error_msg)) return
            if (.not. emit_allocatable_element_store(context, vk, value, &
                                                     elem_addr, error_msg)) return
        end do
        call set_empty(error_msg)
    end subroutine lower_allocatable_constructor_assignment

    subroutine ensure_allocatable_assignment_extent(symbol_index, extent, &
                                                     context, error_msg)
        integer, intent(in) :: symbol_index, extent
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr, allocated_condition
        type(lr_operand_desc_t) :: old_extent, new_extent, same_extent, retain
        integer(c_int32_t) :: reallocate_block, merge_block

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, &
                                error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, data_ptr, &
                null_ptr_operand(context), allocated_condition, error_msg)) return
        call emit_alloc_desc_load_extent(context, descriptor, 1, old_extent, &
                                         error_msg)
        if (len_trim(error_msg) > 0) return
        new_extent = i64_immediate(context%session, int(extent, c_int64_t))
        if (.not. emit_liric_i64_icmp(context%session, LR_CMP_EQ, old_extent, &
                                     new_extent, same_extent, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_AND, allocated_condition, &
                                  same_extent, retain, error_msg)) return

        reallocate_block = create_liric_block(context%session)
        merge_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, retain, merge_block, &
                                    reallocate_block, error_msg)) return
        if (.not. set_liric_block(context%session, reallocate_block, &
                                   error_msg)) return
        context%current_block_id = reallocate_block
        context%current_block_terminated = .false.
        call reallocate_allocatable_extent(symbol_index, extent, context, &
                                            error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_br(context%session, merge_block, error_msg)) return
        if (.not. set_liric_block(context%session, merge_block, error_msg)) return
        context%current_block_id = merge_block
        context%current_block_terminated = .false.
    end subroutine ensure_allocatable_assignment_extent

    subroutine expand_allocatable_constructor_elements(arena, indices, context, &
                                                        elements, source_symbols, &
                                                        source_offsets, error_msg)
        ! Flatten nested constructors and expand a whole rank-one array operand
        ! into element references. The latter is Lazy Fortran's concatenation
        ! form, used by the corpus cases `[x, 3]` and `[x, 5.0]`.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: indices(:)
        type(lowering_context_t), intent(in) :: context
        integer, allocatable, intent(out) :: elements(:), source_symbols(:), &
            source_offsets(:)
        character(len=:), allocatable, intent(out) :: error_msg
        integer, allocatable :: flat(:)
        integer :: i, j, sym, extent
        character(len=:), allocatable :: name, local_error

        allocate(flat(0), elements(0), source_symbols(0), source_offsets(0))
        call flatten_constructor_elements(arena, indices, flat, error_msg)
        if (len_trim(error_msg) > 0) return
        do i = 1, size(flat)
            sym = 0
            if (is_identifier(arena, flat(i))) then
                call get_identifier_name(arena, flat(i), name, local_error)
                if (len_trim(local_error) > 0) then
                    error_msg = local_error
                    return
                end if
                sym = find_symbol_compat(context, name)
                if (sym > 0) then
                    if (.not. is_elementwise_array_operand(context, sym) .or. &
                        context%symbols(sym)%array_rank > 1) sym = 0
                end if
            end if
            if (sym <= 0) then
                call append_integer_element(elements, flat(i))
                call append_integer_element(source_symbols, 0)
                call append_integer_element(source_offsets, 0)
                cycle
            end if
            extent = effective_array_extent(context, sym)
            if (extent <= 0) then
                error_msg = 'whole-array constructor operand requires a positive extent'
                return
            end if
            do j = 0, extent - 1
                call append_integer_element(elements, flat(i))
                call append_integer_element(source_symbols, sym)
                call append_integer_element(source_offsets, j)
            end do
        end do
        call set_empty(error_msg)
    end subroutine expand_allocatable_constructor_elements

    subroutine store_allocatable_complex_element(context, symbol_index, index, &
                                                 vk, re_value, im_value, &
                                                 error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, index, vk
        type(lr_operand_desc_t), intent(in) :: re_value, im_value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr, re_addr, im_addr
        integer(c_int64_t) :: component_stride

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (vk == VALUE_C4) then
            component_stride = 8_c_int64_t
            if (.not. emit_ptr_offset(context%session, data_ptr, &
                    int(index, c_int64_t) * component_stride, re_addr, &
                    error_msg)) return
            if (.not. emit_ptr_offset(context%session, re_addr, 4_c_int64_t, &
                    im_addr, error_msg)) return
            if (.not. emit_liric_f32_store(context%session, re_value, re_addr, &
                    error_msg)) return
            if (.not. emit_liric_f32_store(context%session, im_value, im_addr, &
                    error_msg)) return
        else
            component_stride = 16_c_int64_t
            if (.not. emit_ptr_offset(context%session, data_ptr, &
                    int(index, c_int64_t) * component_stride, re_addr, &
                    error_msg)) return
            if (.not. emit_ptr_offset(context%session, re_addr, 8_c_int64_t, &
                    im_addr, error_msg)) return
            if (.not. emit_liric_f64_store(context%session, re_value, re_addr, &
                    error_msg)) return
            if (.not. emit_liric_f64_store(context%session, im_value, im_addr, &
                    error_msg)) return
        end if
        call set_empty(error_msg)
    end subroutine store_allocatable_complex_element

    subroutine lower_allocatable_character_array_assignment(arena, node, &
                                                            symbol_index, context, &
                                                            handled, error_msg)
        ! Copy a conforming rank-1 character allocatable from another character
        ! allocatable. Character allocatable arrays use one immutable string
        ! pointer per element, so copying the pointer slots is the element-value
        ! copy; later element assignment replaces a slot and does not mutate the
        ! shared string data. Keep this path deliberately narrow: a known source
        ! extent and equal known element lengths avoid silently walking an
        ! unknown or nonconforming descriptor.
        use, intrinsic :: iso_fortran_env, only: int64
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: source_name
        integer :: source_index, source_extent, target_extent
        type(lr_operand_desc_t) :: target_data, source_data
        integer(int64) :: byte_count
        logical :: empty_constructor

        handled = .false.
        call set_empty(error_msg)
        if (context%symbols(symbol_index)%array_rank /= 1) return
        if (context%symbols(symbol_index)%value_kind /= VALUE_CHARACTER) return
        if (.not. node_exists(arena, node%value_index)) return

        empty_constructor = .false.
        select type (rhs => arena%entries(node%value_index)%node)
        type is (array_literal_node)
            if (.not. allocated(rhs%element_indices)) then
                empty_constructor = .true.
            else if (size(rhs%element_indices) == 0) then
                empty_constructor = .true.
            end if
        class default
        end select
        if (empty_constructor) then
            if (.not. emit_ptr_load(context%session, &
                    context%symbols(symbol_index)%allocatable_descriptor_address, &
                    target_data, error_msg)) return
            if (.not. emit_free(context%session, target_data, error_msg)) return
            call lower_allocate_i32_1d_operand( &
                i32_immediate(context%session, 0_c_int64_t), symbol_index, &
                context, error_msg)
            if (len_trim(error_msg) > 0) return
            context%symbols(symbol_index)%allocatable_static_size = 0
            handled = .true.
            return
        end if
        if (.not. is_identifier(arena, node%value_index)) return

        call get_identifier_name(arena, node%value_index, source_name, error_msg)
        if (len_trim(error_msg) > 0) return
        source_index = find_symbol_compat(context, source_name)
        if (source_index <= 0) return
        if (.not. context%symbols(source_index)%is_allocatable) return
        if (context%symbols(source_index)%array_rank /= 1) return
        if (context%symbols(source_index)%value_kind /= VALUE_CHARACTER) return

        source_extent = context%symbols(source_index)%allocatable_static_size
        if (source_extent <= 0) return
        target_extent = context%symbols(symbol_index)%allocatable_static_size
        if (target_extent > 0 .and. target_extent /= source_extent) then
            error_msg = 'whole-array assignment requires conforming shapes: '// &
                trim(context%symbols(symbol_index)%name)//' and '// &
                trim(context%symbols(source_index)%name)//' differ in extent'
            return
        end if
        if (context%symbols(symbol_index)%character_length > 0 .and. &
            context%symbols(source_index)%character_length > 0 .and. &
            context%symbols(symbol_index)%character_length /= &
                context%symbols(source_index)%character_length) then
            error_msg = 'whole-array assignment requires equal character lengths'
            return
        end if

        if (.not. emit_ptr_load(context%session, &
                context%symbols(symbol_index)%allocatable_descriptor_address, &
                target_data, error_msg)) return
        if (.not. emit_ptr_load(context%session, &
                context%symbols(source_index)%allocatable_descriptor_address, &
                source_data, error_msg)) return
        byte_count = int(source_extent, int64) * &
            int(allocatable_elem_size(VALUE_CHARACTER), int64)
        if (.not. emit_memcpy(context%session, target_data, source_data, &
                i64_immediate(context%session, byte_count), error_msg)) return

        context%symbols(symbol_index)%allocatable_static_size = source_extent
        handled = .true.
    end subroutine lower_allocatable_character_array_assignment

    subroutine lower_allocatable_runtime_whole_copy(arena, node, target_sym, &
                                                    context, handled, error_msg)
        ! a = b where b is a separately allocated rank-1 intrinsic array whose
        ! extent is present only in its descriptor. Reallocate a from b's
        ! runtime extent, then copy b through a counted loop. Keep this path
        ! separate from the compile-time expression machinery: it is one
        ! concrete whole-copy form, and unsupported RHS patterns still reach
        ! their existing diagnostics.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: source_name
        integer :: source_sym, vk
        type(lr_operand_desc_t) :: source_extent, descriptor, data_ptr
        type(lr_operand_desc_t) :: entry_idx, header_idx, backedge_idx
        type(lr_operand_desc_t) :: condition, element, next_idx
        type(lr_operand_desc_t) :: idx64, byte_offset, element_addr
        integer(c_int32_t) :: entry_block, header_block, body_block, &
            latch_block, exit_block, idx_vreg

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, node%value_index)) return
        if (context%symbols(target_sym)%array_rank == 2) then
            call lower_allocatable_runtime_rank2_copy(arena, node, target_sym, &
                context, handled, error_msg)
            return
        end if
        if (context%symbols(target_sym)%array_rank == 3) then
            call lower_allocatable_runtime_rank3_copy(arena, node, target_sym, &
                context, handled, error_msg)
            return
        end if
        if (context%symbols(target_sym)%array_rank == 4) then
            call lower_allocatable_runtime_rank4_copy(arena, node, target_sym, &
                context, handled, error_msg)
            return
        end if
        if (.not. is_identifier(arena, node%value_index)) return
        if (context%symbols(target_sym)%array_rank /= 1) return
        vk = context%symbols(target_sym)%value_kind
        if (vk /= VALUE_I32 .and. vk /= VALUE_F32 .and. vk /= VALUE_F64 .and. &
            vk /= VALUE_LOGICAL) return

        call get_identifier_name(arena, node%value_index, source_name, error_msg)
        if (len_trim(error_msg) > 0) return
        source_sym = find_symbol_compat(context, source_name)
        if (source_sym <= 0) return
        if (.not. context%symbols(source_sym)%is_allocatable) return
        if (context%symbols(source_sym)%array_rank /= 1) return
        if (context%symbols(source_sym)%value_kind /= vk) return
        if (context%symbols(source_sym)%allocatable_static_size > 0) return
        if (source_sym == target_sym) return

        call allocatable_descriptor_extent_i32(context, source_sym, 1, &
                                               source_extent, error_msg)
        if (len_trim(error_msg) > 0) return
        descriptor = context%symbols(target_sym)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return
        call lower_allocate_i32_1d_operand(source_extent, target_sym, context, &
                                            error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(target_sym)%allocatable_static_size = 0

        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        entry_idx = i32_immediate(context%session, 0_c_int64_t)
        entry_block = context%current_block_id
        header_block = create_liric_block(context%session)
        body_block = create_liric_block(context%session)
        latch_block = create_liric_block(context%session)
        exit_block = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. set_liric_block(context%session, header_block, error_msg)) return
        context%current_block_id = header_block
        context%current_block_terminated = .false.
        idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg == 0_c_int32_t) idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve a positive backedge vreg'
            return
        end if
        backedge_idx = i32_vreg(context%session, idx_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_idx, entry_block, &
                backedge_idx, latch_block, header_idx, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_idx, &
                source_extent, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                exit_block, error_msg)) return

        if (.not. set_liric_block(context%session, body_block, error_msg)) return
        context%current_block_id = body_block
        context%current_block_terminated = .false.
        call load_alloc_element_runtime(context, source_sym, vk, header_idx, &
                                        element, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, header_idx, idx64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx64, &
                i64_immediate(context%session, allocatable_elem_size(vk)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                element_addr, error_msg)) return
        if (.not. emit_allocatable_element_store(context, vk, element, &
                                                 element_addr, error_msg)) return
        if (.not. emit_liric_br(context%session, latch_block, error_msg)) return

        if (.not. set_liric_block(context%session, latch_block, error_msg)) return
        context%current_block_id = latch_block
        context%current_block_terminated = .false.
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_idx, &
                i32_immediate(context%session, 1_c_int64_t), idx_vreg, next_idx, &
                error_msg)) return
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. set_liric_block(context%session, exit_block, error_msg)) return
        context%current_block_id = exit_block
        context%current_block_terminated = .false.
        handled = .true.
        call set_empty(error_msg)
    end subroutine lower_allocatable_runtime_whole_copy

    subroutine lower_allocatable_runtime_rank2_copy(arena, node, target_sym, &
                                                    context, handled, error_msg)
        ! Copy a separate rank-2 intrinsic allocatable whose two extents are
        ! available only in the RHS descriptor. The target is resized before a
        ! bounded column-major loop copies the source. This intentionally does
        ! not cover global descriptors, components, aliases, or unsupported
        ! kinds; those continue through the existing diagnostic paths.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: source_name
        integer :: source_sym, vk
        type(lr_operand_desc_t) :: extent1, extent2, descriptor, data_ptr
        type(lr_operand_desc_t) :: source_data, target_data, idx64, byte_offset
        type(lr_operand_desc_t) :: source_addr, target_addr
        type(lr_operand_desc_t) :: entry_j, header_j, backedge_j, next_j
        type(lr_operand_desc_t) :: entry_i, header_i, backedge_i, next_i
        type(lr_operand_desc_t) :: column_offset, linear_index, value, condition
        type(lr_operand_desc_t) :: one
        integer(c_int32_t) :: outer_entry, outer_header, outer_body, outer_latch
        integer(c_int32_t) :: outer_exit, inner_header, inner_body
        integer(c_int32_t) :: i_vreg, j_vreg

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, node%value_index)) return
        if (is_identifier(arena, node%value_index)) then
            call get_identifier_name(arena, node%value_index, source_name, &
                                     error_msg)
        else
            select type (rhs => arena%entries(node%value_index)%node)
            type is (call_or_subscript_node)
                if (.not. allocated(rhs%name)) then
                    return
                end if
                if (allocated(rhs%arg_indices)) then
                    if (size(rhs%arg_indices) /= 0) then
                        return
                    end if
                end if
                source_name = rhs%name
            class default
                return
            end select
        end if
        if (len_trim(error_msg) > 0) return

        vk = context%symbols(target_sym)%value_kind
        if (vk /= VALUE_I32 .and. vk /= VALUE_F32 .and. &
            vk /= VALUE_F64 .and. vk /= VALUE_LOGICAL) return
        if (context%symbols(target_sym)%allocatable_descriptor_address%kind == &
            LR_OP_KIND_GLOBAL) return

        source_sym = find_symbol_compat(context, source_name)
        if (source_sym <= 0) return
        if (.not. context%symbols(source_sym)%is_allocatable) return
        if (context%symbols(source_sym)%array_rank /= 2) return
        if (context%symbols(source_sym)%value_kind /= vk) return
        if (context%symbols(source_sym)%allocatable_static_size > 0) return
        if (source_sym == target_sym) return
        if (context%symbols(source_sym)%allocatable_descriptor_address%kind == &
            LR_OP_KIND_GLOBAL) return

        call allocatable_descriptor_extent_i32(context, source_sym, 1, extent1, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, source_sym, 2, extent2, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return

        descriptor = context%symbols(target_sym)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return
        call lower_allocate_i32_2d_operands(extent1, extent2, target_sym, &
                                             context, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(target_sym)%allocatable_static_size = 0

        one = i32_immediate(context%session, 1_c_int64_t)
        entry_j = i32_immediate(context%session, 0_c_int64_t)
        outer_entry = context%current_block_id
        outer_header = create_liric_block(context%session)
        outer_body = create_liric_block(context%session)
        outer_latch = create_liric_block(context%session)
        outer_exit = create_liric_block(context%session)
        inner_header = create_liric_block(context%session)
        inner_body = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, outer_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_header, error_msg)) return
        j_vreg = reserve_i32_vreg(context%session)
        if (j_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the rank-2 column loop vreg'
            return
        end if
        backedge_j = i32_vreg(context%session, j_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_j, outer_entry, &
                backedge_j, outer_latch, header_j, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_j, &
                extent2, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, outer_body, &
                outer_exit, error_msg)) return

        if (.not. enter_liric_block(context, outer_body, error_msg)) return
        entry_i = i32_immediate(context%session, 0_c_int64_t)
        if (.not. emit_liric_br(context%session, inner_header, error_msg)) return

        if (.not. enter_liric_block(context, inner_header, error_msg)) return
        i_vreg = reserve_i32_vreg(context%session)
        if (i_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the rank-2 row loop vreg'
            return
        end if
        backedge_i = i32_vreg(context%session, i_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_i, outer_body, &
                backedge_i, inner_body, header_i, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_i, &
                extent1, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, inner_body, &
                outer_latch, error_msg)) return

        if (.not. enter_liric_block(context, inner_body, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, header_j, extent1, &
                column_offset, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, header_i, &
                column_offset, linear_index, error_msg)) return
        if (.not. emit_ptr_load(context%session, &
                context%symbols(source_sym)%allocatable_descriptor_address, &
                source_data, error_msg)) return
        if (.not. emit_ptr_load(context%session, &
                context%symbols(target_sym)%allocatable_descriptor_address, &
                target_data, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, linear_index, idx64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx64, &
                i64_immediate(context%session, allocatable_elem_size(vk)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, source_data, byte_offset, &
                source_addr, error_msg)) return
        if (.not. emit_allocatable_element_load(context, vk, source_addr, value, &
                error_msg)) return
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_offset_dyn(context%session, target_data, byte_offset, &
                target_addr, error_msg)) return
        if (.not. emit_allocatable_element_store(context, vk, value, target_addr, &
                error_msg)) return
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_i, one, &
                i_vreg, next_i, error_msg)) return
        if (.not. emit_liric_br(context%session, inner_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_latch, error_msg)) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_j, one, &
                j_vreg, next_j, error_msg)) return
        if (.not. emit_liric_br(context%session, outer_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_exit, error_msg)) return
        handled = .true.
        call set_empty(error_msg)
    end subroutine lower_allocatable_runtime_rank2_copy

    subroutine lower_allocatable_runtime_rank3_copy(arena, node, target_sym, &
                                                    context, handled, error_msg)
        ! Copy a separate rank-3 intrinsic allocatable whose three extents are
        ! available only in the RHS descriptor.  The contiguous descriptor ABI
        ! makes a single linear loop sufficient: the target receives the full
        ! three-dimensional shape, while both owners use the same byte order.
        ! Components, aliases, globals, derived values, and unsupported kinds
        ! deliberately decline this path and retain their diagnostics.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: source_name
        integer :: source_sym, vk
        type(lr_operand_desc_t) :: extent1, extent2, extent3, total, total12
        type(lr_operand_desc_t) :: descriptor, data_ptr, source_data, target_data
        type(lr_operand_desc_t) :: entry_idx, header_idx, backedge_idx, next_idx
        type(lr_operand_desc_t) :: condition, idx64, byte_offset
        type(lr_operand_desc_t) :: source_addr, target_addr, value
        integer(c_int32_t) :: entry_block, header_block, body_block, latch_block
        integer(c_int32_t) :: exit_block, idx_vreg

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, node%value_index)) return
        if (is_identifier(arena, node%value_index)) then
            call get_identifier_name(arena, node%value_index, source_name, &
                                     error_msg)
        else
            select type (rhs => arena%entries(node%value_index)%node)
            type is (call_or_subscript_node)
                if (.not. allocated(rhs%name)) return
                if (allocated(rhs%arg_indices)) then
                    if (size(rhs%arg_indices) /= 0) return
                end if
                source_name = rhs%name
            class default
                return
            end select
        end if
        if (len_trim(error_msg) > 0) return

        vk = context%symbols(target_sym)%value_kind
        if (vk /= VALUE_I32 .and. vk /= VALUE_F32 .and. &
            vk /= VALUE_F64 .and. vk /= VALUE_LOGICAL) return
        if (context%symbols(target_sym)%allocatable_descriptor_address%kind == &
            LR_OP_KIND_GLOBAL) return
        source_sym = find_symbol_compat(context, source_name)
        if (source_sym <= 0) return
        if (.not. context%symbols(source_sym)%is_allocatable) return
        if (context%symbols(source_sym)%array_rank /= 3) return
        if (context%symbols(source_sym)%value_kind /= vk) return
        if (context%symbols(source_sym)%allocatable_static_size > 0) return
        if (source_sym == target_sym) return
        if (context%symbols(source_sym)%allocatable_descriptor_address%kind == &
            LR_OP_KIND_GLOBAL) return

        call allocatable_descriptor_extent_i32(context, source_sym, 1, extent1, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, source_sym, 2, extent2, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, source_sym, 3, extent3, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, extent2, &
                total12, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, total12, extent3, &
                total, error_msg)) return

        descriptor = context%symbols(target_sym)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return
        call lower_allocate_i32_3d_operands(extent1, extent2, extent3, target_sym, &
                                             context, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(target_sym)%allocatable_static_size = 0
        if (.not. emit_ptr_load(context%session, &
                context%symbols(source_sym)%allocatable_descriptor_address, &
                source_data, error_msg)) return
        if (.not. emit_ptr_load(context%session, descriptor, target_data, error_msg)) &
            return

        entry_idx = i32_immediate(context%session, 0_c_int64_t)
        entry_block = context%current_block_id
        header_block = create_liric_block(context%session)
        body_block = create_liric_block(context%session)
        latch_block = create_liric_block(context%session)
        exit_block = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return
        if (.not. enter_liric_block(context, header_block, error_msg)) return
        idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the rank-3 whole-copy loop vreg'
            return
        end if
        backedge_idx = i32_vreg(context%session, idx_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_idx, entry_block, &
                backedge_idx, latch_block, header_idx, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_idx, &
                total, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                exit_block, error_msg)) return

        if (.not. enter_liric_block(context, body_block, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, header_idx, idx64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx64, &
                i64_immediate(context%session, allocatable_elem_size(vk)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, source_data, byte_offset, &
                source_addr, error_msg)) return
        if (.not. emit_allocatable_element_load(context, vk, source_addr, value, &
                error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, target_data, byte_offset, &
                target_addr, error_msg)) return
        if (.not. emit_allocatable_element_store(context, vk, value, target_addr, &
                error_msg)) return
        if (.not. emit_liric_br(context%session, latch_block, error_msg)) return

        if (.not. enter_liric_block(context, latch_block, error_msg)) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_idx, &
                i32_immediate(context%session, 1_c_int64_t), idx_vreg, next_idx, &
                error_msg)) return
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. enter_liric_block(context, exit_block, error_msg)) return
        handled = .true.
        call set_empty(error_msg)
    end subroutine lower_allocatable_runtime_rank3_copy

    subroutine lower_allocatable_runtime_rank4_copy(arena, node, target_sym, &
                                                    context, handled, error_msg)
        ! Copy a separate rank-4 intrinsic allocatable whose four extents are
        ! available only in the RHS descriptor. The contiguous descriptor ABI
        ! makes a single linear loop sufficient: the target receives the full
        ! four-dimensional shape, while both owners use the same byte order.
        ! Components, aliases, globals, derived values, and unsupported kinds
        ! deliberately decline this path and retain their diagnostics.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: source_name
        integer :: source_sym, vk
        type(lr_operand_desc_t) :: extent1, extent2, extent3, extent4
        type(lr_operand_desc_t) :: total12, total123, total
        type(lr_operand_desc_t) :: descriptor, data_ptr, source_data, target_data
        type(lr_operand_desc_t) :: entry_idx, header_idx, backedge_idx, next_idx
        type(lr_operand_desc_t) :: condition, idx64, byte_offset
        type(lr_operand_desc_t) :: source_addr, target_addr, value
        integer(c_int32_t) :: entry_block, header_block, body_block, latch_block
        integer(c_int32_t) :: exit_block, idx_vreg

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, node%value_index)) return
        if (is_identifier(arena, node%value_index)) then
            call get_identifier_name(arena, node%value_index, source_name, &
                                     error_msg)
        else
            select type (rhs => arena%entries(node%value_index)%node)
            type is (call_or_subscript_node)
                if (.not. allocated(rhs%name)) return
                if (allocated(rhs%arg_indices)) then
                    if (size(rhs%arg_indices) /= 0) return
                end if
                source_name = rhs%name
            class default
                return
            end select
        end if
        if (len_trim(error_msg) > 0) return

        vk = context%symbols(target_sym)%value_kind
        if (vk /= VALUE_I32 .and. vk /= VALUE_F32 .and. &
            vk /= VALUE_F64 .and. vk /= VALUE_LOGICAL) return
        if (context%symbols(target_sym)%allocatable_descriptor_address%kind == &
            LR_OP_KIND_GLOBAL) return
        source_sym = find_symbol_compat(context, source_name)
        if (source_sym <= 0) return
        if (.not. context%symbols(source_sym)%is_allocatable) return
        if (context%symbols(source_sym)%array_rank /= 4) return
        if (context%symbols(source_sym)%value_kind /= vk) return
        if (context%symbols(source_sym)%allocatable_static_size > 0) return
        if (source_sym == target_sym) return
        if (context%symbols(source_sym)%allocatable_descriptor_address%kind == &
            LR_OP_KIND_GLOBAL) return

        call allocatable_descriptor_extent_i32(context, source_sym, 1, extent1, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, source_sym, 2, extent2, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, source_sym, 3, extent3, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, source_sym, 4, extent4, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, extent2, &
                total12, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, total12, extent3, &
                total123, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, total123, extent4, &
                total, error_msg)) return

        descriptor = context%symbols(target_sym)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return
        call lower_allocate_i32_4d_operands(extent1, extent2, extent3, extent4, &
                                             target_sym, context, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(target_sym)%allocatable_static_size = 0
        if (.not. emit_ptr_load(context%session, &
                context%symbols(source_sym)%allocatable_descriptor_address, &
                source_data, error_msg)) return
        if (.not. emit_ptr_load(context%session, descriptor, target_data, error_msg)) &
            return

        entry_idx = i32_immediate(context%session, 0_c_int64_t)
        entry_block = context%current_block_id
        header_block = create_liric_block(context%session)
        body_block = create_liric_block(context%session)
        latch_block = create_liric_block(context%session)
        exit_block = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return
        if (.not. enter_liric_block(context, header_block, error_msg)) return
        idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the rank-4 whole-copy loop vreg'
            return
        end if
        backedge_idx = i32_vreg(context%session, idx_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_idx, entry_block, &
                backedge_idx, latch_block, header_idx, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_idx, &
                total, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                exit_block, error_msg)) return

        if (.not. enter_liric_block(context, body_block, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, header_idx, idx64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx64, &
                i64_immediate(context%session, allocatable_elem_size(vk)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, source_data, byte_offset, &
                source_addr, error_msg)) return
        if (.not. emit_allocatable_element_load(context, vk, source_addr, value, &
                error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, target_data, byte_offset, &
                target_addr, error_msg)) return
        if (.not. emit_allocatable_element_store(context, vk, value, target_addr, &
                error_msg)) return
        if (.not. emit_liric_br(context%session, latch_block, error_msg)) return

        if (.not. enter_liric_block(context, latch_block, error_msg)) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_idx, &
                i32_immediate(context%session, 1_c_int64_t), idx_vreg, next_idx, &
                error_msg)) return
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. enter_liric_block(context, exit_block, error_msg)) return
        handled = .true.
        call set_empty(error_msg)
    end subroutine lower_allocatable_runtime_rank4_copy

    subroutine lower_allocatable_scalar_broadcast(arena, value_index, &
                                                  symbol_index, context, error_msg)
        ! a = scalar where a is a bounded intrinsic allocatable: store the scalar into every
        ! element. Requires the current extent to be a compile-time constant
        ! (allocatable_static_size), set by the preceding allocate.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, descriptor, data_ptr, addr
        type(lr_operand_desc_t) :: extent, entry_idx, header_idx, backedge_idx
        type(lr_operand_desc_t) :: condition, next_idx
        integer(c_int32_t) :: entry_block, header_block, body_block, &
            latch_block, exit_block, idx_vreg
        integer :: vk, n, i
        integer(c_int64_t) :: stride

        if (context%symbols(symbol_index)%array_rank > 4) then
            error_msg = 'allocatable scalar broadcast supports only rank-1 through '// &
                        'rank-4 arrays'
            return
        end if
        if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) then
            error_msg = 'scalar broadcast assignment to a character '// &
                        'allocatable is not supported'
            return
        end if
        vk = context%symbols(symbol_index)%value_kind
        call lower_allocatable_element_value(arena, value_index, vk, context, &
                                             value, error_msg)
        if (len_trim(error_msg) > 0) return

        stride = allocatable_elem_size(vk)
        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return

        n = context%symbols(symbol_index)%allocatable_static_size
        if (n <= 0) then
            ! A runtime-sized allocation keeps its extent in the descriptor.
            ! Use a counted loop here so assignment remains valid for both a
            ! zero-sized allocation and an extent that was not foldable when
            ! ALLOCATE was lowered.
            call alloc_runtime_element_count_i32(context, symbol_index, extent, &
                                                 error_msg)
            if (len_trim(error_msg) > 0) return
            entry_idx = i32_immediate(context%session, 0_c_int64_t)
            entry_block = context%current_block_id
            header_block = create_liric_block(context%session)
            body_block = create_liric_block(context%session)
            latch_block = create_liric_block(context%session)
            exit_block = create_liric_block(context%session)
            if (.not. emit_liric_br(context%session, header_block, error_msg)) return

            if (.not. set_liric_block(context%session, header_block, error_msg)) return
            context%current_block_id = header_block
            context%current_block_terminated = .false.
            idx_vreg = reserve_i32_vreg(context%session)
            if (idx_vreg == 0_c_int32_t) idx_vreg = reserve_i32_vreg(context%session)
            if (idx_vreg <= 0_c_int32_t) then
                error_msg = 'LIRIC could not reserve a positive backedge vreg'
                return
            end if
            backedge_idx = i32_vreg(context%session, idx_vreg)
            if (.not. emit_liric_i32_phi(context%session, entry_idx, entry_block, &
                    backedge_idx, latch_block, header_idx, error_msg)) return
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_idx, &
                    extent, condition, error_msg)) return
            if (.not. emit_liric_condbr(context%session, condition, body_block, &
                    exit_block, error_msg)) return

            if (.not. set_liric_block(context%session, body_block, error_msg)) return
            context%current_block_id = body_block
            context%current_block_terminated = .false.
            call store_array_element_at_operand(context, symbol_index, header_idx, &
                                                value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_br(context%session, latch_block, error_msg)) return

            if (.not. set_liric_block(context%session, latch_block, error_msg)) return
            context%current_block_id = latch_block
            context%current_block_terminated = .false.
            if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_idx, &
                    i32_immediate(context%session, 1_c_int64_t), idx_vreg, next_idx, &
                    error_msg)) return
            if (.not. emit_liric_br(context%session, header_block, error_msg)) return

            if (.not. set_liric_block(context%session, exit_block, error_msg)) return
            context%current_block_id = exit_block
            context%current_block_terminated = .false.
            call set_empty(error_msg)
            return
        end if

        do i = 0, n - 1
            if (.not. emit_ptr_offset(context%session, data_ptr, &
                    int(i, c_int64_t) * stride, addr, error_msg)) return
            if (.not. emit_allocatable_element_store(context, vk, value, addr, &
                                                     error_msg)) return
        end do
        call set_empty(error_msg)
    end subroutine lower_allocatable_scalar_broadcast

    subroutine lower_allocatable_elementwise_assignment(arena, node, &
                                                         symbol_index, context, &
                                                         error_msg)
        ! a = expr where a is a rank-1 allocatable and expr is a general
        ! elementwise expression (arithmetic over other arrays and/or
        ! scalars). Requires the current extent to be a compile-time
        ! constant (allocatable_static_size), set by a preceding allocate.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(array_expr_plan_t) :: plan
        integer :: array_size
        integer :: rhs_extent

        if (context%symbols(symbol_index)%array_rank /= 1) then
            error_msg = 'allocatable whole-array assignment from an expression '// &
                        'supports only rank-1 arrays'
            return
        end if
        if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) then
            error_msg = 'whole-array assignment from an expression to a '// &
                        'character allocatable is not supported'
            return
        end if
        array_size = context%symbols(symbol_index)%allocatable_static_size
        rhs_extent = elementwise_expression_extent(arena, node%value_index, context)
        if (rhs_extent > 0 .and. rhs_extent /= array_size) then
            ! F2018 10.2.1.3: an unallocated or nonconforming allocatable
            ! destination is (re)allocated to the shape of the right-hand side.
            call reallocate_allocatable_extent(symbol_index, rhs_extent, context, &
                                               error_msg)
            if (len_trim(error_msg) > 0) return
            array_size = rhs_extent
        end if
        if (array_size <= 0) then
            error_msg = 'allocatable whole-array assignment from an expression '// &
                        'requires a previously allocated constant extent'
            return
        end if
        call build_array_expression(context, symbol_index, node%value_index, &
                                    plan, error_msg)
        if (len_trim(error_msg) > 0) return
        call emit_array_expression_assignment(arena, plan, context, error_msg)
    end subroutine lower_allocatable_elementwise_assignment

    logical function allocatable_assignment_rhs_is_matmul(arena, node) result(is_matmul)
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node

        is_matmul = .false.
        if (.not. node_exists(arena, node%value_index)) return
        select type (rhs => arena%entries(node%value_index)%node)
        type is (call_or_subscript_node)
            if (allocated(rhs%name)) is_matmul = same_name(rhs%name, 'matmul')
        class default
            return
        end select
    end function allocatable_assignment_rhs_is_matmul

    subroutine lower_allocatable_matmul_assignment(arena, node, target_sym, &
                                                    context, error_msg)
        !! Evaluate MATMUL into a previously allocated rank-2 target with three
        !! runtime LIRIC loops. Allocatable extents are descriptor values, so a
        !! 96x96 benchmark does not become nearly a million compile-time IR
        !! operations or require a large temporary matrix in the compiler.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: a_sym, b_sym, value_kind
        type(lr_operand_desc_t) :: a_rows, a_cols, b_rows, b_cols
        type(lr_operand_desc_t) :: entry_j, header_j, backedge_j, next_j
        type(lr_operand_desc_t) :: entry_i, header_i, backedge_i, next_i
        type(lr_operand_desc_t) :: entry_k, header_k, backedge_k, next_k
        type(lr_operand_desc_t) :: sum_entry, sum_header, sum_backedge
        type(lr_operand_desc_t) :: a_col_offset, a_linear, b_col_offset, b_linear
        type(lr_operand_desc_t) :: a_value, b_value, product, next_sum, output_index
        type(lr_operand_desc_t) :: target_desc, old_data, target_data
        type(lr_operand_desc_t) :: a_rows64, b_cols64, total64, extents64(2)
        type(lr_operand_desc_t) :: condition
        type(lr_operand_desc_t) :: one
        integer(c_int32_t) :: outer_entry, outer_header, outer_body, outer_latch, &
                               outer_exit, inner_header, inner_body, k_header, &
                               k_body, k_latch, k_exit
        integer(c_int32_t) :: j_vreg, i_vreg, k_vreg, sum_vreg

        call set_empty(error_msg)
        if (context%symbols(target_sym)%array_rank == 1) then
            call lower_allocatable_matmul_vector_result(arena, node, target_sym, &
                                                        context, error_msg)
            return
        end if
        if (.not. node_exists(arena, node%value_index)) then
            error_msg = 'allocatable matmul assignment has no right-hand side'
            return
        end if
        select type (rhs => arena%entries(node%value_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(rhs%arg_indices) .or. size(rhs%arg_indices) /= 2) then
                error_msg = 'matmul requires exactly two array arguments'
                return
            end if
            call resolve_i32_array_argument(arena, rhs, 1, context, 'matmul', &
                                            'left operand', a_sym, error_msg)
            if (len_trim(error_msg) > 0) return
            call resolve_i32_array_argument(arena, rhs, 2, context, 'matmul', &
                                            'right operand', b_sym, error_msg)
            if (len_trim(error_msg) > 0) return
        class default
            error_msg = 'matmul requires an intrinsic call'
            return
        end select

        if (context%symbols(a_sym)%array_rank /= 2 .or. &
            context%symbols(b_sym)%array_rank /= 2 .or. &
            context%symbols(target_sym)%array_rank /= 2) then
            error_msg = 'allocatable matmul requires rank-2 arrays'
            return
        end if
        value_kind = context%symbols(target_sym)%value_kind
        if (context%symbols(a_sym)%value_kind /= value_kind .or. &
            context%symbols(b_sym)%value_kind /= value_kind) then
            error_msg = 'matmul operands and result must have the same kind'
            return
        end if
        if (value_kind /= VALUE_F32 .and. value_kind /= VALUE_F64 .and. &
            value_kind /= VALUE_I32) then
            error_msg = 'allocatable matmul supports real and default integer arrays'
            return
        end if

        call allocatable_descriptor_extent_i32(context, a_sym, 1, a_rows, error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, a_sym, 2, a_cols, error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, b_sym, 1, b_rows, error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, b_sym, 2, b_cols, error_msg)
        if (len_trim(error_msg) > 0) return

        ! Assignment to an unallocated allocatable (and to a shape-changing
        ! allocatable) owns the result shape.  Materialize the target storage
        ! from the operand extents before the runtime loops first dereference
        ! its descriptor; otherwise the null data pointer reaches the element
        ! address helper and the generated program crashes.
        if (.not. emit_liric_i32_to_i64(context%session, a_rows, a_rows64, &
                                       error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, b_cols, b_cols64, &
                                       error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, a_rows64, b_cols64, &
                                  total64, error_msg)) return
        target_desc = context%symbols(target_sym)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, target_desc, old_data, error_msg)) &
            return
        if (.not. emit_free(context%session, old_data, error_msg)) return
        if (.not. emit_malloc(context%session, total64, target_data, error_msg, &
                elem_size=i64_immediate(context%session, int( &
                    allocatable_elem_size(value_kind), c_int64_t)))) return
        if (.not. emit_ptr_store(context%session, target_data, target_desc, &
                                error_msg)) return
        extents64(1) = a_rows64
        extents64(2) = b_cols64
        call emit_alloc_desc_allocate_shape(context, target_desc, value_kind, 2, &
                                            extents64, error_msg)
        if (len_trim(error_msg) > 0) return

        one = i32_immediate(context%session, 1_c_int64_t)
        entry_j = i32_immediate(context%session, 0_c_int64_t)
        outer_entry = context%current_block_id
        outer_header = create_liric_block(context%session)
        outer_body = create_liric_block(context%session)
        outer_latch = create_liric_block(context%session)
        outer_exit = create_liric_block(context%session)
        inner_header = create_liric_block(context%session)
        inner_body = create_liric_block(context%session)
        k_header = create_liric_block(context%session)
        k_body = create_liric_block(context%session)
        k_latch = create_liric_block(context%session)
        k_exit = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, outer_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_header, error_msg)) return
        j_vreg = reserve_i32_vreg(context%session)
        if (j_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the matmul column loop vreg'
            return
        end if
        backedge_j = i32_vreg(context%session, j_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_j, outer_entry, &
                backedge_j, outer_latch, header_j, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_j, &
                b_cols, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, outer_body, &
                outer_exit, error_msg)) return

        if (.not. enter_liric_block(context, outer_body, error_msg)) return
        entry_i = i32_immediate(context%session, 0_c_int64_t)
        if (.not. emit_liric_br(context%session, inner_header, error_msg)) return

        if (.not. enter_liric_block(context, inner_header, error_msg)) return
        i_vreg = reserve_i32_vreg(context%session)
        if (i_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the matmul row loop vreg'
            return
        end if
        backedge_i = i32_vreg(context%session, i_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_i, outer_body, &
                backedge_i, k_exit, header_i, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_i, &
                a_rows, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, inner_body, &
                outer_latch, error_msg)) return

        if (.not. enter_liric_block(context, inner_body, error_msg)) return
        entry_k = i32_immediate(context%session, 0_c_int64_t)
        if (value_kind == VALUE_F32) then
            sum_entry = liric_f32_immediate(context%session, 0.0_c_float)
        else if (value_kind == VALUE_F64) then
            sum_entry = liric_f64_immediate(context%session, 0.0_c_double)
        else
            sum_entry = i32_immediate(context%session, 0_c_int64_t)
        end if
        if (.not. emit_liric_br(context%session, k_header, error_msg)) return

        if (.not. enter_liric_block(context, k_header, error_msg)) return
        k_vreg = reserve_i32_vreg(context%session)
        sum_vreg = reserve_i32_vreg(context%session)
        if (k_vreg <= 0_c_int32_t .or. sum_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the matmul reduction vregs'
            return
        end if
        backedge_k = i32_vreg(context%session, k_vreg)
        if (value_kind == VALUE_F32) then
            sum_backedge = f32_vreg(context%session, sum_vreg)
        else if (value_kind == VALUE_F64) then
            sum_backedge = f64_vreg(context%session, sum_vreg)
        else
            sum_backedge = i32_vreg(context%session, sum_vreg)
        end if
        if (.not. emit_liric_i32_phi(context%session, entry_k, inner_body, &
                backedge_k, k_latch, header_k, error_msg)) return
        if (.not. emit_liric_phi(context%session, sum_entry, inner_body, &
                sum_backedge, k_latch, sum_header, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_k, &
                a_cols, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, k_body, &
                k_exit, error_msg)) return

        if (.not. enter_liric_block(context, k_body, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, header_k, a_rows, &
                a_col_offset, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, header_i, &
                a_col_offset, a_linear, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, header_j, b_rows, &
                b_col_offset, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, header_k, &
                b_col_offset, b_linear, error_msg)) return
        call load_array_element_at_operand(context, a_sym, a_linear, a_value, &
                                           error_msg)
        if (len_trim(error_msg) > 0) return
        call load_array_element_at_operand(context, b_sym, b_linear, b_value, &
                                           error_msg)
        if (len_trim(error_msg) > 0) return
        if (value_kind == VALUE_F32) then
            if (.not. emit_liric_f32_binary(context%session, LR_OP_FMUL, a_value, &
                    b_value, product, error_msg)) return
            if (.not. emit_liric_f32_binary(context%session, LR_OP_FADD, sum_header, &
                    product, next_sum, error_msg)) return
        else if (value_kind == VALUE_F64) then
            if (.not. emit_liric_f64_binary(context%session, LR_OP_FMUL, a_value, &
                    b_value, product, error_msg)) return
            if (.not. emit_liric_f64_binary(context%session, LR_OP_FADD, sum_header, &
                    product, next_sum, error_msg)) return
        else
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, a_value, b_value, &
                    product, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_ADD, sum_header, &
                    product, next_sum, error_msg)) return
        end if
        if (.not. emit_liric_br(context%session, k_latch, error_msg)) return

        if (.not. enter_liric_block(context, k_latch, error_msg)) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_k, one, &
                k_vreg, next_k, error_msg)) return
        if (value_kind == VALUE_F32 .or. value_kind == VALUE_F64) then
            if (.not. emit_real_copy_to(context%session, next_sum, sum_vreg, &
                    sum_backedge, error_msg)) return
        else
            if (.not. emit_i32_copy_to(context%session, next_sum, sum_vreg, &
                    sum_backedge, error_msg)) return
        end if
        if (.not. emit_liric_br(context%session, k_header, error_msg)) return

        if (.not. enter_liric_block(context, k_exit, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, header_j, a_rows, &
                b_col_offset, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, header_i, &
                b_col_offset, output_index, error_msg)) return
        call store_array_element_at_operand(context, target_sym, output_index, &
                                            sum_header, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_i, one, &
                i_vreg, next_i, error_msg)) return
        if (.not. emit_liric_br(context%session, inner_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_latch, error_msg)) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_j, one, &
                j_vreg, next_j, error_msg)) return
        if (.not. emit_liric_br(context%session, outer_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_exit, error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_allocatable_matmul_assignment

    subroutine lower_allocatable_matmul_vector_result(arena, node, target_sym, &
                                                      context, error_msg)
        !! Allocate a rank-1 allocatable MATMUL result from fixed-shape vector
        !! operands, then reuse the ordinary vector MATMUL evaluator.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        integer, intent(in) :: target_sym
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: a_sym, b_sym, result_extent
        type(lr_operand_desc_t) :: old_data, extent

        call set_empty(error_msg)
        select type (rhs => arena%entries(node%value_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(rhs%arg_indices) .or. size(rhs%arg_indices) /= 2) then
                error_msg = 'matmul requires exactly two array arguments'
                return
            end if
            call resolve_i32_array_argument(arena, rhs, 1, context, 'matmul', &
                                            'left operand', a_sym, error_msg)
            if (len_trim(error_msg) > 0) return
            call resolve_i32_array_argument(arena, rhs, 2, context, 'matmul', &
                                            'right operand', b_sym, error_msg)
            if (len_trim(error_msg) > 0) return
        class default
            error_msg = 'matmul requires an intrinsic call'
            return
        end select

        if (context%symbols(a_sym)%array_rank == 1 .and. &
            context%symbols(b_sym)%array_rank == 2) then
            if (context%symbols(a_sym)%array_dim_sizes(1) /= &
                context%symbols(b_sym)%array_dim_sizes(1)) then
                error_msg = 'matmul requires conforming vector and matrix operands'
                return
            end if
            result_extent = context%symbols(b_sym)%array_dim_sizes(2)
        else if (context%symbols(a_sym)%array_rank == 2 .and. &
                 context%symbols(b_sym)%array_rank == 1) then
            if (context%symbols(a_sym)%array_dim_sizes(2) /= &
                context%symbols(b_sym)%array_dim_sizes(1)) then
                error_msg = 'matmul requires conforming matrix and vector operands'
                return
            end if
            result_extent = context%symbols(a_sym)%array_dim_sizes(1)
        else
            error_msg = 'allocatable matmul vector result requires one rank-1 operand'
            return
        end if
        if (result_extent <= 0) then
            error_msg = 'allocatable matmul result requires a positive extent'
            return
        end if
        if (context%symbols(a_sym)%value_kind /= &
            context%symbols(target_sym)%value_kind .or. &
            context%symbols(b_sym)%value_kind /= &
            context%symbols(target_sym)%value_kind) then
            error_msg = 'matmul operands and result must have the same kind'
            return
        end if

        extent = i32_immediate(context%session, int(result_extent, c_int64_t))
        if (.not. emit_ptr_load(context%session, &
                context%symbols(target_sym)%allocatable_descriptor_address, old_data, &
                error_msg)) return
        if (.not. emit_free(context%session, old_data, error_msg)) return
        call lower_allocate_i32_1d_operand(extent, target_sym, context, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(target_sym)%allocatable_static_size = result_extent
        context%symbols(target_sym)%array_size = result_extent
        context%symbols(target_sym)%array_dim_sizes(1) = result_extent
        call lower_matmul_vector_assignment(a_sym, b_sym, target_sym, context, &
                                             error_msg)
    end subroutine lower_allocatable_matmul_vector_result

    subroutine lower_allocatable_matvec_assignment(a_sym, b_sym, target_sym, &
                                                   context, error_msg)
        !! Evaluate a rank-2 allocatable matrix times a rank-1 vector into a
        !! fixed-size rank-1 target.  The matrix extents come from its
        !! descriptor, so the generated loop remains bounded at runtime.
        integer, intent(in) :: a_sym, b_sym, target_sym
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: value_kind
        type(lr_operand_desc_t) :: a_rows, a_cols
        type(lr_operand_desc_t) :: entry_i, header_i, backedge_i, next_i
        type(lr_operand_desc_t) :: entry_k, header_k, backedge_k, next_k
        type(lr_operand_desc_t) :: sum_entry, sum_header, sum_backedge
        type(lr_operand_desc_t) :: a_col_offset, a_linear
        type(lr_operand_desc_t) :: a_value, b_value, product, next_sum
        type(lr_operand_desc_t) :: condition, one
        integer(c_int32_t) :: outer_entry, outer_header, outer_body, outer_latch, &
                               outer_exit, inner_header, inner_body, inner_latch, &
                               inner_exit
        integer(c_int32_t) :: i_vreg, k_vreg, sum_vreg

        call set_empty(error_msg)
        if (context%symbols(a_sym)%array_rank /= 2 .or. &
            context%symbols(b_sym)%array_rank /= 1 .or. &
            context%symbols(target_sym)%array_rank /= 1) then
            error_msg = 'allocatable matvec requires matrix and vector arrays'
            return
        end if
        value_kind = context%symbols(target_sym)%value_kind
        if (context%symbols(a_sym)%value_kind /= value_kind .or. &
            context%symbols(b_sym)%value_kind /= value_kind) then
            error_msg = 'matvec operands and result must have the same kind'
            return
        end if
        if (value_kind /= VALUE_F32 .and. value_kind /= VALUE_F64 .and. &
            value_kind /= VALUE_I32) then
            error_msg = 'allocatable matvec supports real and default integer arrays'
            return
        end if

        call allocatable_descriptor_extent_i32(context, a_sym, 1, a_rows, error_msg)
        if (len_trim(error_msg) > 0) return
        call allocatable_descriptor_extent_i32(context, a_sym, 2, a_cols, error_msg)
        if (len_trim(error_msg) > 0) return

        one = i32_immediate(context%session, 1_c_int64_t)
        entry_i = i32_immediate(context%session, 0_c_int64_t)
        outer_entry = context%current_block_id
        outer_header = create_liric_block(context%session)
        outer_body = create_liric_block(context%session)
        outer_latch = create_liric_block(context%session)
        outer_exit = create_liric_block(context%session)
        inner_header = create_liric_block(context%session)
        inner_body = create_liric_block(context%session)
        inner_latch = create_liric_block(context%session)
        inner_exit = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, outer_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_header, error_msg)) return
        i_vreg = reserve_i32_vreg(context%session)
        if (i_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the matvec row loop vreg'
            return
        end if
        backedge_i = i32_vreg(context%session, i_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_i, outer_entry, &
                backedge_i, outer_latch, header_i, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_i, &
                a_rows, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, outer_body, &
                outer_exit, error_msg)) return

        if (.not. enter_liric_block(context, outer_body, error_msg)) return
        entry_k = i32_immediate(context%session, 0_c_int64_t)
        if (.not. emit_liric_br(context%session, inner_header, error_msg)) return

        if (.not. enter_liric_block(context, inner_header, error_msg)) return
        k_vreg = reserve_i32_vreg(context%session)
        sum_vreg = reserve_i32_vreg(context%session)
        if (k_vreg <= 0_c_int32_t .or. sum_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve the matvec reduction vregs'
            return
        end if
        backedge_k = i32_vreg(context%session, k_vreg)
        if (value_kind == VALUE_F32) then
            sum_entry = liric_f32_immediate(context%session, 0.0_c_float)
            sum_backedge = f32_vreg(context%session, sum_vreg)
        else if (value_kind == VALUE_F64) then
            sum_entry = liric_f64_immediate(context%session, 0.0_c_double)
            sum_backedge = f64_vreg(context%session, sum_vreg)
        else
            sum_entry = i32_immediate(context%session, 0_c_int64_t)
            sum_backedge = i32_vreg(context%session, sum_vreg)
        end if
        if (.not. emit_liric_i32_phi(context%session, entry_k, outer_body, &
                backedge_k, inner_latch, header_k, error_msg)) return
        if (.not. emit_liric_phi(context%session, sum_entry, outer_body, &
                sum_backedge, inner_latch, sum_header, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_k, &
                a_cols, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, inner_body, &
                inner_exit, error_msg)) return

        if (.not. enter_liric_block(context, inner_body, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, header_k, a_rows, &
                a_col_offset, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, header_i, &
                a_col_offset, a_linear, error_msg)) return
        call load_array_element_at_operand(context, a_sym, a_linear, a_value, &
                                           error_msg)
        if (len_trim(error_msg) > 0) return
        call load_array_element_at_operand(context, b_sym, header_k, b_value, &
                                           error_msg)
        if (len_trim(error_msg) > 0) return
        if (value_kind == VALUE_F32) then
            if (.not. emit_liric_f32_binary(context%session, LR_OP_FMUL, a_value, &
                    b_value, product, error_msg)) return
            if (.not. emit_liric_f32_binary(context%session, LR_OP_FADD, sum_header, &
                    product, next_sum, error_msg)) return
        else if (value_kind == VALUE_F64) then
            if (.not. emit_liric_f64_binary(context%session, LR_OP_FMUL, a_value, &
                    b_value, product, error_msg)) return
            if (.not. emit_liric_f64_binary(context%session, LR_OP_FADD, sum_header, &
                    product, next_sum, error_msg)) return
        else
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, a_value, b_value, &
                    product, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_ADD, sum_header, &
                    product, next_sum, error_msg)) return
        end if
        if (.not. emit_liric_br(context%session, inner_latch, error_msg)) return

        if (.not. enter_liric_block(context, inner_latch, error_msg)) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_k, one, &
                k_vreg, next_k, error_msg)) return
        if (value_kind == VALUE_F32 .or. value_kind == VALUE_F64) then
            if (.not. emit_real_copy_to(context%session, next_sum, sum_vreg, &
                    sum_backedge, error_msg)) return
        else
            if (.not. emit_i32_copy_to(context%session, next_sum, sum_vreg, &
                    sum_backedge, error_msg)) return
        end if
        if (.not. emit_liric_br(context%session, inner_header, error_msg)) return

        if (.not. enter_liric_block(context, inner_exit, error_msg)) return
        call store_array_element_at_operand(context, target_sym, header_i, &
                                            sum_header, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_br(context%session, outer_latch, error_msg)) return

        if (.not. enter_liric_block(context, outer_latch, error_msg)) return
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_i, one, &
                i_vreg, next_i, error_msg)) return
        if (.not. emit_liric_br(context%session, outer_header, error_msg)) return

        if (.not. enter_liric_block(context, outer_exit, error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_allocatable_matvec_assignment

    logical function enter_liric_block(context, block_id, error_msg) result(ok)
        type(lowering_context_t), intent(inout) :: context
        integer(c_int32_t), intent(in) :: block_id
        character(len=:), allocatable, intent(out) :: error_msg

        ok = set_liric_block(context%session, block_id, error_msg)
        if (.not. ok) return
        context%current_block_id = block_id
        context%current_block_terminated = .false.
        call set_empty(error_msg)
    end function enter_liric_block

    subroutine allocatable_descriptor_extent_i32(context, symbol_index, dim, &
                                                 extent_i32, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, dim
        type(lr_operand_desc_t), intent(out) :: extent_i32
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: extent_i64

        call emit_alloc_desc_load_extent(context, &
            context%symbols(symbol_index)%allocatable_descriptor_address, dim, &
            extent_i64, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i64_to_i32(context%session, extent_i64, extent_i32, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine allocatable_descriptor_extent_i32

    subroutine reallocate_allocatable_extent(symbol_index, n, context, error_msg)
        ! Free the current allocation (a null data pointer marks the array
        ! unallocated, so freeing is unconditional) and allocate n elements.
        integer, intent(in) :: symbol_index
        integer, intent(in) :: n
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr, n_i32

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return
        n_i32 = i32_immediate(context%session, int(n, c_int64_t))
        call lower_allocate_i32_1d_operand(n_i32, symbol_index, context, error_msg)
        if (len_trim(error_msg) > 0) return
        context%symbols(symbol_index)%allocatable_static_size = n
        call set_empty(error_msg)
    end subroutine reallocate_allocatable_extent

    recursive integer function elementwise_expression_extent(arena, node_index, &
                                                             context) result(n)
        ! Compile-time element count of a rank-1 elementwise right-hand side:
        ! the extent of its first array operand. Zero when no operand carries a
        ! known extent, which leaves the destination's current extent in force.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: id_name, err, bin_op
        integer :: sym, bin_left, bin_right, bin_line, bin_col

        n = 0
        if (.not. node_exists(arena, node_index)) return
        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, err)
            if (len_trim(err) > 0) return
            sym = find_symbol_compat(context, id_name)
            if (sym <= 0) return
            if (.not. is_elementwise_array_operand(context, sym)) return
            if (context%symbols(sym)%array_rank > 1) return
            n = effective_array_extent(context, sym)
            return
        end if
        if (.not. is_binary_op(arena, node_index)) return
        call get_binary_op_info(arena, node_index, bin_op, bin_left, bin_right, &
                                bin_line, bin_col, err)
        if (len_trim(err) > 0) return
        n = elementwise_expression_extent(arena, bin_left, context)
        if (n > 0) return
        n = elementwise_expression_extent(arena, bin_right, context)
    end function elementwise_expression_extent

    logical function is_scalar_broadcast_to_allocatable(arena, node_index, &
                                                        context) result(scalar)
        ! True when the RHS broadcasts into an allocatable: a literal, or an
        ! identifier naming a genuine scalar. An allocatable, array, or pointer
        ! identifier is not a scalar, so a = b (both allocatable) is rejected.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: name, err
        integer :: sym

        scalar = .false.
        if (.not. node_exists(arena, node_index)) return
        select type (n => arena%entries(node_index)%node)
        type is (literal_node)
            scalar = .true.
            return
        end select
        if (.not. is_identifier(arena, node_index)) return
        call get_identifier_name(arena, node_index, name, err)
        if (len_trim(err) > 0) return
        sym = find_symbol_compat(context, name)
        if (sym <= 0) return
        scalar = .not. context%symbols(sym)%is_array .and. &
                 .not. context%symbols(sym)%is_allocatable .and. &
                 .not. context%symbols(sym)%is_pointer
    end function is_scalar_broadcast_to_allocatable

    subroutine lower_allocatable_element_value(arena, expr_index, vk, context, &
                                               value, error_msg)
        ! Lower one element-typed value for an allocatable, by element kind.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        integer, intent(in) :: vk
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        select case (vk)
        case (VALUE_F32)
            call lower_f32_expression(arena, expr_index, context, value, error_msg)
        case (VALUE_F64)
            call lower_f64_expression(arena, expr_index, context, value, error_msg)
        case (VALUE_LOGICAL)
            call lower_logical_expression(arena, expr_index, context, value, &
                                          error_msg)
        case default
            call lower_i32_expression(arena, expr_index, context, value, error_msg)
        end select
    end subroutine lower_allocatable_element_value

    logical function emit_allocatable_element_store(context, vk, value, addr, &
                                                    error_msg) result(ok)
        ! Typed store of one allocatable element by element kind.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: vk
        type(lr_operand_desc_t), intent(in) :: value, addr
        character(len=:), allocatable, intent(out) :: error_msg
        select case (vk)
        case (VALUE_F32)
            ok = emit_liric_f32_store(context%session, value, addr, error_msg)
        case (VALUE_F64)
            ok = emit_liric_f64_store(context%session, value, addr, error_msg)
        case default
            ok = emit_i32_store(context%session, value, addr, error_msg)
        end select
    end function emit_allocatable_element_store

    logical function emit_allocatable_element_load(context, vk, addr, value, &
                                                   error_msg) result(ok)
        ! Typed load of one allocatable element by element kind.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: vk
        type(lr_operand_desc_t), intent(in) :: addr
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        select case (vk)
        case (VALUE_F32)
            ok = emit_liric_f32_load(context%session, addr, value, error_msg)
        case (VALUE_F64)
            ok = emit_liric_f64_load(context%session, addr, value, error_msg)
        case default
            ok = emit_i32_load(context%session, addr, value, error_msg)
        end select
    end function emit_allocatable_element_load

    subroutine lower_deallocate_statement(arena, node, context, error_msg)
        ! deallocate(a) or deallocate(a, b, c): free each target independently.
        type(ast_arena_t), intent(in) :: arena
        type(deallocate_statement_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg

        if (.not. allocated(node%var_indices) .or. size(node%var_indices) < 1) then
            call unsupported_feature_error('deallocate statement', node%line, &
                node%column, 'deallocate statement has no target variable', &
                error_msg)
            return
        end if
        if (size(node%var_indices) > 1) then
            block
                integer :: k
                do k = 1, size(node%var_indices)
                    call lower_one_deallocate_var(arena, node, &
                        node%var_indices(k), context, error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
            end block
            return
        end if
        call lower_one_deallocate_var(arena, node, node%var_indices(1), context, &
                                      error_msg)
    end subroutine lower_deallocate_statement

    subroutine lower_one_deallocate_var(arena, node, vi, context, error_msg)
        ! Deallocate a single target (shared by single- and multi-variable
        ! deallocate). Handles an allocatable scalar component, a deferred-length
        ! character allocatable, a scalar allocatable, and a rank-1 through rank-4
        ! array.
        type(ast_arena_t), intent(in) :: arena
        type(deallocate_statement_node), intent(in) :: node
        integer, intent(in) :: vi
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: symbol_index
        logical :: handled

        if (.not. node_exists(arena, vi)) then
            error_msg = 'deallocate target is not an AST node'
            return
        end if
        call lower_deallocate_scalar_component(arena, vi, &
                                               context, handled, error_msg)
        if (len_trim(error_msg) > 0) return
        if (handled) return
        if (is_identifier(arena, vi)) then
            call get_identifier_name(arena, vi, name, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            call unsupported_feature_error('deallocate statement', node%line, &
                node%column, 'deallocate target must be a scalar array name', &
                error_msg)
            return
        end if

        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) then
            call unsupported_feature_error('deallocate statement', node%line, &
                node%column, 'deallocate target is not declared: '//trim(name), &
                error_msg)
            return
        end if
        if (context%symbols(symbol_index)%is_class_pointer) then
            call unsupported_feature_error('deallocate statement', node%line, &
                node%column, 'scalar class pointer ownership and finalization are '// &
                'not supported', error_msg)
            return
        end if
        if (context%symbols(symbol_index)%is_deferred_character) then
            call lower_deallocate_deferred_char(symbol_index, context, error_msg)
            return
        end if
        if (.not. context%symbols(symbol_index)%is_allocatable) then
            call unsupported_feature_error('deallocate statement', node%line, &
                node%column, 'deallocate target is not an allocatable array: '// &
                trim(name), error_msg)
            return
        end if
        if (context%symbols(symbol_index)%array_rank == 0) then
            if (context%symbols(symbol_index)%value_kind == VALUE_CLASS_STAR) then
                call lower_deallocate_class_star_scalar(symbol_index, context, &
                                                        error_msg)
                return
            end if
            call lower_deallocate_scalar(symbol_index, context, error_msg)
            return
        end if

        call lower_deallocate_i32(symbol_index, context, error_msg)
    end subroutine lower_one_deallocate_var

    subroutine lower_deallocate_deferred_char(symbol_index, context, error_msg)
        ! deallocate(str) for a character(len=:), allocatable scalar. Release
        ! the storage first: the data slot may hold a static string pointer
        ! (after str = literal) or a stack buffer, which the storage class
        ! distinguishes from heap storage this descriptor owns, so only owned
        ! storage is returned and it is returned exactly once. Then reset the
        ! descriptor to the ABI null state, which is what later reads see.
        use, intrinsic :: iso_c_binding, only: c_int64_t
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg

        call release_owned_character_storage(context, symbol_index, error_msg)
        if (len_trim(error_msg) > 0) return
        if (context%symbols(symbol_index)%has_character_ownership) then
            if (.not. emit_i64_store(context%session, &
                    i64_immediate(context%session, 0_c_int64_t), &
                    context%symbols(symbol_index)%deferred_capacity, &
                    error_msg)) return
        end if
        if (.not. emit_i64_store(context%session, &
                i64_immediate(context%session, 0_c_int64_t), &
                context%symbols(symbol_index)%deferred_data, error_msg)) return
        if (.not. emit_i64_store(context%session, &
                i64_immediate(context%session, 0_c_int64_t), &
                context%symbols(symbol_index)%deferred_length, error_msg)) return
        context%symbols(symbol_index)%has_character_value = .false.
        call set_empty(error_msg)
    end subroutine lower_deallocate_deferred_char

    subroutine lower_deallocate_i32(symbol_index, context, error_msg)
        ! free(descriptor.data); zero descriptor. Works for rank-1 through rank-4.
        ! free(NULL) is a no-op, so an unallocated variable is handled safely.
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr, zero

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        ! Deallocation ends the array's lifetime: finalize each element before
        ! the storage is released (#403 / #643). The finalizer loop splits the
        ! control flow (its exit is reached both when the array is unallocated
        ! and when every element has been finalized), so the descriptor data
        ! pointer is reloaded in that merge block before it is freed. The
        ! descriptor is unchanged until emit_alloc_desc_clear, so the reload
        ! is dominance-safe and free(NULL) remains a no-op for an unallocated
        ! entity.
        if (context%symbols(symbol_index)%is_derived) then
            call emit_array_finalizer_call(context, symbol_index, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, &
                error_msg)) return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return

        call emit_alloc_desc_clear(context, descriptor, error_msg)
        if (len_trim(error_msg) > 0) return
        if (context%symbols(symbol_index)%value_kind == VALUE_CLASS_STAR) then
            if (.not. emit_i64_store(context%session, &
                    i64_immediate(context%session, 0_c_int64_t), &
                    context%symbols(symbol_index)%deferred_length, error_msg)) return
        end if
    end subroutine lower_deallocate_i32

    subroutine lower_deallocate_class_star_scalar(symbol_index, context, error_msg)
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: data_ptr

        if (.not. emit_ptr_load(context%session, &
                context%symbols(symbol_index)%deferred_data, data_ptr, error_msg)) return
        if (.not. emit_free(context%session, data_ptr, error_msg)) return
        if (.not. emit_ptr_store(context%session, null_ptr_operand(context), &
                context%symbols(symbol_index)%deferred_data, error_msg)) return
        if (.not. emit_i64_store(context%session, &
                i64_immediate(context%session, 0_c_int64_t), &
                context%symbols(symbol_index)%deferred_length, error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_deallocate_class_star_scalar

    subroutine lower_move_alloc(arena, arg_indices, context, error_msg)
        ! move_alloc(from, to): copy the canonical descriptor from -> to, then
        ! return from to the unallocated state. The whole record is copied, so
        ! this works for every rank the descriptor supports.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: from_name, to_name
        integer :: from_sym, to_sym, k
        type(lr_operand_desc_t) :: from_desc, to_desc, val, zero

        if (size(arg_indices) /= 2) then
            error_msg = 'move_alloc requires exactly two arguments'
            return
        end if
        if (.not. is_identifier(arena, arg_indices(1)) .or. &
            .not. is_identifier(arena, arg_indices(2))) then
            error_msg = 'move_alloc arguments must be allocatable array names'
            return
        end if
        call get_identifier_name(arena, arg_indices(1), from_name, error_msg)
        if (len_trim(error_msg) > 0) return
        call get_identifier_name(arena, arg_indices(2), to_name, error_msg)
        if (len_trim(error_msg) > 0) return
        from_sym = find_symbol_compat(context, from_name)
        to_sym   = find_symbol_compat(context, to_name)
        if (from_sym <= 0 .or. .not. context%symbols(from_sym)%is_allocatable) then
            error_msg = 'move_alloc: from argument is not an allocatable: '// &
                        trim(from_name)
            return
        end if
        if (to_sym <= 0 .or. .not. context%symbols(to_sym)%is_allocatable) then
            error_msg = 'move_alloc: to argument is not an allocatable: '// &
                        trim(to_name)
            return
        end if

        ! Scalar allocatable derived: the association state is a compile-time
        ! folded heap pointer (element_address + has_address), not a runtime
        ! descriptor. move_alloc hands the instance over and unassociates from.
        if (context%symbols(from_sym)%is_derived .and. &
            context%symbols(from_sym)%array_rank == 0 .and. &
            context%symbols(to_sym)%is_derived .and. &
            context%symbols(to_sym)%array_rank == 0) then
            context%symbols(to_sym)%element_address = &
                context%symbols(from_sym)%element_address
            context%symbols(to_sym)%array_size = &
                context%symbols(from_sym)%array_size
            context%symbols(to_sym)%has_address = &
                context%symbols(from_sym)%has_address
            context%symbols(from_sym)%has_address = .false.
            call set_empty(error_msg)
            return
        end if

        from_desc = context%symbols(from_sym)%allocatable_descriptor_address
        to_desc   = context%symbols(to_sym)%allocatable_descriptor_address
        zero = i64_immediate(context%session, 0_c_int64_t)

        ! Hand the whole descriptor over: base, element metadata, flags, and
        ! every dimension's lower bound, extent, and stride. Copying only a
        ! fixed prefix would silently drop the shape.
        do k = 0, ALLOC_DESCRIPTOR_BYTES/8 - 1
            if (.not. emit_i64_load_at(context%session, from_desc, &
                    int(k*8, c_int64_t), val, error_msg)) return
            if (.not. emit_i64_store_at(context%session, val, to_desc, &
                    int(k*8, c_int64_t), error_msg)) return
        end do

        ! The source becomes unallocated. Ownership moved with the base
        ! pointer, so clearing must not free anything.
        call emit_alloc_desc_clear(context, from_desc, error_msg)
    end subroutine lower_move_alloc

    logical function is_allocatable_element_ref(node, context) result(is_ref)
        ! a(i), a(i,j), or a(i,j,k) where a is an allocatable, even when FortFront did not
        ! flag the call_or_subscript node as an array access. The subscript count
        ! must match the allocatable rank.
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: symbol_index, rank, nargs

        is_ref = .false.
        if (.not. allocated(node%name)) return
        if (.not. allocated(node%arg_indices)) return
        if (is_contained_function_reference(node, context)) return
        nargs = size(node%arg_indices)
        if (nargs < 1 .or. nargs > 4) return
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) return
        if (.not. context%symbols(symbol_index)%is_allocatable) return
        rank = context%symbols(symbol_index)%array_rank
        if (rank == 0) rank = 1   ! pre-B2e rank-1 default
        is_ref = (nargs == rank)
    end function is_allocatable_element_ref

    logical function is_declared_array_element_ref(node, context) result(is_ref)
        ! a(i) or a(i,j) where a is a declared (non-allocatable) array symbol,
        ! even when FortFront did not flag the node as an array access. This gap
        ! shows up for array dummy arguments inside module procedures, where the
        ! usage node keeps is_array_access = .false. The subscript count must
        ! match the array rank and every subscript must be scalar (a range
        ! subscript is an array section, handled elsewhere).
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: symbol_index, rank, nargs, i

        is_ref = .false.
        if (.not. allocated(node%name)) return
        if (.not. allocated(node%arg_indices)) return
        nargs = size(node%arg_indices)
        if (nargs < 1 .or. nargs > 4) return
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) return
        if (is_contained_function_reference(node, context)) then
            ! An ASSOCIATE name can be represented by the same call-shaped AST
            ! node as a contained function reference. A declared array symbol
            ! still wins: Fortran cannot declare a function and an array with
            ! the same local name.
            if (.not. context%symbols(symbol_index)%is_array) return
        end if
        if (.not. context%symbols(symbol_index)%is_array) return
        if (context%symbols(symbol_index)%is_allocatable) return
        do i = 1, nargs
            if (.not. node_exists(context%arena, node%arg_indices(i))) return
            select type (arg => context%arena%entries(node%arg_indices(i))%node)
            type is (range_expression_node)
                return
            end select
        end do
        rank = context%symbols(symbol_index)%array_rank
        if (rank == 0) rank = 1
        is_ref = (nargs == rank)
    end function is_declared_array_element_ref

    subroutine lower_allocatable_element_address(arena, node, symbol_index, &
                                                 context, element_address, error_msg)
        ! Runtime element address for a rank-1/rank-2/rank-3/rank-4 intrinsic allocatable.
        ! The canonical descriptor stores the data pointer at offset 0 and
        ! (lower bound, extent, byte stride) for each dimension in its records.
        ! The access below uses the lower bounds and extents for dimensions 1-3.
        ! rank-1: linear = i - lower1
        ! rank-2: linear = offset1 + extent1 * offset2
        ! rank-3: linear = offset1 + extent1*offset2 + extent1*extent2*offset3
        ! rank-4: linear = offset1 + extent1*offset2 + extent1*extent2*offset3 +
        !          extent1*extent2*extent3*offset4
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: element_address
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr
        type(lr_operand_desc_t) :: lower1, lower2, lower3, lower4
        type(lr_operand_desc_t) :: idx1_i32, idx1_i64, offset1_i64
        type(lr_operand_desc_t) :: idx2_i32, idx2_i64, offset2_i64
        type(lr_operand_desc_t) :: idx3_i32, idx3_i64, offset3_i64
        type(lr_operand_desc_t) :: idx4_i32, idx4_i64, offset4_i64
        type(lr_operand_desc_t) :: extent1, extent2, extent3, linear_i64
        type(lr_operand_desc_t) :: stride1, stride2, stride3, stride4
        type(lr_operand_desc_t) :: byte_offset, tmp, tmp2, tmp3
        logical :: byte_offset_ready
        integer :: rank, arg_count

        byte_offset_ready = .false.
        rank = context%symbols(symbol_index)%array_rank
        if (rank == 0) rank = 1   ! pre-B2e rank-1 default
        arg_count = 0
        if (allocated(node%arg_indices)) arg_count = size(node%arg_indices)
        if (arg_count /= rank) then
            call unsupported_feature_error('allocatable element access', node%line, &
                node%column, 'subscript count does not match allocatable rank', &
                error_msg)
            return
        end if

        call validate_i32_array_subscript(arena, node%arg_indices(1), context, &
                                          error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, node%arg_indices(1), context, idx1_i32, &
                                  error_msg)
        if (len_trim(error_msg) > 0) return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        call emit_alloc_desc_load_lower(context, descriptor, 1, lower1, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, idx1_i32, idx1_i64, &
                error_msg, sign_extend=.true.)) return
        if (.not. emit_i64_binary(context%session, LR_OP_SUB, idx1_i64, lower1, &
                offset1_i64, error_msg)) return

        if (rank == 1) then
            linear_i64 = offset1_i64
        else
            ! rank >= 2: linear = offset1 + extent1 * (j - lower2)
            ! The descriptor stores the extent directly, so the old
            ! upper - lower + 1 reconstruction is gone.
            call emit_alloc_desc_load_extent(context, descriptor, 1, extent1, &
                                             error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_alloc_desc_load_lower(context, descriptor, 2, lower2, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
            call validate_i32_array_subscript(arena, node%arg_indices(2), context, &
                                              error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i32_expression(arena, node%arg_indices(2), context, &
                                      idx2_i32, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, idx2_i32, idx2_i64, &
                    error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_SUB, idx2_i64, lower2, &
                    offset2_i64, error_msg)) return
            ! linear = offset1 + extent1 * offset2
            ! Use tmp to avoid aliasing (linear_i64 as both rhs and result is UB).
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, extent1, &
                    offset2_i64, tmp, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_ADD, offset1_i64, &
                    tmp, linear_i64, error_msg)) return
            if (rank == 3) then
                call emit_alloc_desc_load_extent(context, descriptor, 2, extent2, &
                                                 error_msg)
                if (len_trim(error_msg) > 0) return
                call emit_alloc_desc_load_lower(context, descriptor, 3, lower3, &
                                                error_msg)
                if (len_trim(error_msg) > 0) return
                call validate_i32_array_subscript(arena, node%arg_indices(3), &
                                                  context, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_i32_expression(arena, node%arg_indices(3), context, &
                                          idx3_i32, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_to_i64(context%session, idx3_i32, &
                        idx3_i64, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_SUB, idx3_i64, &
                        lower3, offset3_i64, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, extent1, &
                        extent2, tmp2, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, tmp2, &
                        offset3_i64, tmp, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, linear_i64, &
                        tmp, tmp2, error_msg)) return
                linear_i64 = tmp2
            else if (rank == 4) then
                call emit_alloc_desc_load_lower(context, descriptor, 3, lower3, &
                                                error_msg)
                if (len_trim(error_msg) > 0) return
                call validate_i32_array_subscript(arena, node%arg_indices(3), &
                                                  context, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_i32_expression(arena, node%arg_indices(3), context, &
                                          idx3_i32, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_to_i64(context%session, idx3_i32, &
                        idx3_i64, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_SUB, idx3_i64, &
                        lower3, offset3_i64, error_msg)) return
                call emit_alloc_desc_load_lower(context, descriptor, 4, lower4, &
                                                error_msg)
                if (len_trim(error_msg) > 0) return
                call validate_i32_array_subscript(arena, node%arg_indices(4), &
                                                  context, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_i32_expression(arena, node%arg_indices(4), context, &
                                          idx4_i32, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_to_i64(context%session, idx4_i32, &
                        idx4_i64, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_SUB, idx4_i64, &
                        lower4, offset4_i64, error_msg)) return
                if (.not. emit_i64_load_at(context%session, descriptor, &
                        alloc_desc_dim_offset(1, int(ARRAY_DIMENSION_STRIDE_OFFSET, &
                            c_int64_t)), stride1, error_msg)) return
                if (.not. emit_i64_load_at(context%session, descriptor, &
                        alloc_desc_dim_offset(2, int(ARRAY_DIMENSION_STRIDE_OFFSET, &
                            c_int64_t)), stride2, error_msg)) return
                if (.not. emit_i64_load_at(context%session, descriptor, &
                        alloc_desc_dim_offset(3, int(ARRAY_DIMENSION_STRIDE_OFFSET, &
                            c_int64_t)), stride3, error_msg)) return
                if (.not. emit_i64_load_at(context%session, descriptor, &
                        alloc_desc_dim_offset(4, int(ARRAY_DIMENSION_STRIDE_OFFSET, &
                            c_int64_t)), stride4, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, offset1_i64, &
                        stride1, tmp, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, offset2_i64, &
                        stride2, tmp2, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, tmp, &
                        tmp2, byte_offset, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, offset3_i64, &
                        stride3, tmp, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, byte_offset, &
                        tmp, tmp2, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, offset4_i64, &
                        stride4, tmp, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, tmp2, &
                        tmp, byte_offset, error_msg)) return
                byte_offset_ready = .true.
            end if
        end if

        if (.not. byte_offset_ready) then
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, linear_i64, &
                    i64_immediate(context%session, &
                        allocatable_elem_size(context%symbols(symbol_index)%value_kind)), &
                    byte_offset, error_msg)) return
        end if
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                element_address, error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_allocatable_element_address

    subroutine init_allocatable_character_blanks(context, symbol_index, error_msg)
        ! Blank-fill every slot of a freshly allocated 1-D fixed-length
        ! character allocatable array, mirroring init_character_array_blanks
        ! for the fixed-size sibling. Requires a compile-time constant extent
        ! (set by record_allocatable_static_size); a runtime-only extent
        ! leaves slots as raw malloc bytes (null pointers are not guaranteed).
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=64) :: string_name
        character(len=:), allocatable :: blanks
        type(lr_operand_desc_t) :: blank_ptr, descriptor, data_ptr, slot_addr
        integer :: n, character_length, i

        call set_empty(error_msg)
        n = context%symbols(symbol_index)%allocatable_static_size
        if (n <= 0) return
        character_length = context%symbols(symbol_index)%character_length

        allocate (character(len=character_length) :: blanks)
        blanks = repeat(' ', character_length)
        context%string_literal_count = context%string_literal_count + 1
        string_name = ffc_unit_global_name( &
            context, 'char.', context%string_literal_count)
        call materialize_liric_string(context%session, trim(string_name), blanks, &
                                      blank_ptr, error_msg)
        if (len_trim(error_msg) > 0) return

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        do i = 0, n - 1
            if (.not. emit_ptr_offset(context%session, data_ptr, &
                    int(i, c_int64_t) * allocatable_elem_size(VALUE_CHARACTER), &
                    slot_addr, error_msg)) return
            if (.not. emit_ptr_store(context%session, blank_ptr, slot_addr, &
                                     error_msg)) return
        end do
        call set_empty(error_msg)
    end subroutine init_allocatable_character_blanks

    subroutine lower_allocatable_character_element_assignment(arena, node, &
                                                              target, context, &
                                                              error_msg)
        ! a(i) = "text" for a 1-D fixed-length character allocatable array:
        ! materialize the normalized literal and store its pointer in the
        ! runtime-addressed slot. Mirrors
        ! lower_character_array_element_assignment for the fixed-size sibling.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(call_or_subscript_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index
        type(lr_operand_desc_t) :: slot_addr, string_ptr
        character(len=:), allocatable :: literal_text
        character(len=64) :: string_name
        logical :: fold_ok

        if (.not. node_exists(arena, node%value_index)) then
            error_msg = 'character allocatable assignment value does not exist'
            return
        end if
        call concat_character_literals(arena, node%value_index, literal_text, &
                                       fold_ok)
        if (.not. fold_ok) then
            call unsupported_feature_error('character allocatable assignment', &
                node%line, node%column, 'direct LIRIC session supports only '// &
                'character-literal assignment into a character allocatable '// &
                'element', error_msg)
            return
        end if

        if (.not. allocated(target%name)) then
            error_msg = 'character allocatable assignment target has no name'
            return
        end if
        symbol_index = find_symbol_compat(context, target%name)
        if (symbol_index <= 0) then
            error_msg = 'character allocatable array was not declared: '// &
                        trim(target%name)
            return
        end if
        call lower_allocatable_element_address(arena, target, symbol_index, &
                                               context, slot_addr, error_msg)
        if (len_trim(error_msg) > 0) return

        call normalize_character_literal(literal_text, &
            context%symbols(symbol_index)%character_length)
        context%string_literal_count = context%string_literal_count + 1
        string_name = ffc_unit_global_name( &
            context, 'char.', context%string_literal_count)
        call materialize_liric_string(context%session, trim(string_name), &
                                      literal_text, string_ptr, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_store(context%session, string_ptr, slot_addr, &
                                 error_msg)) then
            error_msg = 'char_alloc_assign_store: '//error_msg
            return
        end if
        call set_empty(error_msg)
    end subroutine lower_allocatable_character_element_assignment

    subroutine lower_allocatable_character_element_print(arena, node, context, &
                                                          use_value, error_msg)
        ! print *, a(i) for a 1-D fixed-length character allocatable array:
        ! load the slot pointer and reuse the scalar string print path.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        logical, intent(in) :: use_value
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index
        type(lr_operand_desc_t) :: slot_addr, string_ptr

        if (.not. allocated(node%name)) then
            error_msg = 'character allocatable print target has no name'
            return
        end if
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) then
            error_msg = 'character allocatable array was not declared: '// &
                        trim(node%name)
            return
        end if
        call lower_allocatable_element_address(arena, node, symbol_index, &
                                               context, slot_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, slot_addr, string_ptr, &
                                error_msg)) then
            error_msg = 'char_alloc_print_load: '//error_msg
            return
        end if
        if (use_value) then
            if (.not. emit_liric_print_string_operand_value(context%session, &
                    context%str_print_format_id, string_ptr, error_msg)) return
        else
            if (.not. emit_liric_print_string_operand(context%session, &
                    context%str_print_format_id, string_ptr, error_msg)) return
        end if
        call set_empty(error_msg)
    end subroutine lower_allocatable_character_element_print

    subroutine emit_allocatable_character_print_items(context, sym, handled, &
                                                       error_msg)
        ! Whole-array print of a rank-1 fixed-length character allocatable
        ! whose extent is known at compile time: one leading list-directed
        ! space, then every element with no inter-element separator (matching
        ! gfortran's character list output).
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: sym
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr, slot_addr, string_ptr
        integer(c_int64_t) :: stride, k, n

        handled = .false.
        call set_empty(error_msg)
        if (context%symbols(sym)%array_rank == 2) return
        n = int(context%symbols(sym)%allocatable_static_size, c_int64_t)
        if (n <= 0_c_int64_t) return

        handled = .true.
        stride = allocatable_elem_size(VALUE_CHARACTER)
        descriptor = context%symbols(sym)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        if (.not. emit_liric_print_space(context%session, error_msg)) return
        do k = 0_c_int64_t, n - 1_c_int64_t
            if (.not. emit_ptr_offset(context%session, data_ptr, k * stride, &
                                      slot_addr, error_msg)) return
            if (.not. emit_ptr_load(context%session, slot_addr, string_ptr, &
                                    error_msg)) return
            if (.not. emit_liric_print_string_operand_value(context%session, &
                    context%str_print_format_id, string_ptr, error_msg)) return
        end do
        call set_empty(error_msg)
    end subroutine emit_allocatable_character_print_items

    pure integer(c_int64_t) function allocatable_elem_size(value_kind) result(sz)
        ! Byte stride of one allocatable element. i32/f32/logical occupy 4 bytes;
        ! i64/f64/a character slot pointer occupy 8. Logical uses an i32 slot,
        ! matching the array path.
        integer, intent(in) :: value_kind
        select case (value_kind)
        case (VALUE_C8)
            sz = 16_c_int64_t
        case (VALUE_C4)
            sz = 8_c_int64_t
        case (VALUE_F64, VALUE_I64, VALUE_CHARACTER)
            sz = 8_c_int64_t
        case default
            sz = 4_c_int64_t
        end select
    end function allocatable_elem_size

    subroutine declare_allocatable(context, name, rank, value_kind, error_msg, &
                                   element_bytes)
        ! Stack-allocate and zero the canonical 200-byte descriptor. Its data
        ! pointer is at offset 0; each dimension stores lower bound, extent,
        ! and byte stride. data == 0 marks the array unallocated. The element
        ! kind lives on the symbol's value_kind; the descriptor is kind-agnostic.
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(in) :: rank
        integer, intent(in) :: value_kind
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t), intent(in), optional :: element_bytes
        type(lr_operand_desc_t) :: descriptor, zero
        integer :: index, k

        index = find_symbol_compat(context, name)
        if (index > 0) then
            ! The allocatable array function result was pre-registered onto the
            ! caller's descriptor (param 0). Its body declaration re-states the
            ! type; adopt it rather than flagging a duplicate.
            if (index == context%current_function_result_index) then
                if (context%symbols(index)%is_allocatable .and. &
                    context%symbols(index)%is_array) then
                    context%symbols(index)%value_kind = value_kind
                    context%symbols(index)%is_array = rank > 0
                    context%symbols(index)%array_rank = rank
                    call set_empty(error_msg)
                    return
                end if
            end if
            ! An allocatable dummy argument: the parameter symbol was already
            ! registered generically at call-entry binding. The incoming
            ! parameter pointer IS the caller's own descriptor address
            ! (passed by allocatable_array_actual_descriptor_address), so
            ! adopt it directly instead of allocating fresh storage -- writes
            ! to the descriptor (allocate/deallocate) then land in the
            ! caller's frame too.
            if (context%symbols(index)%is_parameter .and. &
                .not. context%symbols(index)%is_array .and. &
                .not. context%symbols(index)%is_allocatable) then
                context%symbols(index)%value_kind = value_kind
                context%symbols(index)%is_allocatable = .true.
                context%symbols(index)%is_array = rank > 0
                context%symbols(index)%array_rank = rank
                context%symbols(index)%allocatable_descriptor_address = &
                    context%symbols(index)%address
                call set_empty(error_msg)
                return
            end if
            error_msg = 'duplicate allocatable declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)

        if (.not. emit_alloca_bytes(context%session, &
                i64_immediate(context%session, &
                    int(ALLOC_DESCRIPTOR_BYTES, c_int64_t)), descriptor, &
                error_msg)) return
        ! Zero the whole descriptor before installing the header: an
        ! unallocated allocatable must read as null base, no flags, and zero
        ! extents, never as whatever the stack slot happened to hold.
        zero = i64_immediate(context%session, 0_c_int64_t)
        do k = 0, ALLOC_DESCRIPTOR_BYTES/8 - 1
            if (.not. emit_i64_store_at(context%session, zero, descriptor, &
                    int(k*8, c_int64_t), error_msg)) return
        end do
        if (rank >= 1) then
            call emit_alloc_desc_header(context, descriptor, value_kind, rank, &
                                        error_msg, element_bytes)
            if (len_trim(error_msg) > 0) return
        end if

        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = value_kind
        context%symbols(index)%is_allocatable = .true.
        context%symbols(index)%is_array = rank > 0
        context%symbols(index)%array_rank = rank
        if (rank >= 1) then
            context%symbols(index)%array_lower_bound = 1
            context%symbols(index)%array_dim_lowers(1) = 1
        end if
        context%symbols(index)%allocatable_descriptor_address = descriptor
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine declare_allocatable

    subroutine lower_allocated(arena, arg_indices, context, value, error_msg)
        ! allocated(a): true when a's data pointer is non-null. Works for a
        ! rank-1/2 allocatable array (data ptr in allocatable_descriptor_address
        ! offset 0) and a deferred-length character allocatable (data ptr in
        ! deferred_data).
        type(ast_arena_t), intent(in) :: arena
        integer, allocatable, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        type(lr_operand_desc_t) :: data_ptr
        integer :: symbol_index
        logical :: handled
        integer :: actual_index

        if (.not. allocated(arg_indices)) then
            error_msg = 'allocated requires exactly one argument'
            return
        end if
        if (size(arg_indices) /= 1) then
            error_msg = 'allocated requires exactly one argument'
            return
        end if
        call unwrap_allocated_keyword_argument(arena, arg_indices(1), actual_index, &
                                               error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_allocated_scalar_component(arena, actual_index, context, &
                                              value, handled, error_msg)
        if (len_trim(error_msg) > 0) return
        if (handled) return
        if (.not. is_identifier(arena, actual_index)) then
            error_msg = 'allocated argument must be an allocatable variable'
            return
        end if
        call identifier_name(arena, actual_index, name, error_msg)
        if (len_trim(error_msg) > 0) return

        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) then
            error_msg = 'allocated argument was not declared: '//trim(name)
            return
        end if
        if (context%symbols(symbol_index)%is_deferred_character) then
            if (.not. emit_ptr_load(context%session, &
                    context%symbols(symbol_index)%deferred_data, data_ptr, &
                    error_msg)) return
        else if (context%symbols(symbol_index)%is_allocatable .and. &
                 context%symbols(symbol_index)%array_rank == 0 .and. &
                 context%symbols(symbol_index)%is_polymorphic .and. &
                 context%symbols(symbol_index)%has_dynamic_type_address) then
            ! A class allocatable keeps its data pointer in its descriptor,
            ! which a callee may have allocated or deallocated.
            if (.not. emit_ptr_load(context%session, &
                    context%symbols(symbol_index)%class_descriptor_address, &
                    data_ptr, error_msg)) return
        else if (context%symbols(symbol_index)%is_allocatable .and. &
                 context%symbols(symbol_index)%array_rank == 0) then
            ! A scalar allocatable folds its straight-line association state,
            ! mirroring associated()'s compile-time limitation.
            if (context%symbols(symbol_index)%has_address) then
                value = i32_immediate(context%session, 1_c_int64_t)
            else
                value = i32_immediate(context%session, 0_c_int64_t)
            end if
            call set_empty(error_msg)
            return
        else if (context%symbols(symbol_index)%is_allocatable) then
            if (.not. emit_ptr_load(context%session, &
                    context%symbols(symbol_index)%allocatable_descriptor_address, &
                    data_ptr, error_msg)) return
        else
            error_msg = 'allocated argument is not an allocatable variable: '// &
                        trim(name)
            return
        end if
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, data_ptr, &
                null_ptr_operand(context), value, error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_allocated

    subroutine unwrap_allocated_keyword_argument(arena, arg_index, actual_index, &
                                                  error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_index
        integer, intent(out) :: actual_index
        character(len=:), allocatable, intent(out) :: error_msg

        actual_index = arg_index
        call set_empty(error_msg)
        if (.not. node_exists(arena, arg_index)) return
        select type (arg => arena%entries(arg_index)%node)
        type is (assignment_node)
            ! Function-reference actuals use this assignment shape without
            ! setting is_keyword_argument; an assignment cannot be a normal
            ! expression in an intrinsic actual-argument slot.
            actual_index = arg%value_index
        end select
    end subroutine unwrap_allocated_keyword_argument

    subroutine lower_allocated_scalar_component(arena, arg_index, context, value, &
                                                handled, error_msg)
        ! allocated(x%c) for a scalar allocatable component: true when its inline
        ! data pointer is non-null. Leaves handled .false. for any other argument.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: slot_address, data_ptr

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, arg_index)) return
        select type (arg => arena%entries(arg_index)%node)
        type is (component_access_node)
            if (.not. component_access_is_allocatable(arena, arg, context) .and. &
                .not. component_access_is_alloc_array(arena, arg, context)) return
            call lower_derived_component_address(arena, arg, context, &
                slot_address, error_msg, 'allocated component argument')
            if (len_trim(error_msg) > 0) return
            if (.not. emit_ptr_load(context%session, slot_address, data_ptr, &
                                    error_msg)) return
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, data_ptr, &
                    null_ptr_operand(context), value, error_msg)) return
            handled = .true.
        end select
    end subroutine lower_allocated_scalar_component

    subroutine lower_deallocate_scalar_component(arena, target_index, context, &
                                                 handled, error_msg)
        ! deallocate(x%c) for a scalar allocatable component: free the current
        ! data slot and null the inline descriptor. Leaves handled .false. for
        ! any other target.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: target_index
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: slot_address, data_ptr

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, target_index)) return
        select type (target => arena%entries(target_index)%node)
        type is (component_access_node)
            block
                logical :: is_alloc_array
                is_alloc_array = component_access_is_alloc_array(arena, target, &
                                                                context)
                if (.not. component_access_is_allocatable(arena, target, context) &
                    .and. .not. is_alloc_array) return
                call lower_derived_component_address(arena, target, context, &
                    slot_address, error_msg, 'deallocate component target')
                if (len_trim(error_msg) > 0) return
                if (.not. emit_ptr_load(context%session, slot_address, data_ptr, &
                                        error_msg)) return
                if (.not. emit_free(context%session, data_ptr, error_msg)) return
                if (.not. emit_ptr_store(context%session, null_ptr_operand(context), &
                                         slot_address, error_msg)) return
                if (is_alloc_array .or. &
                    component_access_is_alloc_char(arena, target, context)) then
                    ! Both an array descriptor and a deferred-length character
                    ! descriptor carry an i64 extent/length at +8; zero it so
                    ! the component reads as empty and unallocated (#402).
                    if (.not. emit_i64_store_at(context%session, &
                            i64_immediate(context%session, 0_c_int64_t), &
                            slot_address, 8_c_int64_t, error_msg)) return
                    if (is_alloc_array) then
                        block
                            integer :: base_type, comp_index
                            base_type = component_base_type_index(arena, &
                                target%base_expr_index, context)
                            comp_index = 0
                            if (base_type > 0) comp_index = find_derived_component( &
                                context, base_type, target%component_name)
                            if (component_alloc_rank_at(context, base_type, &
                                    comp_index) >= 2) then
                                if (.not. emit_i64_store_at(context%session, &
                                        i64_immediate(context%session, 0_c_int64_t), &
                                        slot_address, 16_c_int64_t, error_msg)) return
                            end if
                            if (component_alloc_rank_at(context, base_type, &
                                    comp_index) == 3) then
                                if (.not. emit_i64_store_at(context%session, &
                                        i64_immediate(context%session, 0_c_int64_t), &
                                        slot_address, 24_c_int64_t, error_msg)) return
                            end if
                            if (component_alloc_rank_at(context, base_type, &
                                    comp_index) == 4) then
                                if (.not. emit_i64_store_at(context%session, &
                                        i64_immediate(context%session, 0_c_int64_t), &
                                        slot_address, 32_c_int64_t, error_msg)) return
                            end if
                        end block
                    end if
                end if
                handled = .true.
            end block
        end select
    end subroutine lower_deallocate_scalar_component



    integer function parse_unsigned_integer_text(text, io_stat) result(value)
        ! Self-host-safe digit parser: decimal text to integer without an
        ! internal READ. io_stat 0 on success, 1 on empty or stray character.
        character(len=*), intent(in) :: text
        integer, intent(out) :: io_stat
        integer :: i, digit
        value = 0
        io_stat = 1
        if (len(text) == 0) return
        do i = 1, len(text)
            digit = index('0123456789', text(i:i)) - 1
            if (digit < 0) then
                io_stat = 1
                return
            end if
            value = value*10 + digit
        end do
        io_stat = 0
    end function parse_unsigned_integer_text


    subroutine lower_character_allocatable_constructor(arena, ctor, &
                                                       symbol_index, context, &
                                                       error_msg)
        ! c = [lit1, lit2, ...] for a rank-1 allocatable CHARACTER target:
        ! fold every element to literal text, take the element width as the
        ! declared length when fixed, else the widest literal (deferred
        ! arrays adopt the constructor's width), allocate the pointer-slot
        ! block, and store one padded literal per slot. Non-literal elements
        ! keep the named refusal; partial stores are never emitted.
        use, intrinsic :: iso_c_binding, only: c_int64_t
        type(ast_arena_t), intent(in) :: arena
        type(array_literal_node), intent(in) :: ctor
        integer, intent(in) :: symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: folded_text, element_text
        character(len=64) :: string_name
        type(lr_operand_desc_t) :: descriptor, data_ptr, slot_addr, string_ptr
        type(lr_operand_desc_t) :: extents_i64(1)
        integer, allocatable :: flat(:)
        character(len=256), allocatable :: texts(:)
        logical :: ok
        integer :: i, n, clen

        call set_empty(error_msg)
        if (.not. allocated(ctor%element_indices)) then
            error_msg = 'character array constructor has no elements'
            return
        end if
        if (context%symbols(symbol_index)%array_rank /= 1) then
            call unsupported_feature_error('array constructor assignment', 0, 0, &
                'character constructor assignment supports rank-1 targets only', &
                error_msg)
            return
        end if
        allocate (flat(0))
        call flatten_constructor_elements(arena, ctor%element_indices, flat, &
                                           error_msg)
        if (len_trim(error_msg) > 0) then
            call unsupported_feature_error('array constructor assignment', &
                ctor%line, ctor%column, trim(error_msg), error_msg)
            return
        end if
        n = size(flat)
        if (n <= 0) then
            error_msg = 'character array constructor has no elements'
            return
        end if
        allocate (texts(n))
        clen = 0
        do i = 1, n
            call concat_character_literals(arena, flat(i), folded_text, ok)
            if (.not. ok) then
                call unsupported_feature_error('array constructor assignment', &
                    ctor%line, ctor%column, 'character allocatable constructor '// &
                    'supports literal elements only', error_msg)
                return
            end if
            texts(i) = folded_text
            ! Standard Fortran demands uniform element widths in a
            ! constructor; gfortran rejects mixed widths at the constructor,
            ! so refuse rather than silently padding to the widest.
            if (clen == 0) then
                clen = len(folded_text)
            else if (len(folded_text) /= clen) then
                call unsupported_feature_error('array constructor assignment', &
                    ctor%line, ctor%column, 'different CHARACTER lengths in '// &
                    'array constructor', error_msg)
                return
            end if
        end do
        if (context%symbols(symbol_index)%character_length > 0 .and. &
            clen /= context%symbols(symbol_index)%character_length) then
            call unsupported_feature_error('array constructor assignment', &
                ctor%line, ctor%column, 'constructor width does not match '// &
                'the declared length of: '// &
                trim(context%symbols(symbol_index)%name), error_msg)
            return
        end if

        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_malloc(context%session, &
                i64_immediate(context%session, &
                    int(n, c_int64_t)* &
                    int(allocatable_elem_size(VALUE_CHARACTER), c_int64_t)), &
                data_ptr, error_msg)) return
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, &
                                  error_msg)) return
        extents_i64(1) = i64_immediate(context%session, int(n, c_int64_t))
        call emit_alloc_desc_allocate_shape(context, descriptor, &
            VALUE_CHARACTER, 1, extents_i64, error_msg)
        if (len_trim(error_msg) > 0) then
            call unsupported_feature_error('array constructor assignment', &
                ctor%line, ctor%column, trim(error_msg), error_msg)
            return
        end if

        do i = 1, n
            element_text = texts(i)
            call normalize_character_literal(element_text, clen)
            context%string_literal_count = context%string_literal_count + 1
            string_name = ffc_unit_global_name( &
                context, 'char.', context%string_literal_count)
            call materialize_liric_string(context%session, trim(string_name), &
                                           element_text, string_ptr, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_ptr_offset(context%session, data_ptr, &
                    int(i - 1, c_int64_t)* &
                    int(allocatable_elem_size(VALUE_CHARACTER), c_int64_t), &
                    slot_addr, error_msg)) return
            if (.not. emit_ptr_store(context%session, string_ptr, slot_addr, &
                                      error_msg)) return
        end do
        context%symbols(symbol_index)%character_length = clen
        context%symbols(symbol_index)%allocatable_static_size = n
        call set_empty(error_msg)
    end subroutine lower_character_allocatable_constructor

end submodule allocatable
