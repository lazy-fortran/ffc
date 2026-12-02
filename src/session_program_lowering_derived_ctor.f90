submodule (session_program_lowering_impl) derived_ctor
    !! `derived_ctor` procedures, moved out of `session_program_lowering_derived_ctor.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

contains

    subroutine lower_derived_whole_assignment(arena, value_index, context, &
                                              symbol_index, handled, error_msg)
        ! Whole-derived scalar assignment: a structure constructor RHS
        ! (y = t(...)) or a plain derived variable copy (y = x). Sets handled
        ! only when the form is lowered; otherwise the caller reports the
        ! existing unsupported-assignment diagnostic.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: type_index, src_index
        character(len=:), allocatable :: id_name, id_err

        handled = .false.
        call set_empty(error_msg)
        type_index = context%symbols(symbol_index)%derived_type_index
        if (type_index <= 0) return
        if (context%symbols(symbol_index)%is_array) return
        if (.not. node_exists(arena, value_index)) return

        if (is_derived_constructor_call(arena, value_index, context, &
                                        type_index)) then
            if (constructor_uses_user_routine(context, &
                    context%derived_types(type_index)%name)) return
            ! y = t() re-applies the type's default initialisation, covering
            ! types with nested components the argument path cannot construct.
            if (constructor_call_is_argumentless(arena, value_index)) then
                call store_type_default_slots(context, symbol_index, &
                    total_component_slots(context, type_index), type_index, 0, &
                    error_msg)
                if (len_trim(error_msg) == 0) handled = .true.
                return
            end if
            call lower_derived_constructor_assignment(arena, value_index, &
                context, symbol_index, type_index, handled, error_msg)
            return
        end if

        if (is_identifier(arena, value_index)) then
            call get_identifier_name(arena, value_index, id_name, id_err)
            if (len_trim(id_err) > 0) return
            src_index = find_symbol_compat(context, id_name)
            if (src_index <= 0) return
            if (.not. context%symbols(src_index)%is_derived) return
            if (context%symbols(src_index)%is_array) return
            if (context%symbols(src_index)%derived_type_index /= type_index) return
            call lower_derived_scalar_copy(context, symbol_index, src_index, &
                                           error_msg)
            if (len_trim(error_msg) == 0) handled = .true.
            return
        end if

        if (derived_designator_type(arena, value_index, context) == type_index) &
            then
            call copy_derived_designator(arena, value_index, &
                context%symbols(symbol_index)%element_address, type_index, &
                context, error_msg)
            handled = len_trim(error_msg) == 0
        end if
    end subroutine lower_derived_whole_assignment

    integer function derived_designator_type(arena, node_index, context) &
            result(type_index)
        ! Type of a scalar derived subobject designator: a derived component
        ! (also a parent component), an element of a derived array or of a
        ! derived array component. 0 for anything else.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: symbol_index

        type_index = 0
        if (.not. node_exists(arena, node_index)) return
        select type (node => arena%entries(node_index)%node)
        type is (component_access_node)
            type_index = component_base_type_index(arena, node_index, context)
        type is (call_or_subscript_node)
            if (.not. allocated(node%arg_indices)) return
            if (node%base_expr_index > 0) then
                type_index = component_base_type_index(arena, node_index, context)
                return
            end if
            if (.not. allocated(node%name)) return
            symbol_index = find_symbol_compat(context, node%name)
            if (symbol_index <= 0) return
            if (.not. context%symbols(symbol_index)%is_derived) return
            if (.not. context%symbols(symbol_index)%is_array) return
            type_index = context%symbols(symbol_index)%derived_type_index
        end select
    end function derived_designator_type

    subroutine copy_derived_designator(arena, source_index, dest_address, &
                                       type_index, context, error_msg)
        ! Intrinsic assignment of the derived value designated by source_index
        ! to the instance at dest_address: allocatable components of the
        ! destination are released and those of the source are copied deeply.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: source_index
        type(lr_operand_desc_t), intent(in) :: dest_address
        integer, intent(in) :: type_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: source_address
        integer :: source_type

        call derived_instance_addr(arena, source_index, context, source_address, &
                                   source_type, error_msg)
        if (len_trim(error_msg) > 0) return
        call copy_derived_instance(context, dest_address, source_address, &
                                   type_index, error_msg)
    end subroutine copy_derived_designator

    subroutine copy_derived_instance(context, dest_address, source_address, &
                                     type_index, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: dest_address, source_address
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg

        call release_derived_array_element_components(context, dest_address, &
            type_index, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_memcpy(context%session, dest_address, source_address, &
                i64_immediate(context%session, &
                    int(total_component_slots(context, type_index), &
                        c_int64_t) * 4_c_int64_t), error_msg)) return
        call deep_copy_derived_array_element_components(context, dest_address, &
            source_address, type_index, error_msg)
    end subroutine copy_derived_instance

    subroutine lower_derived_subobject_assignment(arena, target_index, &
                                                  value_index, type_index, &
                                                  context, error_msg)
        ! Assignment to a derived component or element, x%c = expr. The value
        ! is evaluated (into a temporary when it has no variable of its own)
        ! before the destination is defined.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: target_index, value_index, type_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: source_address, dest_address
        integer :: value_type, temp_index, dest_type
        logical :: handled

        value_type = derived_value_type(arena, value_index, context)
        if (value_type > 0) then
            if (value_type /= type_index) then
                error_msg = 'derived assignment value has another type than '// &
                    'the variable'
                return
            end if
            call define_derived_temporary(context, value_type, temp_index, &
                                          error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_derived_value_into(arena, value_index, context, &
                                          temp_index, handled, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. handled) then
                error_msg = 'derived assignment value cannot be evaluated'
                return
            end if
            source_address = context%symbols(temp_index)%element_address
        else
            call derived_instance_addr(arena, value_index, context, &
                                       source_address, value_type, error_msg)
            if (len_trim(error_msg) > 0) return
            if (value_type /= type_index) then
                error_msg = 'derived assignment value has another type than '// &
                    'the variable'
                return
            end if
        end if
        call derived_instance_addr(arena, target_index, context, dest_address, &
                                   dest_type, error_msg)
        if (len_trim(error_msg) > 0) return
        call copy_derived_instance(context, dest_address, source_address, &
                                   type_index, error_msg)
    end subroutine lower_derived_subobject_assignment

    recursive subroutine lower_derived_value_into(arena, value_index, context, &
                                                  symbol_index, handled, &
                                                  error_msg)
        ! Store a scalar derived value into the storage of symbol_index.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg

        call lower_derived_operator_assignment(arena, value_index, &
            symbol_index, context, handled, error_msg)
        if (handled .or. len_trim(error_msg) > 0) return
        if (is_derived_result_call(arena, value_index, context)) then
            call lower_derived_result_call(arena, value_index, symbol_index, &
                context, error_msg)
            handled = len_trim(error_msg) == 0
            return
        end if
        call lower_derived_whole_assignment(arena, value_index, context, &
            symbol_index, handled, error_msg)
    end subroutine lower_derived_value_into

    subroutine define_derived_temporary(context, type_index, symbol_index, &
                                        error_msg)
        ! Storage for a derived value that has no variable of its own. The
        ! name cannot be spelled in Fortran, so it never meets a user name.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: type_index
        integer, intent(out) :: symbol_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: slot_count
        character(len=16) :: suffix

        call grow_symbols(context)
        symbol_index = context%symbol_count + 1
        write (suffix, '(I0)') symbol_index
        slot_count = total_component_slots(context, type_index)
        context%symbols(symbol_index)%name = '.tmp'//trim(suffix)
        context%symbols(symbol_index)%value_kind = VALUE_DERIVED
        context%symbols(symbol_index)%is_derived = .true.
        context%symbols(symbol_index)%derived_type_index = type_index
        context%symbols(symbol_index)%array_size = slot_count
        if (.not. emit_i32_array_alloca(context%session, slot_count, &
                context%symbols(symbol_index)%element_address, error_msg)) return
        context%symbol_count = symbol_index
        call init_derived_component_defaults(context, symbol_index, type_index, &
                                             error_msg)
    end subroutine define_derived_temporary

    recursive integer function derived_value_type(arena, node_index, context) &
            result(type_index)
        ! Type of a scalar derived value without storage of its own: a
        ! structure constructor, a derived function result or a defined
        ! operation with a derived result. 0 for anything else.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: slot

        type_index = 0
        if (.not. node_exists(arena, node_index)) return
        if (is_identifier(arena, node_index)) return
        if (is_binary_op(arena, node_index)) then
            if (.not. overloaded_operator_slot(arena, node_index, context, slot)) &
                return
            if (operator_return_kind(context, slot) /= VALUE_DERIVED) return
            type_index = function_result_derived_type(context, &
                operator_specific_name(context, slot))
            return
        end if
        select type (node => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(node%name) .or. node%base_expr_index /= 0) return
            if (is_derived_result_call(arena, node_index, context)) then
                type_index = function_result_derived_type(context, node%name)
                return
            end if
            type_index = operand_derived_type(arena, node_index, context)
        end select
    end function derived_value_type

    integer function function_result_derived_type(context, name) &
            result(type_index)
        type(lowering_context_t), intent(in) :: context
        character(len=*), intent(in) :: name
        integer :: fn_index, node_index
        type(function_def_node), pointer :: fn_node

        type_index = 0
        fn_index = find_function_index(context, name)
        if (fn_index <= 0) return
        node_index = context%function_node_indices(fn_index)
        if (node_index <= 0) return
        if (.not. node_exists(context%arena, node_index)) return
        fn_node => get_node_as_function_def(context%arena, node_index)
        if (.not. associated(fn_node)) return
        type_index = result_var_derived_type(fn_node, context)
    end function function_result_derived_type

    subroutine lower_derived_array_whole_assignment(arena, node, context, &
                                                    symbol_index, handled, &
                                                    error_msg)
        ! Scalar expansion for a derived allocatable array (a = scalar).  The
        ! array's element extent is runtime descriptor state, so copy one flat
        ! derived instance per element through a counted LIRIC loop.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: source_name, id_error
        integer :: source_index, type_index, slots
        integer(c_int64_t) :: element_bytes
        type(lr_operand_desc_t) :: extent64, extent, descriptor, data_ptr
        type(lr_operand_desc_t) :: source_ptr, entry_index, header_index
        type(lr_operand_desc_t) :: backedge_index, next_index, condition
        type(lr_operand_desc_t) :: index64, byte_offset, destination_ptr
        integer(c_int32_t) :: entry_block, header_block, body_block
        integer(c_int32_t) :: latch_block, exit_block, index_vreg

        handled = .false.
        call set_empty(error_msg)
        if (context%symbols(symbol_index)%array_rank /= 1) return
        if (.not. node_exists(arena, node%value_index)) return
        if (.not. is_identifier(arena, node%value_index)) return
        call get_identifier_name(arena, node%value_index, source_name, id_error)
        if (len_trim(id_error) > 0) return
        source_index = find_symbol_compat(context, source_name)
        if (source_index <= 0) return
        if (.not. context%symbols(source_index)%is_derived) return
        type_index = context%symbols(symbol_index)%derived_type_index
        if (type_index <= 0 .or. context%symbols(source_index)%derived_type_index &
            /= type_index) return

        if (context%symbols(source_index)%is_array) then
            if (context%symbols(source_index)%is_allocatable) then
                call lower_derived_alloc_array_copy(arena, node, context, &
                    symbol_index, source_index, handled, error_msg)
            end if
            return
        end if

        slots = total_component_slots(context, type_index)
        if (slots <= 0) return
        element_bytes = int(slots, c_int64_t) * 4_c_int64_t
        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, descriptor, data_ptr, error_msg)) &
            return
        call emit_alloc_desc_load_extent(context, descriptor, 1, extent64, &
                                         error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i64_to_i32(context%session, extent64, extent, &
                                       error_msg)) return
        source_ptr = context%symbols(source_index)%element_address

        entry_index = i32_immediate(context%session, 0_c_int64_t)
        entry_block = context%current_block_id
        header_block = create_liric_block(context%session)
        body_block = create_liric_block(context%session)
        latch_block = create_liric_block(context%session)
        exit_block = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. set_liric_block(context%session, header_block, error_msg)) return
        context%current_block_id = header_block
        context%current_block_terminated = .false.
        index_vreg = reserve_i32_vreg(context%session)
        if (index_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve a derived array copy index'
            return
        end if
        backedge_index = i32_vreg(context%session, index_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_index, entry_block, &
                backedge_index, latch_block, header_index, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_index, &
                extent, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                exit_block, error_msg)) return

        if (.not. set_liric_block(context%session, body_block, error_msg)) return
        context%current_block_id = body_block
        context%current_block_terminated = .false.
        if (.not. emit_liric_i32_to_i64(context%session, header_index, index64, &
                                        error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, index64, &
                i64_immediate(context%session, element_bytes), byte_offset, &
                error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                                      destination_ptr, error_msg)) return
        call release_derived_array_element_components(context, destination_ptr, &
            type_index, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_memcpy(context%session, destination_ptr, source_ptr, &
                i64_immediate(context%session, element_bytes), error_msg)) return
        call deep_copy_derived_array_element_components(context, destination_ptr, &
            source_ptr, type_index, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_br(context%session, latch_block, error_msg)) return

        if (.not. set_liric_block(context%session, latch_block, error_msg)) return
        context%current_block_id = latch_block
        context%current_block_terminated = .false.
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_index, &
                i32_immediate(context%session, 1_c_int64_t), index_vreg, &
                next_index, error_msg)) return
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. set_liric_block(context%session, exit_block, error_msg)) return
        context%current_block_id = exit_block
        context%current_block_terminated = .false.
        handled = .true.
        call set_empty(error_msg)
    end subroutine lower_derived_array_whole_assignment

    subroutine lower_derived_alloc_array_copy(arena, node, context, target_index, &
                                               source_index, handled, error_msg)
        ! Copy one rank-1 allocatable derived array into another.  The target
        ! receives the source descriptor shape and a fresh data block; each
        ! element is copied by value and allocatable components are re-owned by
        ! deep_copy_derived_array_element_components.  This is deliberately a
        ! descriptor-level path rather than a fixed-size array expression so a
        ! runtime source extent does not become a compiler-time assumption.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: target_index, source_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: source_desc, target_desc
        type(lr_operand_desc_t) :: source_data, old_target_data, target_data
        type(lr_operand_desc_t) :: extent64, lower64, extent32
        type(lr_operand_desc_t) :: shape_extents(1), shape_lowers(1)
        type(lr_operand_desc_t) :: element_bytes, index64, byte_offset
        type(lr_operand_desc_t) :: source_element, target_element
        type(lr_operand_desc_t) :: entry_index, header_index, next_index
        type(lr_operand_desc_t) :: condition
        integer(c_int32_t) :: entry_block, header_block, body_block
        integer(c_int32_t) :: latch_block, exit_block, index_vreg
        integer :: type_index, slots
        logical :: has_alloc_component

        handled = .false.
        call set_empty(error_msg)
        if (context%symbols(target_index)%array_rank /= 1 .or. &
            context%symbols(source_index)%array_rank /= 1) return
        if (.not. context%symbols(target_index)%is_allocatable .or. &
            .not. context%symbols(source_index)%is_allocatable) return
        if (target_index == source_index) then
            ! Intrinsic self-assignment is a no-op, including the descriptor.
            handled = .true.
            return
        end if
        type_index = context%symbols(target_index)%derived_type_index
        if (type_index <= 0) return
        slots = total_component_slots(context, type_index)
        if (slots <= 0) return

        source_desc = context%symbols(source_index)% &
            allocatable_descriptor_address
        target_desc = context%symbols(target_index)% &
            allocatable_descriptor_address
        if (.not. emit_ptr_load(context%session, source_desc, source_data, &
                                error_msg)) return
        if (.not. emit_i64_load_at(context%session, source_desc, &
                alloc_desc_dim_offset(1, int(ARRAY_DIMENSION_EXTENT_OFFSET, &
                c_int64_t)), extent64, error_msg)) return
        if (.not. emit_i64_load_at(context%session, source_desc, &
                alloc_desc_dim_offset(1, int(ARRAY_DIMENSION_LOWER_OFFSET, &
                c_int64_t)), lower64, error_msg)) return

        ! Assignment to an allocated target first releases its old outer block.
        ! A fresh zeroed block means allocatable component descriptors are null
        ! before the per-element copy re-owns any source component storage.
        if (.not. emit_ptr_load(context%session, target_desc, old_target_data, &
                                error_msg)) return
        if (.not. emit_free(context%session, old_target_data, error_msg)) return
        element_bytes = i64_immediate(context%session, &
            int(slots, c_int64_t) * 4_c_int64_t)
        has_alloc_component = .false.
        block
            integer :: c
            do c = 1, context%derived_types(type_index)%component_count
                if (component_is_allocatable(context, type_index, c) .or. &
                    component_is_alloc_array(context, type_index, c)) then
                    has_alloc_component = .true.
                    exit
                end if
            end do
        end block
        if (has_alloc_component) then
            if (.not. emit_calloc(context%session, extent64, element_bytes, &
                                  target_data, error_msg)) return
        else
            if (.not. emit_malloc(context%session, extent64, target_data, &
                                  error_msg, elem_size=element_bytes)) return
        end if
        if (.not. emit_ptr_store(context%session, target_data, target_desc, &
                                 error_msg)) return
        context%symbols(target_index)%element_address = target_data
        shape_extents(1) = extent64
        shape_lowers(1) = lower64
        call emit_alloc_desc_allocate_shape(context, target_desc, VALUE_DERIVED, 1, &
            shape_extents, error_msg, lowers_i64=shape_lowers, &
            element_bytes=int(slots, c_int64_t) * 4_c_int64_t)
        if (len_trim(error_msg) > 0) return

        if (.not. emit_liric_i64_to_i32(context%session, extent64, extent32, &
                                        error_msg)) return
        entry_index = i32_immediate(context%session, 0_c_int64_t)
        entry_block = context%current_block_id
        header_block = create_liric_block(context%session)
        body_block = create_liric_block(context%session)
        latch_block = create_liric_block(context%session)
        exit_block = create_liric_block(context%session)
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. set_liric_block(context%session, header_block, error_msg)) return
        context%current_block_id = header_block
        context%current_block_terminated = .false.
        index_vreg = reserve_i32_vreg(context%session)
        if (index_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve a derived array copy index'
            return
        end if
        index64 = i32_vreg(context%session, index_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_index, entry_block, &
                index64, latch_block, header_index, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_index, &
                extent32, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                                    exit_block, error_msg)) return

        if (.not. set_liric_block(context%session, body_block, error_msg)) return
        context%current_block_id = body_block
        context%current_block_terminated = .false.
        if (.not. emit_liric_i32_to_i64(context%session, header_index, index64, &
                                        error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, index64, &
                element_bytes, byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, source_data, byte_offset, &
                                      source_element, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, target_data, byte_offset, &
                                      target_element, error_msg)) return
        if (.not. emit_memcpy(context%session, target_element, source_element, &
                              element_bytes, error_msg)) return
        call deep_copy_derived_array_element_components(context, target_element, &
            source_element, type_index, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_br(context%session, latch_block, error_msg)) return

        if (.not. set_liric_block(context%session, latch_block, error_msg)) return
        context%current_block_id = latch_block
        context%current_block_terminated = .false.
        if (.not. emit_i32_binary_into(context%session, LR_OP_ADD, header_index, &
                i32_immediate(context%session, 1_c_int64_t), index_vreg, &
                next_index, error_msg)) return
        if (.not. emit_liric_br(context%session, header_block, error_msg)) return

        if (.not. set_liric_block(context%session, exit_block, error_msg)) return
        context%current_block_id = exit_block
        context%current_block_terminated = .false.
        handled = .true.
        call set_empty(error_msg)
    end subroutine lower_derived_alloc_array_copy

    subroutine release_derived_array_element_components(context, element_address, &
                                                        type_index, error_msg)
        ! Release allocatable component data in one destination element before
        ! its inline descriptors are overwritten by intrinsic assignment.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: element_address
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr
        integer :: c, slot

        call set_empty(error_msg)
        do c = 1, context%derived_types(type_index)%component_count
            if (.not. component_is_allocatable(context, type_index, c) .and. &
                .not. component_is_alloc_array(context, type_index, c)) cycle
            slot = component_start_slot(context, type_index, c)
            if (.not. emit_ptr_offset(context%session, element_address, &
                    int(slot * 4, c_int64_t), descriptor, error_msg)) return
            if (.not. emit_ptr_load(context%session, descriptor, data_ptr, &
                                    error_msg)) return
            if (.not. emit_free(context%session, data_ptr, error_msg)) return
        end do
    end subroutine release_derived_array_element_components

    subroutine deep_copy_derived_array_element_components(context, dest_address, &
                                                          source_address, type_index, &
                                                          error_msg)
        ! Re-own allocatable component data after the flat slot copy. The
        ! descriptor layout is shared with allocatable arrays: pointer at byte
        ! zero and extent at byte eight. A null source remains unallocated.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: dest_address, source_address
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: source_desc, dest_desc, source_data, new_data
        type(lr_operand_desc_t) :: extent, bytes, condition
        integer(c_int32_t) :: copy_block, merge_block
        integer :: c, slot, elem_bytes, inner_bytes

        call set_empty(error_msg)
        do c = 1, context%derived_types(type_index)%component_count
            if (.not. component_is_allocatable(context, type_index, c) .and. &
                .not. component_is_alloc_array(context, type_index, c)) cycle
            if (component_is_alloc_char(context, type_index, c)) cycle
            slot = component_start_slot(context, type_index, c)
            if (.not. emit_ptr_offset(context%session, source_address, &
                    int(slot * 4, c_int64_t), source_desc, error_msg)) return
            if (.not. emit_ptr_offset(context%session, dest_address, &
                    int(slot * 4, c_int64_t), dest_desc, error_msg)) return
            if (.not. emit_ptr_load(context%session, source_desc, source_data, &
                                    error_msg)) return
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, source_data, &
                    null_ptr_operand(context), condition, error_msg)) return
            copy_block = create_liric_block(context%session)
            merge_block = create_liric_block(context%session)
            if (.not. emit_liric_condbr(context%session, condition, copy_block, &
                                        merge_block, error_msg)) return

            if (.not. set_liric_block(context%session, copy_block, error_msg)) return
            context%current_block_id = copy_block
            context%current_block_terminated = .false.
            elem_bytes = int(allocatable_elem_size( &
                component_kind(context, type_index, c)))
            if (component_is_alloc_array(context, type_index, c)) then
                inner_bytes = alloc_derived_inner_bytes(context, type_index, c)
                if (inner_bytes > 0) elem_bytes = inner_bytes
                if (.not. emit_i64_load_at(context%session, source_desc, &
                        8_c_int64_t, extent, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, extent, &
                        i64_immediate(context%session, int(elem_bytes, c_int64_t)), &
                        bytes, error_msg)) return
            else
                bytes = i64_immediate(context%session, int(elem_bytes, c_int64_t))
            end if
            if (.not. emit_malloc(context%session, bytes, new_data, error_msg)) return
            if (.not. emit_memcpy(context%session, new_data, source_data, bytes, &
                    error_msg)) return
            if (.not. emit_ptr_store(context%session, new_data, dest_desc, &
                                    error_msg)) return
            if (component_is_alloc_array(context, type_index, c)) then
                if (.not. emit_i64_load_at(context%session, source_desc, &
                        8_c_int64_t, extent, error_msg)) return
                if (.not. emit_i64_store_at(context%session, extent, dest_desc, &
                        8_c_int64_t, error_msg)) return
            end if
            if (.not. emit_liric_br(context%session, merge_block, error_msg)) return

            if (.not. set_liric_block(context%session, merge_block, error_msg)) return
            context%current_block_id = merge_block
            context%current_block_terminated = .false.
        end do
        call set_empty(error_msg)
    end subroutine deep_copy_derived_array_element_components

    subroutine lower_derived_scalar_copy(context, dest_index, src_index, error_msg)
        ! Copy a derived scalar slot-by-slot. Raw i32 slots preserve every
        ! component kind (int, real f32/f64 spans, logical, character bytes,
        ! nested aggregates) since the layout is identical for both operands.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: dest_index, src_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: type_index, slots, s, c
        type(lr_operand_desc_t) :: src_addr, dst_addr, val

        call set_empty(error_msg)
        type_index = context%symbols(dest_index)%derived_type_index
        do c = 1, context%derived_types(type_index)%component_count
            if (component_is_alloc_array(context, type_index, c) .and. &
                component_kind(context, type_index, c) == VALUE_CHARACTER) then
                error_msg = 'copying a derived value with a character '// &
                            'allocatable array component is not supported'
                return
            end if
        end do
        slots = total_component_slots(context, type_index)
        ! The destination's own allocatable character data is released before
        ! its descriptor is overwritten, so each owned buffer is freed exactly
        ! once (#402). Self-assignment keeps its data and needs no release.
        if (dest_index /= src_index) then
            call release_derived_alloc_char_components(context, dest_index, &
                                                       type_index, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        do s = 0, slots - 1
            if (.not. emit_i32_array_element_addr(context%session, &
                    context%symbols(src_index)%array_size, &
                    context%symbols(src_index)%element_address, &
                    i32_immediate(context%session, int(s, c_int64_t)), &
                    src_addr, error_msg)) return
            if (.not. emit_i32_load(context%session, src_addr, val, error_msg)) &
                return
            if (.not. emit_i32_array_element_addr(context%session, &
                    context%symbols(dest_index)%array_size, &
                    context%symbols(dest_index)%element_address, &
                    i32_immediate(context%session, int(s, c_int64_t)), &
                    dst_addr, error_msg)) return
            if (.not. emit_i32_store(context%session, val, dst_addr, error_msg)) &
                return
        end do
        call deep_copy_alloc_components(context, dest_index, src_index, &
                                        type_index, error_msg)
        if (len_trim(error_msg) > 0) return
        call apply_nested_defined_assignments(context, &
            context%symbols(dest_index)%element_address, &
            context%symbols(src_index)%element_address, type_index, error_msg)
    end subroutine lower_derived_scalar_copy

    recursive subroutine apply_nested_defined_assignments(context, dest_base, &
                                                          src_base, type_index, &
                                                          error_msg)
        ! Intrinsic assignment of an enclosing derived value still invokes a
        ! defined assignment associated with each derived component. The flat
        ! representation is copied first; then walk nested components and call
        ! the registered assignment specific on each matching component. A
        ! component without its own defined assignment is traversed so a deeper
        ! component binding is not skipped.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: dest_base, src_base
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: dest_component, src_component
        type(lr_operand_desc_t) :: dest_element, src_element
        type(lr_operand_desc_t), allocatable :: args(:)
        integer :: c, e, nested_type, nested_slots, count
        integer :: assignment_slot
        character(len=:), allocatable :: specific

        call set_empty(error_msg)
        do c = 1, context%derived_types(type_index)%component_count
            nested_type = context%derived_types(type_index)% &
                          component_type_index(c)
            if (nested_type <= 0) cycle
            if (component_is_alloc_array(context, type_index, c)) cycle
            if (.not. emit_ptr_offset(context%session, dest_base, &
                    int(component_start_slot(context, type_index, c) * 4, &
                        c_int64_t), dest_component, error_msg)) return
            if (.not. emit_ptr_offset(context%session, src_base, &
                    int(component_start_slot(context, type_index, c) * 4, &
                        c_int64_t), src_component, error_msg)) return
            assignment_slot = find_nested_defined_assignment(context, nested_type)
            count = nested_element_count(context, type_index, c)
            nested_slots = total_component_slots(context, nested_type)
            if (assignment_slot > 0) then
                specific = operator_specific_name(context, assignment_slot)
                allocate (args(2))
                do e = 0, count - 1
                    dest_element = dest_component
                    src_element = src_component
                    if (e > 0) then
                        if (.not. emit_ptr_offset(context%session, dest_component, &
                                int(e * nested_slots * 4, c_int64_t), &
                                dest_element, error_msg)) return
                        if (.not. emit_ptr_offset(context%session, src_component, &
                                int(e * nested_slots * 4, c_int64_t), &
                                src_element, error_msg)) return
                    end if
                    args(1) = dest_element
                    args(2) = src_element
                    if (.not. emit_void_call(context%session, &
                            call_emit_name(context%arena, specific, context), &
                            args, error_msg)) return
                end do
                deallocate (args)
            else
                do e = 0, count - 1
                    dest_element = dest_component
                    src_element = src_component
                    if (e > 0) then
                        if (.not. emit_ptr_offset(context%session, dest_component, &
                                int(e * nested_slots * 4, c_int64_t), &
                                dest_element, error_msg)) return
                        if (.not. emit_ptr_offset(context%session, src_component, &
                                int(e * nested_slots * 4, c_int64_t), &
                                src_element, error_msg)) return
                    end if
                    call apply_nested_defined_assignments(context, dest_element, &
                        src_element, nested_type, error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
            end if
        end do
    end subroutine apply_nested_defined_assignments

    integer function find_nested_defined_assignment(context, type_index) &
            result(slot)
        ! Operator overloads are keyed by VALUE_DERIVED rather than by the
        ! concrete type. Select the assignment whose two dummy declarations name
        ! this component type, so an assignment for a sibling derived type is
        ! never applied to an enclosing copy.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer :: i, j, fn_index
        character(len=:), allocatable :: specific

        slot = 0
        do i = 1, context%operator_count
            if (.not. context%operators(i)%is_assignment) cycle
            if (.not. same_name(context%operators(i)%operator_name, '=')) cycle
            do j = 1, context%operators(i)%specific_count
                specific = trim(context%operators(i)%specific_names(j))
                fn_index = find_function_index(context, specific)
                if (fn_index <= 0) cycle
                if (specific_argument_derived_type(context, fn_index, 1) /= &
                        type_index) cycle
                if (specific_argument_derived_type(context, fn_index, 2) /= &
                        type_index) cycle
                slot = i * 256 + j
                return
            end do
        end do
    end function find_nested_defined_assignment

    integer function specific_argument_derived_type(context, fn_index, arg_pos) &
            result(type_index)
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: fn_index, arg_pos
        integer :: node_index, i
        integer, allocatable :: param_indices(:), body_indices(:)
        character(len=:), allocatable :: param_name, name_error, node_type
        type(function_def_node), pointer :: fn_node
        type(subroutine_def_node), pointer :: sb_node

        type_index = 0
        if (fn_index <= 0 .or. fn_index > context%function_count) return
        node_index = context%function_node_indices(fn_index)
        if (.not. node_exists(context%arena, node_index)) return
        node_type = get_node_type_at(context%arena, node_index)
        if (node_type == 'function_def_node' .or. node_type == 'function_def') then
            fn_node => get_node_as_function_def(context%arena, node_index)
            if (.not. associated(fn_node)) return
            if (.not. allocated(fn_node%param_indices)) return
            param_indices = fn_node%param_indices
            body_indices = fn_node%body_indices
        else if (node_type == 'subroutine_def_node' .or. &
                 node_type == 'subroutine_def') then
            sb_node => get_node_as_subroutine_def(context%arena, node_index)
            if (.not. associated(sb_node)) return
            if (.not. allocated(sb_node%param_indices)) return
            param_indices = sb_node%param_indices
            body_indices = sb_node%body_indices
        else
            return
        end if
        if (arg_pos < 1 .or. arg_pos > size(param_indices)) return
        call parameter_name(context%arena, param_indices(arg_pos), param_name, &
                            name_error)
        if (len_trim(name_error) > 0) return
        if (.not. allocated(body_indices)) return
        do i = 1, size(body_indices)
            if (.not. node_exists(context%arena, body_indices(i))) cycle
            select type (decl => context%arena%entries(body_indices(i))%node)
            type is (declaration_node)
                if (.not. allocated(decl%type_name)) cycle
                if (.not. declaration_names_var(decl, param_name)) cycle
                type_index = declaration_derived_type_index(context, decl)
                return
            end select
        end do
    end function specific_argument_derived_type

    subroutine deep_copy_alloc_components(context, dest_index, src_index, &
                                          type_index, error_msg)
        ! Give the destination independent ownership of every allocatable
        ! component the raw slot copy left aliasing the source: allocate fresh
        ! storage of the same byte span, copy the contents, and overwrite the
        ! destination's inline data pointer. An unallocated source component
        ! leaves the copied null pointer in place.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: dest_index, src_index, type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: c, elem_bytes, inner_bytes
        logical :: is_array_comp
        type(lr_operand_desc_t) :: char_slot

        call set_empty(error_msg)
        do c = 1, context%derived_types(type_index)%component_count
            is_array_comp = component_is_alloc_array(context, type_index, c)
            if (.not. is_array_comp .and. &
                .not. component_is_allocatable(context, type_index, c)) cycle
            if (component_is_alloc_char(context, type_index, c)) then
                ! A deferred-length character component's byte span lives in its
                ! inline descriptor, not in a fixed element size, so it re-owns
                ! its data through the character descriptor path (#402).
                call alloc_char_component_slot_address(context, dest_index, &
                    type_index, c, char_slot, error_msg)
                if (len_trim(error_msg) > 0) return
                call reown_alloc_char_component(context, char_slot, error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            end if
            elem_bytes = int(allocatable_elem_size( &
                             component_kind(context, type_index, c)))
            if (is_array_comp) then
                inner_bytes = alloc_derived_inner_bytes(context, type_index, c)
                if (inner_bytes > 0) elem_bytes = inner_bytes
            end if
            call deep_copy_one_alloc_component(context, dest_index, src_index, &
                type_index, c, is_array_comp, elem_bytes, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine deep_copy_alloc_components

    subroutine deep_copy_one_alloc_component(context, dest_index, src_index, &
            type_index, comp_index, is_array_comp, elem_bytes, error_msg)
        ! Reallocate and copy one allocatable component under a runtime null
        ! guard: when the source pointer is null the destination keeps the null
        ! the slot copy already stored.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: dest_index, src_index, type_index, comp_index
        logical, intent(in) :: is_array_comp
        integer, intent(in) :: elem_bytes
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: src_desc, dst_desc, src_data, new_data
        type(lr_operand_desc_t) :: extent64, bytes64, condition
        integer(c_int32_t) :: copy_block, merge_block
        integer :: slot

        slot = component_start_slot(context, type_index, comp_index)
        if (.not. emit_i32_array_element_addr(context%session, &
                context%symbols(src_index)%array_size, &
                context%symbols(src_index)%element_address, &
                i32_immediate(context%session, int(slot, c_int64_t)), &
                src_desc, error_msg)) return
        if (.not. emit_i32_array_element_addr(context%session, &
                context%symbols(dest_index)%array_size, &
                context%symbols(dest_index)%element_address, &
                i32_immediate(context%session, int(slot, c_int64_t)), &
                dst_desc, error_msg)) return
        if (.not. emit_ptr_load(context%session, src_desc, src_data, error_msg)) &
            return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, src_data, &
                null_ptr_operand(context), condition, error_msg)) return

        copy_block = create_liric_block(context%session)
        merge_block = create_liric_block(context%session)
        if (.not. emit_liric_condbr(context%session, condition, copy_block, &
                merge_block, error_msg)) return

        if (.not. set_liric_block(context%session, copy_block, error_msg)) return
        context%current_block_id = copy_block
        context%current_block_terminated = .false.
        if (is_array_comp) then
            if (.not. emit_i64_load_at(context%session, src_desc, 8_c_int64_t, &
                    extent64, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, extent64, &
                    i64_immediate(context%session, int(elem_bytes, c_int64_t)), &
                    bytes64, error_msg)) return
        else
            bytes64 = i64_immediate(context%session, int(elem_bytes, c_int64_t))
        end if
        if (.not. emit_malloc(context%session, bytes64, new_data, error_msg)) return
        if (.not. emit_memcpy(context%session, new_data, src_data, bytes64, &
                error_msg)) return
        if (.not. emit_ptr_store(context%session, new_data, dst_desc, error_msg)) &
            return
        if (.not. emit_liric_br(context%session, merge_block, error_msg)) return

        if (.not. set_liric_block(context%session, merge_block, error_msg)) return
        context%current_block_id = merge_block
        context%current_block_terminated = .false.
        call set_empty(error_msg)
    end subroutine deep_copy_one_alloc_component

    subroutine alloc_char_component_slot_address(context, symbol_index, &
                                                 type_index, comp_index, addr, &
                                                 error_msg)
        ! Address of the inline character descriptor of component comp_index in
        ! the derived scalar held by symbol_index.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, type_index, comp_index
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        if (.not. emit_i32_array_element_addr(context%session, &
                context%symbols(symbol_index)%array_size, &
                context%symbols(symbol_index)%element_address, &
                i32_immediate(context%session, &
                    int(component_start_slot(context, type_index, comp_index), &
                        c_int64_t)), addr, error_msg)) return
    end subroutine alloc_char_component_slot_address

    subroutine release_derived_alloc_char_components(context, symbol_index, &
                                                     type_index, error_msg)
        ! free() every allocatable character component of a derived scalar and
        ! clear its descriptor. free(NULL) is a no-op, so an unallocated
        ! component is handled without a branch.
        use, intrinsic :: iso_c_binding, only: c_int64_t
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, type_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr, data_ptr
        integer :: c

        call set_empty(error_msg)
        do c = 1, context%derived_types(type_index)%component_count
            if (.not. component_is_alloc_char(context, type_index, c)) cycle
            call alloc_char_component_slot_address(context, symbol_index, &
                                                   type_index, c, addr, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_ptr_load(context%session, addr, data_ptr, error_msg)) &
                return
            if (.not. emit_free(context%session, data_ptr, error_msg)) return
            if (.not. emit_ptr_store(context%session, null_ptr_operand(context), &
                                     addr, error_msg)) return
            if (.not. emit_i64_store_at(context%session, &
                    i64_immediate(context%session, 0_c_int64_t), addr, &
                    8_c_int64_t, error_msg)) return
        end do
    end subroutine release_derived_alloc_char_components

    subroutine lower_derived_constructor_assignment(arena, call_index, context, &
            symbol_index, type_index, handled, error_msg)
        ! y = t(a1, ..., an): store each provided component value into the
        ! target's slot layout; components omitted from the constructor keep
        ! their compile-time default. Only scalar integer/real/logical
        ! components are handled; any other component leaves handled false so
        ! the caller falls back to the unsupported-constructor diagnostic.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: call_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: type_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: n_comp, c
        integer, allocatable :: comp_value_index(:)

        handled = .false.
        call set_empty(error_msg)
        n_comp = context%derived_types(type_index)%component_count
        if (n_comp == 1 .and. allocated(context%derived_types(type_index)% &
                component_names)) then
            if (same_name(context%derived_types(type_index)%component_names(1), &
                          '__ffc_placeholder')) then
                ! Empty derived types use one hidden storage slot so their
                ! objects still have an address.  The slot is not a Fortran
                ! component and must not participate in constructor mapping.
                handled = .true.
                return
            end if
        end if
        if (n_comp <= 0) then
            ! An empty structure constructor is the only value that can
            ! initialise an empty derived object.  There are no component
            ! stores to emit, but the DATA value was handled successfully.
            handled = .true.
            return
        end if
        do c = 1, n_comp
            if (.not. constructor_component_storeable(context, type_index, c)) return
        end do

        call map_constructor_args(arena, call_index, context, type_index, &
                                  comp_value_index)
        if (.not. allocated(comp_value_index)) return
        do c = 1, n_comp
            if (comp_value_index(c) <= 0 .and. &
                .not. context%derived_types(type_index)%component_has_default(c)) &
                return
        end do

        do c = 1, n_comp
            if (comp_value_index(c) > 0) then
                call emit_constructor_component(arena, context, symbol_index, &
                    type_index, c, comp_value_index(c), error_msg)
            else
                call emit_constructor_default(context, symbol_index, type_index, &
                    c, error_msg)
            end if
            if (len_trim(error_msg) > 0) return
        end do
        handled = .true.
    end subroutine lower_derived_constructor_assignment

    logical function constructor_component_storeable(context, type_index, &
            comp_index)
        ! A component the structure-constructor path can store: a scalar
        ! integer, real, logical, or fixed-length character, or a nested plain
        ! derived scalar whose leaves use the same representation.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        integer :: nested_type
        integer :: nested_count

        constructor_component_storeable = .false.
        nested_type = context%derived_types(type_index)%component_type_index(comp_index)
        if (nested_type /= 0) then
            if (component_is_alloc_array(context, type_index, comp_index)) return
            if (component_is_pointer(context, type_index, comp_index)) then
                constructor_component_storeable = &
                    nested_element_count(context, type_index, comp_index) == 1
                return
            end if
            nested_count = nested_element_count(context, type_index, comp_index)
            if (nested_count /= 1) return
            constructor_component_storeable = &
                plain_constructor_type_supported(context, nested_type)
            return
        end if
        select case (component_kind(context, type_index, comp_index))
        case (VALUE_I32, VALUE_F32, VALUE_F64, VALUE_LOGICAL)
            if (context%derived_types(type_index)%component_array_size(comp_index) &
                == 1) constructor_component_storeable = .true.
        case (VALUE_CHARACTER)
            if (component_is_alloc_array(context, type_index, comp_index)) return
            if (derived_component_char_length(context, type_index, comp_index) &
                > 0) constructor_component_storeable = .true.
        end select
    end function constructor_component_storeable

    recursive logical function plain_constructor_type_supported(context, type_index) &
            result(supported)
        ! A nested constructor is only accepted when every leaf is a scalar
        ! component already supported by the direct constructor path. Arrays,
        ! allocatables, pointers, and character components with dynamic storage
        ! remain outside this issue.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer :: c, nested_type

        supported = .false.
        if (type_index <= 0 .or. type_index > context%derived_type_count) return
        if (context%derived_types(type_index)%component_count <= 0) return
        do c = 1, context%derived_types(type_index)%component_count
            if (component_is_allocatable(context, type_index, c) .or. &
                component_is_alloc_array(context, type_index, c)) return
            nested_type = context%derived_types(type_index)% &
                          component_type_index(c)
            if (nested_type /= 0) then
                if (component_is_pointer(context, type_index, c)) cycle
                if (nested_element_count(context, type_index, c) /= 1) return
                if (.not. plain_constructor_type_supported(context, nested_type)) &
                    return
            else
                select case (component_kind(context, type_index, c))
                case (VALUE_I32, VALUE_F32, VALUE_F64, VALUE_LOGICAL, &
                      VALUE_CHARACTER)
                    continue
                case default
                    return
                end select
            end if
        end do
        supported = .true.
    end function plain_constructor_type_supported

    subroutine map_constructor_args(arena, call_index, context, type_index, &
            comp_value_index)
        ! Map constructor actual arguments to component slots. Positional
        ! arguments fill components in declaration order; keyword arguments
        ! (name=value) target the named component. On any inconsistency the
        ! result stays unallocated so the caller declines the constructor.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: call_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, allocatable, intent(out) :: comp_value_index(:)
        integer :: n_comp, a, pos, ci, value_index
        logical :: is_kw
        character(len=:), allocatable :: kw_name

        n_comp = context%derived_types(type_index)%component_count
        allocate(comp_value_index(n_comp))
        comp_value_index = 0
        pos = 0
        select type (cn => arena%entries(call_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(cn%arg_indices)) return
            do a = 1, size(cn%arg_indices)
                call classify_constructor_arg(arena, cn%arg_indices(a), is_kw, &
                                              kw_name, value_index)
                if (is_kw) then
                    ci = find_derived_component(context, type_index, kw_name)
                    if (ci <= 0) then
                        deallocate(comp_value_index); return
                    end if
                else
                    pos = pos + 1
                    ci = pos
                    if (ci > n_comp) then
                        deallocate(comp_value_index); return
                    end if
                end if
                if (comp_value_index(ci) /= 0) then
                    deallocate(comp_value_index); return
                end if
                if (.not. is_safe_constructor_value(arena, value_index)) then
                    deallocate(comp_value_index); return
                end if
                comp_value_index(ci) = value_index
            end do
        class default
            deallocate(comp_value_index)
        end select
    end subroutine map_constructor_args

    subroutine classify_constructor_arg(arena, arg_index, is_kw, kw_name, &
            value_index)
        ! A constructor actual argument is either positional (value_index is
        ! the argument itself) or keyword name=value (a binary '=' whose left
        ! identifier names the component and whose right operand is the value).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_index
        logical, intent(out) :: is_kw
        character(len=:), allocatable, intent(out) :: kw_name
        integer, intent(out) :: value_index
        character(len=:), allocatable :: op, id_err
        integer :: left_index, right_index, ln, col

        is_kw = .false.
        call set_empty(kw_name)
        value_index = arg_index
        if (.not. is_binary_op(arena, arg_index)) return
        call get_binary_op_info(arena, arg_index, op, left_index, right_index, &
                                ln, col, id_err)
        if (len_trim(id_err) > 0) return
        if (op /= '=') return
        if (.not. is_identifier(arena, left_index)) return
        call get_identifier_name(arena, left_index, kw_name, id_err)
        if (len_trim(id_err) > 0) then
            call set_empty(kw_name)
            return
        end if
        is_kw = .true.
        value_index = right_index
    end subroutine classify_constructor_arg

    logical function is_safe_constructor_value(arena, node_index)
        ! A constructor value the scalar-component path can evaluate directly.
        ! Anything else (e.g. a keyword-argument wrapper the frontend keeps as a
        ! non-value node) makes the caller decline the constructor rather than
        ! risk mapping a value to the wrong component.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index

        is_safe_constructor_value = .false.
        if (.not. node_exists(arena, node_index)) return
        if (is_identifier(arena, node_index)) then
            is_safe_constructor_value = .true.
            return
        end if
        if (is_literal(arena, node_index)) then
            is_safe_constructor_value = .true.
            return
        end if
        if (is_binary_op(arena, node_index)) then
            is_safe_constructor_value = .true.
            return
        end if
        select type (n => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            is_safe_constructor_value = .true.
        type is (component_access_node)
            is_safe_constructor_value = .true.
        end select
    end function is_safe_constructor_value

    subroutine emit_constructor_component(arena, context, symbol_index, &
            type_index, comp_index, value_index, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        integer, intent(in) :: value_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr, val
        integer :: comp_kind
        integer :: dest_len
        integer :: nested_type
        type(lr_operand_desc_t) :: nested_address

        comp_kind = component_kind(context, type_index, comp_index)
        nested_type = context%derived_types(type_index)%component_type_index(comp_index)
        if (component_is_alloc_array(context, type_index, comp_index) .and. &
            comp_kind == VALUE_CHARACTER) then
            error_msg = 'character allocatable array component constructors are '// &
                        'not supported'
            return
        end if
        if (nested_type /= 0) then
            if (component_is_pointer(context, type_index, comp_index)) then
                call emit_pointer_constructor_component(arena, context, &
                    context%symbols(symbol_index)%element_address, type_index, &
                    comp_index, value_index, error_msg)
                return
            end if
            call emit_component_slot_address(context, symbol_index, type_index, &
                                             comp_index, nested_address, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_nested_constructor_value(arena, context, nested_address, &
                                               nested_type, value_index, error_msg)
            return
        end if
        call emit_component_slot_address(context, symbol_index, type_index, &
                                         comp_index, addr, error_msg)
        if (len_trim(error_msg) > 0) return
        if (comp_kind == VALUE_CHARACTER) then
            dest_len = derived_component_char_length(context, type_index, &
                                                      comp_index)
            if (dest_len <= 0) then
                error_msg = 'derived type character component constructor '// &
                            'argument has no fixed length'
                return
            end if
            call store_char_component_value(arena, value_index, addr, dest_len, &
                                            context, error_msg)
            return
        end if
        call lower_component_rhs_value(arena, value_index, comp_kind, context, &
                                       val, error_msg)
        if (len_trim(error_msg) > 0) return
        call emit_typed_component_store(context, comp_kind, val, addr, error_msg)
    end subroutine emit_constructor_component

    subroutine emit_nested_constructor_value(arena, context, base_address, &
                                             type_index, value_index, error_msg)
        ! Store a nested structure constructor into the already-addressed
        ! component span. A different derived type is rejected before any
        ! component store is emitted.
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: base_address
        integer, intent(in) :: type_index
        integer, intent(in) :: value_index
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        if (.not. is_derived_constructor_call(arena, value_index, context, &
                                              type_index)) then
            error_msg = 'incompatible derived type constructor argument for '// &
                        trim(context%derived_types(type_index)%name)
            return
        end if
        if (constructor_uses_user_routine(context, &
                context%derived_types(type_index)%name)) then
            error_msg = 'derived type constructor conflicts with a user procedure: '// &
                        trim(context%derived_types(type_index)%name)
            return
        end if
        call emit_nested_constructor_at_address(arena, value_index, context, &
                                                base_address, type_index, error_msg)
    end subroutine emit_nested_constructor_value

    subroutine emit_nested_constructor_at_address(arena, call_index, context, &
                                                  base_address, type_index, &
                                                  error_msg)
        ! Recursively map and store a plain constructor at an arbitrary byte
        ! address. This is the nested counterpart of the top-level symbol path.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: call_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: base_address
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer, allocatable :: component_values(:)
        integer :: c
        logical :: supported

        call set_empty(error_msg)
        supported = plain_constructor_type_supported(context, type_index)
        if (.not. supported) then
            error_msg = 'unsupported nested derived type constructor: '// &
                        trim(context%derived_types(type_index)%name)
            return
        end if
        call map_constructor_args(arena, call_index, context, type_index, &
                                   component_values)
        if (.not. allocated(component_values)) then
            error_msg = 'incompatible derived type constructor argument for '// &
                        trim(context%derived_types(type_index)%name)
            return
        end if
        do c = 1, context%derived_types(type_index)%component_count
            if (component_values(c) <= 0 .and. &
                .not. context%derived_types(type_index)%component_has_default(c)) then
                error_msg = 'missing component in derived type constructor: '// &
                            trim(context%derived_types(type_index)%component_names(c))
                return
            end if
        end do
        do c = 1, context%derived_types(type_index)%component_count
            if (component_values(c) > 0) then
                call emit_constructor_component_at_address(arena, context, &
                    base_address, type_index, c, component_values(c), error_msg)
            else
                call emit_constructor_default_at_address(context, base_address, &
                    type_index, c, error_msg)
            end if
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine emit_nested_constructor_at_address

    subroutine emit_constructor_component_at_address(arena, context, base_address, &
                                                     type_index, comp_index, &
                                                     value_index, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: base_address
        integer, intent(in) :: type_index, comp_index, value_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: component_address
        type(lr_operand_desc_t) :: component_value
        integer :: comp_kind, nested_type
        integer :: dest_len

        call component_address_from_base(context, base_address, type_index, &
                                         comp_index, component_address, error_msg)
        if (len_trim(error_msg) > 0) return
        nested_type = context%derived_types(type_index)%component_type_index(comp_index)
        if (nested_type /= 0) then
            if (component_is_pointer(context, type_index, comp_index)) then
                call emit_pointer_constructor_component(arena, context, &
                    base_address, type_index, comp_index, value_index, error_msg)
                return
            end if
            call emit_nested_constructor_value(arena, context, component_address, &
                                               nested_type, value_index, error_msg)
            return
        end if
        comp_kind = component_kind(context, type_index, comp_index)
        if (comp_kind == VALUE_CHARACTER) then
            if (component_is_alloc_array(context, type_index, comp_index)) then
                error_msg = 'character allocatable array component constructors are '// &
                            'not supported'
                return
            end if
            dest_len = derived_component_char_length(context, type_index, comp_index)
            if (dest_len <= 0) then
                error_msg = 'derived type character component constructor '// &
                            'argument has no fixed length'
                return
            end if
            call store_char_component_value(arena, value_index, component_address, &
                                            dest_len, context, error_msg)
            return
        end if
        call lower_component_rhs_value(arena, value_index, comp_kind, context, &
                                       component_value, error_msg)
        if (len_trim(error_msg) > 0) return
        call emit_typed_component_store(context, comp_kind, &
                                        component_value, component_address, &
                                        error_msg)
    end subroutine emit_constructor_component_at_address

    subroutine emit_pointer_constructor_component(arena, context, base_address, &
                                                  type_index, comp_index, &
                                                  value_index, error_msg)
        ! A derived pointer component in a structure constructor stores the
        ! target object's address, rather than an inline nested constructor.
        type(ast_arena_t), intent(in) :: arena
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: base_address
        integer, intent(in) :: type_index, comp_index, value_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: slot_address, target_address
        character(len=:), allocatable :: target_name, name_error
        integer :: target_symbol, target_type

        call component_address_from_base(context, base_address, type_index, &
                                          comp_index, slot_address, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. is_identifier(arena, value_index)) then
            error_msg = 'derived pointer constructor component requires a target variable'
            return
        end if
        call get_identifier_name(arena, value_index, target_name, name_error)
        if (len_trim(name_error) > 0) then
            error_msg = name_error
            return
        end if
        target_symbol = find_symbol_compat(context, target_name)
        if (target_symbol <= 0) then
            error_msg = 'pointer constructor target was not declared: '// &
                        trim(target_name)
            return
        end if
        target_type = context%derived_types(type_index)% &
            component_type_index(comp_index)
        if (.not. context%symbols(target_symbol)%is_derived .or. &
            context%symbols(target_symbol)%derived_type_index /= target_type) then
            error_msg = 'pointer constructor target derived types do not match'
            return
        end if
        if (.not. (context%symbols(target_symbol)%is_target .or. &
                   context%symbols(target_symbol)%is_pointer .or. &
                   context%symbols(target_symbol)%is_dummy_argument)) then
            error_msg = 'right of a derived pointer constructor is not a target: '// &
                        trim(target_name)
            return
        end if
        if (context%symbols(target_symbol)%has_address) then
            target_address = context%symbols(target_symbol)%element_address
        else
            target_address = null_ptr_operand(context)
        end if
        if (.not. emit_ptr_store(context%session, target_address, slot_address, &
                                 error_msg)) return
        call set_empty(error_msg)
    end subroutine emit_pointer_constructor_component

    subroutine component_address_from_base(context, base_address, type_index, &
                                           comp_index, component_address, &
                                           error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: base_address
        integer, intent(in) :: type_index, comp_index
        type(lr_operand_desc_t), intent(out) :: component_address
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: byte_offset

        byte_offset = int(component_start_slot(context, type_index, comp_index), &
                          c_int64_t) * 4_c_int64_t
        if (.not. emit_ptr_offset(context%session, base_address, byte_offset, &
                                  component_address, error_msg)) return
        call set_empty(error_msg)
    end subroutine component_address_from_base

    recursive subroutine emit_constructor_default_at_address(context, base_address, &
                                                             type_index, comp_index, &
                                                             error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: base_address
        integer, intent(in) :: type_index, comp_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: component_address, slot_address
        integer :: nested_type, w
        integer(c_int64_t), allocatable :: words(:)

        call component_address_from_base(context, base_address, type_index, &
                                         comp_index, component_address, error_msg)
        if (len_trim(error_msg) > 0) return
        nested_type = context%derived_types(type_index)%component_type_index(comp_index)
        if (nested_type /= 0) then
            call emit_nested_defaults_at_address(context, component_address, &
                                                 nested_type, error_msg)
            return
        end if
        call component_default_words(context, type_index, comp_index, words, &
                                     error_msg)
        if (len_trim(error_msg) > 0) return
        do w = 1, size(words)
            slot_address = component_address
            if (w > 1) then
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, &
                        component_address, &
                        i64_immediate(context%session, int(4*(w - 1), c_int64_t)), &
                        slot_address, error_msg)) return
            end if
            if (.not. emit_i32_store(context%session, &
                    i32_immediate(context%session, words(w)), slot_address, &
                    error_msg)) return
        end do
        call set_empty(error_msg)
    end subroutine emit_constructor_default_at_address

    recursive subroutine emit_nested_defaults_at_address(context, base_address, &
                                                         type_index, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: base_address
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: c

        call set_empty(error_msg)
        do c = 1, context%derived_types(type_index)%component_count
            if (.not. context%derived_types(type_index)% &
                    component_has_default(c)) then
                error_msg = 'missing component in nested derived type constructor: '// &
                            trim(context%derived_types(type_index)%component_names(c))
                return
            end if
            call emit_constructor_default_at_address(context, base_address, &
                                                     type_index, c, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
    end subroutine emit_nested_defaults_at_address

    subroutine emit_constructor_default(context, symbol_index, type_index, &
            comp_index, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr, slot_address
        integer(c_int64_t), allocatable :: words(:)
        integer :: w

        call emit_component_slot_address(context, symbol_index, type_index, &
                                         comp_index, addr, error_msg)
        if (len_trim(error_msg) > 0) return
        call component_default_words(context, type_index, comp_index, words, &
                                     error_msg)
        if (len_trim(error_msg) > 0) return
        do w = 1, size(words)
            slot_address = addr
            if (w > 1) then
                if (.not. emit_i64_binary(context%session, LR_OP_ADD, addr, &
                        i64_immediate(context%session, int(4*(w - 1), c_int64_t)), &
                        slot_address, error_msg)) return
            end if
            if (.not. emit_i32_store(context%session, &
                    i32_immediate(context%session, words(w)), slot_address, &
                    error_msg)) return
        end do
    end subroutine emit_constructor_default

    subroutine emit_component_slot_address(context, symbol_index, type_index, &
            comp_index, addr, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg

        call set_empty(error_msg)
        if (.not. emit_i32_array_element_addr(context%session, &
                context%symbols(symbol_index)%array_size, &
                context%symbols(symbol_index)%element_address, &
                i32_immediate(context%session, &
                    int(component_start_slot(context, type_index, comp_index), &
                        c_int64_t)), addr, error_msg)) then
            error_msg = 'constructor_component_gep: '//error_msg
        end if
    end subroutine emit_component_slot_address

    logical function constructor_uses_user_routine(context, name)
        ! True when name also denotes a user procedure (a generic interface or
        ! a contained function), so t(...) must dispatch to that routine rather
        ! than perform default structure construction.
        type(lowering_context_t), intent(in) :: context
        character(len=*), intent(in) :: name
        integer :: i

        constructor_uses_user_routine = .true.
        do i = 1, context%generic_count
            if (same_name(context%generics(i)%generic_name, name)) return
        end do
        if (contained_function_kind(context, name) /= 0) return
        constructor_uses_user_routine = .false.
    end function constructor_uses_user_routine


end submodule derived_ctor
