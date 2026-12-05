submodule (session_program_lowering_impl) derived_type_ops
    !! `derived_type_ops` procedures, moved out of `session_program_lowering_derived_type_ops.inc` so that this
    !! unit has a name, a checked interface, and can be compiled, edited
    !! and pointed at on its own instead of only inside its includer.
    implicit none

contains

    subroutine component_default_words(context, type_index, comp_index, words, &
                                       error_msg)
        ! The i32 slot payloads a component's folded default occupies, in slot
        ! order: one word for integer/real(4)/logical, the low and high halves
        ! of the 8-byte pattern for real(real64) and c_ptr, and the packed byte
        ! storage for a fixed-length character component.
        use, intrinsic :: iso_c_binding, only: c_int32_t, c_int64_t
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        integer(c_int64_t), allocatable, intent(out) :: words(:)
        character(len=:), allocatable, intent(out) :: error_msg
        integer(c_int64_t) :: raw
        integer(c_int32_t) :: halves(2)
        integer :: value_kind

        call set_empty(error_msg)
        value_kind = context%derived_types(type_index)% &
                     component_value_kind(comp_index)
        if (value_kind == VALUE_CHARACTER) then
            call character_default_words(context, type_index, comp_index, words, &
                                         error_msg)
            return
        end if
        if (allocated(context%derived_types(type_index)%component_default_index)) then
            if (context%derived_types(type_index)% &
                    component_default_index(comp_index) > 0) then
                call array_default_words(context, type_index, comp_index, words, &
                                         error_msg)
                return
            end if
        end if
        raw = context%derived_types(type_index)%component_default_value(comp_index)
        if (value_kind == VALUE_F64 .or. value_kind == VALUE_C_PTR) then
            halves(1) = transfer(raw, halves(1))
            halves(2) = transfer(ishft(raw, -32), halves(2))
            allocate (words(2))
            words(1) = int(halves(1), c_int64_t)
            words(2) = int(halves(2), c_int64_t)
            return
        end if
        allocate (words(1))
        words(1) = raw
    end subroutine component_default_words

    integer function component_slot_width(context, type_index, comp_index)
        ! i32 slots one element of a component occupies: an allocatable array
        ! descriptor holds an 8-byte data pointer plus one 8-byte extent per
        ! dimension; f64 spans two 4-byte slots;
        ! every other supported scalar kind fits in one. A fixed character array
        ! stores one declared character value per element, so its width is the
        ! packed byte-storage span rather than one scalar slot.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_slot_width = 1
        if (component_is_alloc_array(context, type_index, comp_index)) then
            component_slot_width = 2 + 2 * component_alloc_rank_at(context, &
                type_index, comp_index)
            return
        end if
        ! A deferred-length allocatable character component carries the
        ! canonical 16-byte character descriptor inline: data pointer at +0 and
        ! i64 length at +8 (#402).
        if (component_is_alloc_char(context, type_index, comp_index)) then
            component_slot_width = 4
            return
        end if
        if (component_is_polymorphic(context, type_index, comp_index)) then
            ! A scalar polymorphic allocatable component carries the same
            ! canonical class descriptor as a scalar class allocatable.
            component_slot_width = 8
            return
        end if
        if (component_is_allocatable(context, type_index, comp_index) .or. &
            component_is_pointer(context, type_index, comp_index)) then
            component_slot_width = 2
            return
        end if
        if (.not. allocated(context%derived_types(type_index)% &
                            component_value_kind)) return
        if (context%derived_types(type_index)%component_value_kind(comp_index) == &
                VALUE_CHARACTER .and. context%derived_types(type_index)% &
                component_dim1(comp_index) > 0) then
            component_slot_width = character_component_slots( &
                context%derived_types(type_index)%component_char_length(comp_index))
            return
        end if
        if (context%derived_types(type_index)%component_value_kind(comp_index) == &
            VALUE_F64 .or. context%derived_types(type_index)% &
            component_value_kind(comp_index) == VALUE_I64) component_slot_width = 2
        ! Procedure-pointer (#372) and C_PTR components hold an 8-byte address.
        if (context%derived_types(type_index)%component_value_kind(comp_index) == &
            VALUE_PROC_PTR .or. context%derived_types(type_index)% &
            component_value_kind(comp_index) == VALUE_C_PTR) &
            component_slot_width = 2
    end function component_slot_width

    integer function nested_element_count(context, type_index, comp_index)
        ! Element count of a nested derived component: 1 for a scalar nested
        ! component, N for a fixed-size array of derived components. The component
        ! spans element_count * inner-type slots inline, so the count is the
        ! recorded span divided by one inner instance's slot count.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        integer :: nested, inner

        nested_element_count = 1
        nested = context%derived_types(type_index)%component_type_index(comp_index)
        if (nested <= 0) return
        inner = total_component_slots(context, nested)
        if (inner <= 0) return
        nested_element_count = &
            context%derived_types(type_index)%component_array_size(comp_index) / inner
        if (nested_element_count < 1) nested_element_count = 1
    end function nested_element_count

    logical function component_is_alloc_array(context, type_index, comp_index)
        ! True for a bounded-rank allocatable array component (inline descriptor).
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_is_alloc_array = .false.
        if (.not. allocated(context%derived_types(type_index)% &
                            component_is_alloc_array)) return
        component_is_alloc_array = &
            context%derived_types(type_index)%component_is_alloc_array(comp_index)
    end function component_is_alloc_array

    integer function component_alloc_rank_at(context, type_index, comp_index) &
            result(rank)
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index, comp_index

        rank = 0
        if (type_index <= 0 .or. type_index > context%derived_type_count) return
        if (.not. allocated(context%derived_types(type_index)% &
                            component_alloc_rank)) return
        if (comp_index < 1 .or. comp_index > size(context%derived_types(type_index)% &
                                                  component_alloc_rank)) return
        rank = context%derived_types(type_index)%component_alloc_rank(comp_index)
        if (rank < 1 .or. rank > 4) rank = 0
    end function component_alloc_rank_at

    logical function component_is_allocatable(context, type_index, comp_index)
        ! True for a scalar allocatable component (descriptor-in-struct pointer).
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_is_allocatable = .false.
        if (.not. allocated(context%derived_types(type_index)% &
                            component_is_allocatable)) return
        component_is_allocatable = &
            context%derived_types(type_index)%component_is_allocatable(comp_index)
    end function component_is_allocatable

    logical function component_is_polymorphic(context, type_index, comp_index)
        ! True for a scalar polymorphic allocatable component. Its inline
        ! storage is the canonical 32-byte class descriptor.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_is_polymorphic = .false.
        if (.not. allocated(context%derived_types(type_index)% &
                            component_is_polymorphic)) return
        component_is_polymorphic = context%derived_types(type_index)% &
            component_is_polymorphic(comp_index)
    end function component_is_polymorphic

    logical function component_is_alloc_char(context, type_index, comp_index)
        ! True for a scalar allocatable deferred-length character component,
        ! whose inline storage is the canonical character descriptor.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_is_alloc_char = .false.
        if (.not. component_is_allocatable(context, type_index, comp_index)) return
        if (component_is_alloc_array(context, type_index, comp_index)) return
        if (.not. allocated(context%derived_types(type_index)% &
                            component_value_kind)) return
        component_is_alloc_char = &
            context%derived_types(type_index)%component_value_kind(comp_index) == &
            VALUE_CHARACTER
    end function component_is_alloc_char

    logical function component_is_fixed_char_array(context, type_index, comp_index)
        ! True for a fixed-length character array component. Scalar character
        ! components intentionally keep component_array_size as their packed
        ! slot count, so component_dim1 is the unambiguous array marker.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_is_fixed_char_array = .false.
        if (type_index <= 0 .or. type_index > context%derived_type_count) return
        if (.not. allocated(context%derived_types(type_index)% &
                            component_value_kind)) return
        if (comp_index < 1 .or. comp_index > size(context%derived_types(type_index)% &
                                                  component_value_kind)) return
        if (context%derived_types(type_index)%component_value_kind(comp_index) /= &
                VALUE_CHARACTER) return
        if (component_is_alloc_array(context, type_index, comp_index)) return
        if (.not. allocated(context%derived_types(type_index)%component_dim1)) return
        component_is_fixed_char_array = &
            context%derived_types(type_index)%component_dim1(comp_index) > 0
    end function component_is_fixed_char_array

    logical function component_is_pointer(context, type_index, comp_index)
        ! True for a scalar data-pointer component (inline target address).
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_is_pointer = .false.
        if (.not. allocated(context%derived_types(type_index)% &
                            component_is_pointer)) return
        component_is_pointer = &
            context%derived_types(type_index)%component_is_pointer(comp_index)
    end function component_is_pointer

    logical function component_is_indirect(context, type_index, comp_index)
        ! True when the component's slot holds an address and its value is
        ! reached by loading that address: a scalar allocatable or a scalar
        ! data pointer.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_is_indirect = &
            component_is_allocatable(context, type_index, comp_index)
        if (component_is_indirect) return
        component_is_indirect = &
            component_is_pointer(context, type_index, comp_index)
    end function component_is_indirect

    integer function component_kind(context, type_index, comp_index)
        ! Scalar value kind of a component; VALUE_I32 when not yet recorded.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        component_kind = VALUE_I32
        if (.not. allocated(context%derived_types(type_index)% &
                            component_value_kind)) return
        component_kind = &
            context%derived_types(type_index)%component_value_kind(comp_index)
    end function component_kind

    recursive integer function total_component_slots(context, type_index)
        ! Total i32 slots for a derived instance, padded to the type's
        ! alignment so consecutive array elements stay aligned.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer :: c, alignment

        total_component_slots = 0
        do c = 1, context%derived_types(type_index)%component_count
            total_component_slots = align_slot(total_component_slots, &
                component_slot_alignment(context, type_index, c)) + &
                context%derived_types(type_index)%component_array_size(c) * &
                component_slot_width(context, type_index, c)
        end do
        alignment = derived_type_slot_alignment(context, type_index)
        total_component_slots = align_slot(total_component_slots, alignment)
    end function total_component_slots

    recursive integer function component_start_slot(context, type_index, &
                                                    comp_index)
        ! Components sit at their natural alignment, which is the layout C
        ! gives the matching struct of an interoperable type (F2018 18.3.4).
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        integer :: c

        component_start_slot = 0
        do c = 1, comp_index
            component_start_slot = align_slot(component_start_slot, &
                component_slot_alignment(context, type_index, c))
            if (c == comp_index) exit
            component_start_slot = component_start_slot + &
                context%derived_types(type_index)%component_array_size(c) * &
                component_slot_width(context, type_index, c)
        end do
    end function component_start_slot

    integer function align_slot(slot, alignment)
        integer, intent(in) :: slot, alignment

        align_slot = slot
        if (alignment > 1) align_slot = ((slot + alignment - 1) / alignment) * &
            alignment
    end function align_slot

    recursive integer function component_slot_alignment(context, type_index, &
                                                        comp_index) &
            result(alignment)
        ! Character storage is byte data, a nested type aligns like its
        ! strictest component, and every 8-byte scalar, address or descriptor
        ! word aligns to two slots.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        integer :: nested

        alignment = 2
        if (component_is_alloc_array(context, type_index, comp_index) .or. &
            component_is_allocatable(context, type_index, comp_index) .or. &
            component_is_polymorphic(context, type_index, comp_index) .or. &
            component_is_pointer(context, type_index, comp_index)) return
        alignment = 1
        nested = 0
        if (allocated(context%derived_types(type_index)%component_type_index)) &
            nested = context%derived_types(type_index)%component_type_index( &
                comp_index)
        if (nested > 0) then
            alignment = derived_type_slot_alignment(context, nested)
            return
        end if
        if (component_kind(context, type_index, comp_index) == VALUE_CHARACTER) &
            return
        alignment = min(component_slot_width(context, type_index, comp_index), 2)
    end function component_slot_alignment

    recursive integer function derived_type_slot_alignment(context, type_index) &
            result(alignment)
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer :: c

        alignment = 1
        do c = 1, context%derived_types(type_index)%component_count
            alignment = max(alignment, component_slot_alignment(context, &
                type_index, c))
            if (alignment >= 2) return
        end do
    end function derived_type_slot_alignment

    subroutine init_derived_component_defaults(context, symbol_index, &
                                               type_index, error_msg)
        ! Store each scalar component's default initialiser into a freshly
        ! declared derived instance, recursing through nested derived components
        ! so an inner type's own component defaults materialise inline.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: outer_slots

        outer_slots = total_component_slots(context, type_index)
        call store_type_default_slots(context, symbol_index, outer_slots, &
                                      type_index, 0, error_msg)
    end subroutine init_derived_component_defaults

    recursive subroutine store_type_default_slots(context, symbol_index, &
                                                  outer_slots, type_index, &
                                                  base_slot, error_msg)
        ! Emit i32 stores for every defaulted scalar leaf of type_index into the
        ! outer instance's slot storage, base_slot offsetting a nested type into
        ! its inline span.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: outer_slots
        integer, intent(in) :: type_index
        integer, intent(in) :: base_slot
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: c, nested, abs_slot, e, w
        integer :: indirect_slots
        integer(c_int64_t), allocatable :: words(:)
        type(lr_operand_desc_t) :: addr

        call set_empty(error_msg)
        if (.not. allocated(context%derived_types(type_index)% &
                            component_type_index)) return
        do c = 1, context%derived_types(type_index)%component_count
            abs_slot = base_slot + component_start_slot(context, type_index, c)
            nested = context%derived_types(type_index)%component_type_index(c)
            if (component_is_alloc_array(context, type_index, c)) then
                ! Intrinsic and derived allocatable array components both hold an
                ! inline descriptor; null it so the fresh instance reads as
                ! unallocated. A derived-element array carries a
                ! nonzero component_type_index, so this check precedes the nested
                ! recursion below.
                call null_allocatable_component_slots(context, symbol_index, &
                                                      outer_slots, abs_slot, &
                                                      component_slot_width(context, &
                                                          type_index, c), &
                                                      error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            end if
            if (component_is_pointer(context, type_index, c)) then
                ! Derived and intrinsic data pointers both occupy an opaque
                ! two-slot address. Do not recurse into a derived pointee.
                call null_allocatable_component_slots(context, symbol_index, &
                                                      outer_slots, abs_slot, 2, &
                                                      error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            end if
            if (component_is_polymorphic(context, type_index, c)) then
                ! A class allocatable component is a class descriptor, not a
                ! value of its declared type.
                call null_allocatable_component_slots(context, symbol_index, &
                    outer_slots, abs_slot, &
                    component_slot_width(context, type_index, c), error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            end if
            if (nested /= 0) then
                do e = 0, nested_element_count(context, type_index, c) - 1
                    call store_type_default_slots(context, symbol_index, &
                        outer_slots, nested, &
                        abs_slot + e * total_component_slots(context, nested), &
                        error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
                cycle
            end if
            if (component_is_indirect(context, type_index, c)) then
                ! A deferred-length allocatable character component spans the
                ! four slots of its inline descriptor (data pointer + length);
                ! every other indirect component is a bare 8-byte address.
                indirect_slots = 2
                if (component_is_alloc_char(context, type_index, c)) &
                    indirect_slots = 4
                call null_allocatable_component_slots(context, symbol_index, &
                                                      outer_slots, abs_slot, &
                                                      indirect_slots, error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            end if
            if (component_kind(context, type_index, c) == VALUE_PROC_PTR) then
                ! A fresh procedure-pointer component is disassociated: null its
                ! two address slots so associated() reads false (#372).
                call null_allocatable_component_slots(context, symbol_index, &
                                                      outer_slots, abs_slot, 2, &
                                                      error_msg)
                if (len_trim(error_msg) > 0) return
                call store_proc_component_default(context, symbol_index, &
                    outer_slots, abs_slot, &
                    context%derived_types(type_index)%component_default_index(c), &
                    error_msg)
                if (len_trim(error_msg) > 0) return
                cycle
            end if
            if (.not. allocated(context%derived_types(type_index)% &
                                component_has_default)) cycle
            if (.not. context%derived_types(type_index)%component_has_default(c)) &
                cycle
            call component_default_words(context, type_index, c, words, error_msg)
            if (len_trim(error_msg) > 0) return
            do w = 1, size(words)
                if (.not. emit_i32_array_element_addr(context%session, outer_slots, &
                        context%symbols(symbol_index)%element_address, &
                        i32_immediate(context%session, &
                            int(abs_slot + w - 1, c_int64_t)), &
                        addr, error_msg)) return
                if (.not. emit_i32_store(context%session, &
                        i32_immediate(context%session, words(w)), &
                        addr, error_msg)) return
            end do
        end do
    end subroutine store_type_default_slots

    subroutine store_proc_component_default(context, symbol_index, outer_slots, &
                                            base_slot, target_index, error_msg)
        ! A procedure-pointer component declared => f starts associated with f.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, outer_slots, base_slot
        integer, intent(in) :: target_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: target, slot

        call set_empty(error_msg)
        if (target_index <= 0) return
        call proc_target_address(context%arena, target_index, context, target, &
                                 error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_array_element_addr(context%session, outer_slots, &
                context%symbols(symbol_index)%element_address, &
                i32_immediate(context%session, int(base_slot, c_int64_t)), &
                slot, error_msg)) return
        if (.not. emit_ptr_store(context%session, target, slot, error_msg)) return
    end subroutine store_proc_component_default

    subroutine null_allocatable_component_slots(context, symbol_index, outer_slots, &
                                                base_slot, n_slots, error_msg)
        ! Zero the n_slots i32 slots that hold an allocatable component's inline
        ! descriptor (a scalar data pointer spans two slots; a rank-1 array
        ! descriptor spans four), marking it unallocated in a freshly declared
        ! instance.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: outer_slots
        integer, intent(in) :: base_slot
        integer, intent(in) :: n_slots
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr
        integer :: k

        do k = 0, n_slots - 1
            if (.not. emit_i32_array_element_addr(context%session, outer_slots, &
                    context%symbols(symbol_index)%element_address, &
                    i32_immediate(context%session, int(base_slot + k, c_int64_t)), &
                    addr, error_msg)) return
            if (.not. emit_i32_store(context%session, &
                    i32_immediate(context%session, 0_c_int64_t), addr, error_msg)) &
                return
        end do
        call set_empty(error_msg)
    end subroutine null_allocatable_component_slots

    recursive subroutine fill_type_default_slots(context, type_index, base_slot, &
                                                 slots)
        ! Write type_index's defaulted scalar leaves into a static slot array
        ! (1-based), recursing through nested derived components. Slots without a
        ! default keep their existing (zero) value.
        use, intrinsic :: iso_c_binding, only: c_int32_t, c_int64_t
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: base_slot
        integer(c_int32_t), intent(inout) :: slots(:)
        integer :: c, nested, abs_slot, e, w
        integer(c_int64_t), allocatable :: words(:)
        character(len=:), allocatable :: words_err

        if (.not. allocated(context%derived_types(type_index)% &
                            component_type_index)) return
        do c = 1, context%derived_types(type_index)%component_count
            abs_slot = base_slot + component_start_slot(context, type_index, c)
            nested = context%derived_types(type_index)%component_type_index(c)
            if (component_is_alloc_array(context, type_index, c)) then
                ! An allocatable array component's descriptor slots stay zero
                ! (unallocated); never recurse into a derived element's defaults.
                cycle
            end if
            if (component_is_polymorphic(context, type_index, c)) cycle
            if (nested /= 0) then
                do e = 0, nested_element_count(context, type_index, c) - 1
                    call fill_type_default_slots(context, nested, &
                        abs_slot + e * total_component_slots(context, nested), slots)
                end do
                cycle
            end if
            if (.not. allocated(context%derived_types(type_index)% &
                                component_has_default)) cycle
            if (.not. context%derived_types(type_index)%component_has_default(c)) &
                cycle
            call component_default_words(context, type_index, c, words, words_err)
            if (len_trim(words_err) > 0) cycle
            do w = 1, size(words)
                slots(abs_slot + w) = int(words(w), c_int32_t)
            end do
        end do
    end subroutine fill_type_default_slots

    subroutine lower_derived_type_declaration(node, context, derived_type_index, &
                                              error_msg)
        type(declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: derived_type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: i

        ! A scalar derived PARAMETER must carry a constructor initialiser
        ! (t(...)); it lowers exactly like an initialised scalar derived local,
        ! materialising the constant instance into read-only-in-practice slots.
        ! Array or uninitialised derived parameters stay unsupported.
        if (node%is_parameter) then
            if (node%is_array .or. .not. node%has_initializer) then
                call unsupported_feature_error( &
                    'derived type parameter declaration', &
                    node%line, node%column, &
                    'direct LIRIC session supports only a scalar derived '// &
                    'parameter with a constructor initialiser', error_msg)
                return
            end if
        end if
        ! An ordinary derived TARGET array uses the same flat instance layout
        ! as a non-target derived array; TARGET only makes its storage eligible
        ! for pointer association. Keep the array lowering path so component
        ! projections can borrow its base address.
        if (node%is_target .and. node%is_array .and. .not. node%is_pointer) then
            call lower_derived_array_declaration(node, context, &
                                                 derived_type_index, error_msg)
            if (len_trim(error_msg) > 0) return
            if (allocated(node%var_name)) then
                i = find_symbol_compat(context, node%var_name)
                if (i > 0) then
                    context%symbols(i)%is_target = .true.
                    context%symbols(i)%has_address = .true.
                    context%symbols(i)%address = &
                        context%symbols(i)%element_address
                end if
            end if
            return
        end if
        if (node%is_pointer .or. node%is_target) then
            if (node%is_array) then
                call unsupported_feature_error( &
                    'derived pointer/target array declaration', node%line, &
                    node%column, 'direct LIRIC session supports scalar plain '// &
                    'derived pointer/target declarations only (#452)', error_msg)
                return
            end if
            if (node%is_allocatable) then
                call unsupported_feature_error( &
                    'allocatable derived pointer/target declaration', node%line, &
                    node%column, 'direct LIRIC session does not combine '// &
                    'ALLOCATABLE with scalar derived pointer/target lowering', &
                    error_msg)
                return
            end if
            if (.not. allocated(node%var_name)) then
                error_msg = 'derived pointer/target declaration did not expose a name'
                return
            end if
            call define_derived_symbol(context, node, node%var_name, &
                                       derived_type_index, error_msg)
            if (len_trim(error_msg) > 0) return
            if (node%is_target .and. node%has_initializer) then
                call lower_derived_scalar_initializer(node, context, &
                    derived_type_index, error_msg)
            end if
            return
        end if
        if (node%has_initializer .and. node%is_array) then
            call unsupported_feature_error('derived type array initializer', &
                                           node%line, node%column, &
                                           'direct LIRIC session does not '// &
                                           'support derived array initializers', &
                                           error_msg)
            return
        end if
        ! type(t), allocatable :: x (scalar): storage is deferred until allocate,
        ! so record the symbol as unassociated derived rather than reserving a
        ! stack instance.
        if (node%is_allocatable .and. node%is_array) then
            call declare_allocatable_derived_array(context, node, &
                                                    derived_type_index, error_msg)
            return
        end if
        if (node%is_allocatable .and. .not. node%is_array) then
            call declare_scalar_allocatable_derived(context, node, &
                                                    derived_type_index, error_msg)
            return
        end if
        if (node%is_array) then
            call lower_derived_array_declaration(node, context, &
                                                 derived_type_index, error_msg)
            return
        end if
        ! A scalar derived initializer (v = t(...) or v = other) reuses the
        ! runtime whole-derived assignment path: define the instance (alloca +
        ! component defaults) then store the initial value into its slots.
        if (node%has_initializer .and. allocated(node%var_name) .and. &
            .not. node%is_multi_declaration) then
            call define_derived_symbol(context, node, node%var_name, &
                                       derived_type_index, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_derived_scalar_initializer(node, context, &
                derived_type_index, error_msg)
            return
        end if
        if (node%has_initializer) then
            call unsupported_feature_error('derived type constructor', &
                                           node%line, node%column, &
                                           'direct LIRIC session does not '// &
                                           'support derived type constructors', &
                                           error_msg)
            return
        end if

        if (node%is_multi_declaration .and. allocated(node%var_names)) then
            do i = 1, size(node%var_names)
                call define_derived_symbol(context, node, node%var_names(i), &
                                           derived_type_index, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        else if (allocated(node%var_name)) then
            call define_derived_symbol(context, node, node%var_name, &
                                       derived_type_index, error_msg)
        else
            error_msg = 'derived type declaration did not expose a variable name'
        end if
    end subroutine lower_derived_type_declaration

    subroutine declare_allocatable_derived_array(context, node, type_index, &
                                                 error_msg)
        ! A deferred-shape derived array uses the canonical allocatable
        ! descriptor; its element size is the complete flat instance, not one
        ! i32 slot. Class arrays additionally keep one dynamic-type descriptor
        ! so SELECT TYPE can narrow their elements later.
        type(lowering_context_t), intent(inout) :: context
        type(declaration_node), intent(in) :: node
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: rank, symbol_index
        integer(c_int64_t) :: element_bytes
        logical :: is_class

        if (node%is_multi_declaration .or. .not. allocated(node%var_name)) then
            error_msg = 'multi-variable derived allocatable arrays are not supported'
            return
        end if
        rank = 0
        if (allocated(node%dimension_indices)) rank = size(node%dimension_indices)
        if (rank < 1 .or. rank > 4) then
            call unsupported_feature_error('derived allocatable array declaration', &
                node%line, node%column, 'direct LIRIC session supports rank-1 '// &
                'through rank-4 derived allocatable arrays', error_msg)
            return
        end if
        element_bytes = int(total_component_slots(context, type_index), &
                            c_int64_t) * 4_c_int64_t
        call declare_allocatable(context, node%var_name, rank, VALUE_DERIVED, &
                                 error_msg, element_bytes)
        if (len_trim(error_msg) > 0) return
        symbol_index = find_symbol_compat(context, node%var_name)
        if (symbol_index <= 0) then
            error_msg = 'derived allocatable array was not declared: '// &
                        trim(node%var_name)
            return
        end if
        context%symbols(symbol_index)%is_array = .true.
        context%symbols(symbol_index)%is_derived = .true.
        context%symbols(symbol_index)%derived_type_index = type_index
        context%symbols(symbol_index)%array_rank = rank
        context%symbols(symbol_index)%array_size = 0
        context%symbols(symbol_index)%array_lower_bound = 1
        is_class = .false.
        if (allocated(node%type_name)) is_class = &
            is_class_derived_type_spec(node%type_name)
        if (is_class) call bind_class_allocatable_descriptor(context, &
            symbol_index, type_index, error_msg)
    end subroutine declare_allocatable_derived_array

    subroutine lower_allocate_derived_array(arena, size_index1, size_index2, &
                                             symbol_index, context, error_msg, &
                                             dynamic_type_index, size_index3, size_index4)
        ! Allocate a rank-1, rank-2, rank-3, or rank-4 derived allocatable through the canonical
        ! array descriptor. Shape specs may be scalar extents or lower:upper
        ! ranges; the descriptor retains the declared lower bounds.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: size_index1, size_index2, symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(in), optional :: dynamic_type_index
        integer, intent(in), optional :: size_index3
        integer, intent(in), optional :: size_index4
        type(lr_operand_desc_t) :: lowers(4), extents(4), count_i64, data_ptr
        type(lr_operand_desc_t) :: product_i64, descriptor, dynamic_id
        integer :: rank, type_index, resolved_size_index4
        integer(c_int64_t) :: element_bytes

        call set_empty(error_msg)
        rank = context%symbols(symbol_index)%array_rank
        if (rank < 1 .or. rank > 4) then
            error_msg = 'derived allocatable array rank is not supported'
            return
        end if
        if (rank == 3 .and. .not. present(size_index3)) then
            error_msg = 'rank-3 derived allocatable shape is missing'
            return
        end if
        resolved_size_index4 = 0
        if (present(size_index4)) resolved_size_index4 = size_index4
        if (rank == 4 .and. resolved_size_index4 <= 0) then
            error_msg = 'rank-4 derived allocatable shape is missing'
            return
        end if
        call lower_derived_allocate_shape(arena, size_index1, context, lowers(1), &
                                          extents(1), error_msg)
        if (len_trim(error_msg) > 0) return
        if (rank == 2) then
            call lower_derived_allocate_shape(arena, size_index2, context, lowers(2), &
                                              extents(2), error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, extents(1), &
                    extents(2), product_i64, error_msg)) return
            count_i64 = product_i64
        else if (rank == 3) then
            call lower_derived_allocate_shape(arena, size_index2, context, lowers(2), &
                                              extents(2), error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_derived_allocate_shape(arena, size_index3, context, lowers(3), &
                                              extents(3), error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, extents(1), &
                    extents(2), product_i64, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, product_i64, &
                    extents(3), count_i64, error_msg)) return
        else if (rank == 4) then
            call lower_derived_allocate_shape(arena, size_index2, context, lowers(2), &
                                              extents(2), error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_derived_allocate_shape(arena, size_index3, context, lowers(3), &
                                              extents(3), error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_derived_allocate_shape(arena, resolved_size_index4, context, &
                                              lowers(4), extents(4), error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, extents(1), &
                    extents(2), product_i64, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, product_i64, &
                    extents(3), count_i64, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, count_i64, &
                    extents(4), product_i64, error_msg)) return
            count_i64 = product_i64
        else
            count_i64 = extents(1)
        end if
        type_index = context%symbols(symbol_index)%derived_type_index
        if (present(dynamic_type_index)) then
            if (dynamic_type_index > 0) type_index = dynamic_type_index
        end if
        element_bytes = int(total_component_slots(context, type_index), &
                            c_int64_t) * 4_c_int64_t
        if (.not. emit_malloc(context%session, count_i64, data_ptr, error_msg, &
                elem_size=i64_immediate(context%session, element_bytes))) return
        descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, &
                                 error_msg)) return
        call emit_alloc_desc_allocate_shape(context, descriptor, VALUE_DERIVED, rank, &
            extents(1:rank), error_msg, lowers_i64=lowers(1:rank), &
            element_bytes=element_bytes)
        if (len_trim(error_msg) > 0) return
        context%symbols(symbol_index)%element_address = data_ptr
        if (context%symbols(symbol_index)%is_polymorphic) then
            call type_identity(context, type_index, dynamic_id, error_msg)
            if (len_trim(error_msg) > 0) return
            call record_class_allocation(context, symbol_index, data_ptr, &
                dynamic_id, error_msg)
        end if
    end subroutine lower_allocate_derived_array

    subroutine lower_derived_allocate_shape(arena, shape_index, context, lower_i64, &
                                            extent_i64, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: shape_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: lower_i64, extent_i64
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: lower_i32, upper_i32, extent_i32
        type(lr_operand_desc_t) :: upper_i64, difference_i64

        lower_i32 = i32_immediate(context%session, 1_c_int64_t)
        if (node_exists(arena, shape_index)) then
            select type (shape => arena%entries(shape_index)%node)
            type is (range_expression_node)
                if (shape%start_index > 0) then
                    call lower_i32_expression(arena, shape%start_index, context, &
                                              lower_i32, error_msg)
                    if (len_trim(error_msg) > 0) return
                end if
                if (shape%end_index <= 0) then
                    error_msg = 'derived allocatable allocate range needs an upper bound'
                    return
                end if
                call lower_i32_expression(arena, shape%end_index, context, upper_i32, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
            type is (array_bounds_node)
                if (shape%lower_bound_index > 0) then
                    call lower_i32_expression(arena, shape%lower_bound_index, &
                                              context, lower_i32, error_msg)
                    if (len_trim(error_msg) > 0) return
                end if
                if (shape%upper_bound_index <= 0) then
                    error_msg = 'derived allocatable allocate range needs an upper bound'
                    return
                end if
                call lower_i32_expression(arena, shape%upper_bound_index, context, &
                                          upper_i32, error_msg)
                if (len_trim(error_msg) > 0) return
            class default
                call lower_i32_expression(arena, shape_index, context, extent_i32, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                lower_i32 = i32_immediate(context%session, 1_c_int64_t)
                upper_i32 = extent_i32
            end select
        else
            error_msg = 'derived allocatable allocate shape is missing'
            return
        end if
        if (.not. emit_liric_i32_to_i64(context%session, lower_i32, lower_i64, &
                                       error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, upper_i32, upper_i64, &
                                       error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_SUB, upper_i64, lower_i64, &
                                  difference_i64, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, difference_i64, &
                i64_immediate(context%session, 1_c_int64_t), extent_i64, error_msg)) &
            return
        call set_empty(error_msg)
    end subroutine lower_derived_allocate_shape

    subroutine lower_derived_scalar_initializer(node, context, type_index, &
                                                error_msg)
        ! Store a scalar derived variable's declared initial value. A valid
        ! derived initializer is a constant structure constructor t(...); the
        ! runtime whole-derived constructor lowering materialises it into the
        ! freshly declared slots. Any other form surfaces the unsupported
        ! diagnostic and keeps the unit xfail.
        type(declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index, init_index
        logical :: handled

        call set_empty(error_msg)
        init_index = node%initializer_index
        if (.not. node_exists(context%arena, init_index)) then
            call unsupported_feature_error('derived type initializer', &
                node%line, node%column, 'derived initializer did not expose a '// &
                'value expression', error_msg)
            return
        end if
        symbol_index = find_symbol_compat(context, node%var_name)
        if (symbol_index <= 0) then
            error_msg = 'derived initializer target not defined: '//trim(node%var_name)
            return
        end if
        handled = .false.
        if (is_derived_constructor_call(context%arena, init_index, context, &
                                        type_index)) then
            if (.not. constructor_uses_user_routine(context, &
                    context%derived_types(type_index)%name)) then
                ! A bare `t()` equals default initialisation, already applied by
                ! define_derived_symbol; this also covers types with nested
                ! components the argument-storing path cannot construct.
                if (constructor_call_is_argumentless(context%arena, init_index)) &
                    then
                    handled = .true.
                else
                    call lower_derived_constructor_assignment(context%arena, &
                        init_index, context, symbol_index, type_index, handled, &
                        error_msg)
                    if (len_trim(error_msg) > 0) return
                end if
            end if
        end if
        if (.not. handled) then
            call unsupported_feature_error('derived type constructor', &
                                           node%line, node%column, &
                                           'direct LIRIC session does not '// &
                                           'support derived type constructors', &
                                           error_msg)
        end if
    end subroutine lower_derived_scalar_initializer

    logical function constructor_call_is_argumentless(arena, call_index)
        ! True when a structure-constructor node t() carries no arguments.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: call_index

        constructor_call_is_argumentless = .false.
        if (.not. node_exists(arena, call_index)) return
        select type (node => arena%entries(call_index)%node)
        type is (call_or_subscript_node)
            if (.not. allocated(node%arg_indices)) then
                constructor_call_is_argumentless = .true.
            else if (size(node%arg_indices) == 0) then
                constructor_call_is_argumentless = .true.
            end if
        end select
    end function constructor_call_is_argumentless

    recursive subroutine lower_derived_array_declaration(node, context, &
                                                         derived_type_index, &
                                                         error_msg)
        ! type(t) :: arr(N): storage is N * slots(t) i32 slots.
        type(declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: derived_type_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: lower_bound, n_elems, slots, index
        integer :: binding_index
        integer :: dim_count
        integer :: extents(2)
        logical :: is_dummy
        logical :: is_assumed
        type(declaration_binding_t) :: binding
        character(len=:), allocatable :: binding_error
        type(declaration_node) :: single_node
        integer :: i

        if (node%is_multi_declaration) then
            ! Each entity in `type(t) :: a(n), b(n)` has independent storage.
            ! Lower the shared declaration once per name so the normal binding,
            ! shape, allocation, and default-initialisation paths remain the
            ! single source of truth.
            if (.not. allocated(node%var_names)) then
                error_msg = 'derived array declaration did not expose variable names'
                return
            end if
            if (size(node%var_names) == 0) then
                error_msg = 'derived array declaration did not expose variable names'
                return
            end if
            do i = 1, size(node%var_names)
                single_node = node
                single_node%is_multi_declaration = .false.
                single_node%var_name = node%var_names(i)
                if (allocated(single_node%var_names)) deallocate(single_node%var_names)
                call lower_derived_array_declaration(single_node, context, &
                    derived_type_index, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
            call set_empty(error_msg)
            return
        end if
        if (.not. allocated(node%var_name)) then
            error_msg = 'derived array declaration did not expose a variable name'
            return
        end if
        name = node%var_name
        binding_index = 0
        if (context%current_declaration_index > 0) then
            call resolve_name_at_node(context%arena, &
                context%current_declaration_index, name, binding, binding_error)
            if (len_trim(binding_error) == 0 .and. binding%found) then
                binding_index = find_symbol_for_binding(context, binding)
            end if
        end if
        is_dummy = .false.
        index = 0
        if (binding_index > 0) then
            if (context%symbols(binding_index)%is_array .and. &
                context%symbols(binding_index)%is_derived .and. &
                context%symbols(binding_index)%derived_type_index == &
                derived_type_index) then
                ! One symbol reached through both the type-collection and the
                ! array-collection visit: the second visit denotes the same
                ! declaration, not a redeclaration.
                call set_empty(error_msg)
                return
            end if
            if (context%symbols(binding_index)%is_parameter .and. &
                context%symbols(binding_index)%is_array .and. &
                context%symbols(binding_index)%is_derived .and. &
                (derived_type_extends(context, derived_type_index, &
                    context%symbols(binding_index)%derived_type_index) .or. &
                 derived_type_extends(context, &
                    context%symbols(binding_index)%derived_type_index, &
                    derived_type_index))) then
                ! SELECT TYPE may expose the same polymorphic array under its
                ! narrowed dynamic type. The arm's declaration is a view of
                ! the existing descriptor-backed dummy, not a new declaration.
                call set_empty(error_msg)
                return
            end if
            if (context%symbols(binding_index)%is_parameter .and. &
                .not. context%symbols(binding_index)%is_array .and. &
                .not. context%symbols(binding_index)%is_derived) then
                ! A derived-array dummy: the parameter pointer is the base
                ! address of the caller's contiguous derived storage.
                is_dummy = .true.
                index = binding_index
            else
                error_msg = 'conflicting derived array declaration: '//trim(name)
                return
            end if
        end if
        if (.not. is_dummy) then
            index = find_symbol_compat(context, name)
            if (index > 0) then
                if (context%symbols(index)%is_parameter .and. &
                    context%symbols(index)%is_array .and. &
                    context%symbols(index)%is_derived .and. &
                    context%symbols(index)%derived_type_index /= &
                        derived_type_index .and. &
                    (derived_type_extends(context, derived_type_index, &
                        context%symbols(index)%derived_type_index) .or. &
                     derived_type_extends(context, &
                        context%symbols(index)%derived_type_index, &
                        derived_type_index))) then
                    ! A SELECT TYPE arm narrows an existing polymorphic array
                    ! view; it must not allocate a second symbol with the same
                    ! source name.
                    call set_empty(error_msg)
                    return
                end if
                if (context%symbols(index)%is_parameter .and. &
                    .not. context%symbols(index)%is_array .and. &
                    .not. context%symbols(index)%is_derived) then
                    is_dummy = .true.
                else
                    error_msg = 'duplicate derived array declaration: '//trim(name)
                    return
                end if
            end if
        end if
        is_assumed = declaration_is_assumed_shape(node, context)
        if (is_assumed) then
            if (.not. is_dummy) then
                call unsupported_feature_error('derived array declaration', &
                    node%line, node%column, 'an assumed-shape derived array '// &
                    'is valid only as a dummy argument', error_msg)
                return
            end if
            call derived_assumed_shape_extents(node, context, name, dim_count, &
                                               extents, error_msg)
            if (len_trim(error_msg) > 0) return
            lower_bound = 1
            n_elems = product(extents(1:dim_count))
        else
            call get_array_bounds(node, context, lower_bound, n_elems, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        if (n_elems <= 0 .and. .not. (is_dummy .and. is_assumed .and. &
                                     n_elems == 0)) then
            call unsupported_feature_error('derived array declaration', node%line, &
                node%column, 'derived arrays need a positive compile-time size', &
                error_msg)
            return
        end if

        if (.not. is_dummy) then
            call grow_symbols(context)
            index = context%symbol_count + 1
        end if
        slots = total_component_slots(context, derived_type_index)
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_DERIVED
        context%symbols(index)%is_derived = .true.
        context%symbols(index)%is_array = .true.
        context%symbols(index)%derived_type_index = derived_type_index
        context%symbols(index)%array_size = n_elems * slots
        context%symbols(index)%array_lower_bound = lower_bound
        if (is_assumed) then
            context%symbols(index)%array_rank = dim_count
            context%symbols(index)%array_dim_lowers(1:dim_count) = 1
            context%symbols(index)%array_dim_sizes(1:dim_count) = &
                extents(1:dim_count)
        else
            call record_derived_array_shape(node, context, index, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        if (is_dummy) then
            context%symbols(index)%element_address = &
                context%symbols(index)%address
            call set_empty(error_msg)
            return
        end if
        if (.not. emit_i32_array_alloca(context%session, n_elems * slots, &
                context%symbols(index)%element_address, error_msg)) then
            error_msg = 'derived_array_alloca['//trim(name)//']: '//error_msg
            return
        end if
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine lower_derived_array_declaration

    subroutine derived_assumed_shape_extents(node, context, name, dim_count, &
                                             extents, error_msg)
        ! Per-dimension extents of an assumed-shape derived dummy type(t) :: a(:).
        ! The outer array descriptor is the caller's contiguous derived storage,
        ! so the dummy only needs its shape; recover it from the whole-array
        ! actual at the call site, exactly as intrinsic assumed-shape dummies do.
        type(declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(out) :: dim_count
        integer, intent(out) :: extents(2)
        character(len=:), allocatable, intent(out) :: error_msg
        logical :: ok
        integer :: sym_index
        integer :: ns, pp, ar
        logical :: rank_ok
        character(len=:), allocatable :: cn
        integer, allocatable :: cargs(:)

        extents = 0
        dim_count = 0
        if (allocated(node%dimension_indices)) &
            dim_count = size(node%dimension_indices)
        if (dim_count < 1 .or. dim_count > 2) then
            call unsupported_feature_error('assumed-shape derived array', &
                node%line, node%column, 'direct LIRIC session supports rank-1 '// &
                'and rank-2 assumed-shape derived dummies', error_msg)
            return
        end if
        if (.not. allocated(context%current_proc_name)) then
            call unsupported_feature_error('assumed-shape derived array', &
                node%line, node%column, 'assumed-shape derived dummies are '// &
                'supported only inside a contained procedure', error_msg)
            return
        end if
        call resolve_assumed_shape_extents(context, context%current_proc_name, &
                                           name, dim_count, extents, ok)
        if (.not. ok) then
            ! No whole-array actual of compile-time size folded a constant
            ! shape. Since #334 a MONOMORPHIC derived dummy is still bound
            ! through the caller's array descriptor:
            ! bind_assumed_shape_descriptor_params already loaded the base
            ! address and each runtime extent from it at entry, and the
            ! column-major linearisation multiplies the running stride by
            ! those descriptor extents (derived_array_slot_offset), so no
            ! compile-time extent is needed at all (#337 runtime-extent
            ! retirement of the compile-time fold requirement). A
            ! polymorphic class(t) dummy keeps the guard: it strides by the
            ! dynamic element size and owns a separate descriptor/rank
            ! contract (#422).
            sym_index = find_symbol_compat(context, name)
            ! A call site whose actual presents a DIFFERENT rank stays with
            ! the declared-guard diagnostic: the rank guard at the caller is
            ! generic text, and F2018 15.5.2.4 rejects the program here.
            rank_ok = .true.
            pp = proc_param_position(context%arena, &
                                     context%current_proc_name, name)
            do ns = 1, context%arena%size
                if (.not. node_exists(context%arena, ns)) cycle
                if (.not. call_targets_proc(context%arena, ns, &
                        context%current_proc_name, cn, cargs)) cycle
                if (.not. allocated(cargs)) cycle
                if (pp <= 0 .or. pp > size(cargs)) cycle
                ar = assumed_shape_actual_rank(context%arena, cargs(pp), &
                                               context)
                if (ar > 0 .and. ar /= dim_count) rank_ok = .false.
            end do
            if (sym_index > 0 .and. rank_ok .and. &
                .not. context%symbols(sym_index)%is_polymorphic .and. &
                all(context%symbols(sym_index)%has_runtime_dim_size(&
                    1:dim_count)) .and. &
                context%symbols(sym_index)%has_runtime_descriptor) then
                extents = 0
                call set_empty(error_msg)
                return
            end if
            call unsupported_feature_error('assumed-shape derived array', &
                node%line, node%column, 'assumed-shape derived dummy extent '// &
                'must come from a whole-array actual of compile-time size', &
                error_msg)
            return
        end if
        call set_empty(error_msg)
    end subroutine derived_assumed_shape_extents

    subroutine record_derived_array_shape(node, context, index, error_msg)
        ! Fold each declared dimension of a derived array so element addressing
        ! can linearise a rank-n subscript in column-major order.
        type(declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: dim_count, dim_index, i
        integer(c_int64_t) :: lower_value, upper_value, extent

        call set_empty(error_msg)
        if (.not. allocated(node%dimension_indices)) return
        dim_count = size(node%dimension_indices)
        context%symbols(index)%array_rank = dim_count
        do i = 1, dim_count
            dim_index = node%dimension_indices(i)
            if (.not. node_exists(context%arena, dim_index)) cycle
            select type (dim_node => context%arena%entries(dim_index)%node)
            type is (range_expression_node)
                call eval_i32_constant(context%arena, dim_node%start_index, &
                                       context, lower_value, error_msg)
                if (len_trim(error_msg) > 0) return
                call eval_i32_constant(context%arena, dim_node%end_index, &
                                       context, upper_value, error_msg)
                if (len_trim(error_msg) > 0) return
                extent = upper_value - lower_value + 1_c_int64_t
            class default
                lower_value = 1_c_int64_t
                call eval_i32_constant(context%arena, dim_index, context, &
                                       upper_value, error_msg)
                if (len_trim(error_msg) > 0) return
                extent = upper_value
            end select
            if (extent < 0_c_int64_t) extent = 0_c_int64_t
            context%symbols(index)%array_dim_lowers(i) = int(lower_value)
            context%symbols(index)%array_dim_sizes(i) = int(extent)
        end do
    end subroutine record_derived_array_shape

    subroutine derived_array_dimension_lower(context, symbol_index, dim, &
            lower_i32, error_msg)
        ! A dummy descriptor already carries the dummy's declared lower bound,
        ! including when an earlier dummy view was rebound during forwarding.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, dim
        type(lr_operand_desc_t), intent(out) :: lower_i32
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: lower_i64
        integer :: lower

        if (context%symbols(symbol_index)%has_runtime_descriptor) then
            call emit_alloc_desc_load_lower(context, &
                context%symbols(symbol_index)%runtime_descriptor_address, &
                dim, lower_i64, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i64_to_i32(context%session, lower_i64, &
                lower_i32, error_msg)) return
        else
            lower = 1
            if (context%symbols(symbol_index)%array_rank >= dim) &
                lower = context%symbols(symbol_index)%array_dim_lowers(dim)
            lower_i32 = i32_immediate(context%session, int(lower, c_int64_t))
        end if
        call set_empty(error_msg)
    end subroutine derived_array_dimension_lower

    subroutine derived_array_slot_offset(arena, arg_indices, context, &
                                         symbol_index, slots, offset, error_msg)
        ! Column-major slot offset of a rank-n derived array element: the
        ! subscripts collapse to one linear element index, scaled by the number
        ! of i32 slots one element of the derived type occupies.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer, intent(in) :: slots
        type(lr_operand_desc_t), intent(out) :: offset
        type(lr_operand_desc_t) :: ext_r
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: sub_val, zero_based, term, acc, summed
        type(lr_operand_desc_t) :: lower64, lower32, extent64, extent32
        type(lr_operand_desc_t) :: stride32, next_stride32, scale32, elem_bytes
        type(lr_operand_desc_t) :: elem_slots
        integer :: rank, i

        rank = size(arg_indices)
        if (rank < 1) then
            error_msg = 'derived array element requires at least one subscript'
            return
        end if
        if (rank > 1) then
            if (context%symbols(symbol_index)%array_rank /= rank) then
                error_msg = 'derived array subscript rank does not match the '// &
                            'declared shape'
                return
            end if
        end if
        if (context%symbols(symbol_index)%is_allocatable) then
            stride32 = i32_immediate(context%session, 1_c_int64_t)
            do i = 1, rank
                call emit_alloc_desc_load_lower(context, &
                    context%symbols(symbol_index)%allocatable_descriptor_address, &
                    i, lower64, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i64_to_i32(context%session, lower64, lower32, &
                                                error_msg)) return
                call lower_i32_expression(arena, arg_indices(i), context, sub_val, &
                                          error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_i32_binary(context%session, LR_OP_SUB, sub_val, &
                        lower32, zero_based, error_msg)) return
                if (.not. emit_i32_binary(context%session, LR_OP_MUL, zero_based, &
                        stride32, term, error_msg)) return
                if (i == 1) then
                    acc = term
                else
                    if (.not. emit_i32_binary(context%session, LR_OP_ADD, acc, term, &
                            summed, error_msg)) return
                    acc = summed
                end if
                if (i < rank) then
                    call emit_alloc_desc_load_extent(context, &
                        context%symbols(symbol_index)%allocatable_descriptor_address, &
                        i, extent64, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_liric_i64_to_i32(context%session, extent64, &
                                                    extent32, error_msg)) return
                    if (.not. emit_i32_binary(context%session, LR_OP_MUL, stride32, &
                            extent32, next_stride32, error_msg)) return
                    stride32 = next_stride32
                end if
            end do
            if (context%symbols(symbol_index)%is_polymorphic) then
                if (.not. emit_i64_load_at(context%session, &
                    context%symbols(symbol_index)%allocatable_descriptor_address, &
                    int(ARRAY_DESCRIPTOR_ELEMENT_SIZE_OFFSET, c_int64_t), &
                    elem_bytes, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_LSHR, elem_bytes, &
                        i64_immediate(context%session, 2_c_int64_t), elem_slots, &
                        error_msg)) return
                if (.not. emit_liric_i64_to_i32(context%session, elem_slots, scale32, &
                                                error_msg)) return
            else
                scale32 = i32_immediate(context%session, int(slots, c_int64_t))
            end if
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, acc, scale32, &
                                      offset, error_msg)) return
            call set_empty(error_msg)
            return
        end if
        stride32 = i32_immediate(context%session, 1_c_int64_t)
        do i = 1, rank
            call derived_array_dimension_lower(context, symbol_index, i, &
                                               lower32, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i32_expression(arena, arg_indices(i), context, sub_val, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i32_binary(context%session, LR_OP_SUB, sub_val, &
                    lower32, zero_based, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, zero_based, &
                    stride32, term, error_msg)) return
            if (i == 1) then
                acc = term
            else
                if (.not. emit_i32_binary(context%session, LR_OP_ADD, acc, term, &
                        summed, error_msg)) return
                acc = summed
            end if
            if (i < rank) then
                ! A descriptor-bound dimension carries its extent at run time
                ! (#337): multiply the running stride by the extent read from
                ! the caller's descriptor. A compile-time dimension folds the
                ! same multiplication to an immediate, so one loop serves both.
                if (context%symbols(symbol_index)%has_runtime_descriptor .or. &
                    context%symbols(symbol_index)%has_runtime_dim_size(i)) then
                    call read_runtime_dim_extent(context, symbol_index, i, &
                                                ext_r, error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (.not. emit_i32_binary(context%session, LR_OP_MUL, &
                            stride32, &
                            ext_r, &
                            next_stride32, error_msg)) return
                    stride32 = next_stride32
                    cycle
                end if
                if (.not. emit_i32_binary(context%session, LR_OP_MUL, &
                        stride32, i32_immediate(context%session, &
                        int(context%symbols(symbol_index)%array_dim_sizes(i), &
                            c_int64_t)), next_stride32, error_msg)) return
                stride32 = next_stride32
            end if
        end do
        ! A polymorphic array dummy strides by the dynamic element type's size,
        ! which is only known at run time; every other derived array strides by
        ! its declared type's compile-time slot count (#422).
        if (context%symbols(symbol_index)%has_runtime_element_slots) then
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, acc, &
                    context%symbols(symbol_index)%runtime_element_slots, offset, &
                    error_msg)) return
            call set_empty(error_msg)
            return
        end if
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, acc, &
                i32_immediate(context%session, int(slots, c_int64_t)), offset, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine derived_array_slot_offset

    subroutine component_zero_based_index(arena, arg_indices, context, base_type, &
                                          comp_index, zero_based, error_msg, &
                                          access_index)
        ! Zero-based element index of a derived array component reference. A
        ! rank-2 fixed component uses its recorded leading extent; rank-3 and
        ! rank-4 allocatable components load all leading extents from the
        ! component descriptor and linearise in column-major order.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: base_type
        integer, intent(in) :: comp_index
        type(lr_operand_desc_t), intent(out) :: zero_based
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(in), optional :: access_index
        type(lr_operand_desc_t) :: sub_val, zeroed, first, second, third, fourth
        type(lr_operand_desc_t) :: scaled, next_scaled, term, accumulated
        type(lr_operand_desc_t) :: next_accumulated
        type(lr_operand_desc_t) :: desc_addr, extent1, extent2, extent3
        type(lr_operand_desc_t) :: extent_i32
        integer :: dim1, rank, i
        character(len=12) :: rank_text
        integer :: indices(4)

        rank = size(arg_indices)
        write (rank_text, '(I0)') rank
        if (rank < 1 .or. rank > 4) then
            error_msg = 'only rank-1 through rank-4 derived array components are '// &
                        'supported'
            return
        end if
        indices = 0
        indices(1:rank) = arg_indices
        do i = 1, rank
            call lower_i32_expression(arena, indices(i), context, sub_val, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i32_binary(context%session, LR_OP_SUB, sub_val, &
                    i32_immediate(context%session, 1_c_int64_t), zeroed, &
                    error_msg)) return
            select case (i)
            case (1)
                first = zeroed
            case (2)
                second = zeroed
            case (3)
                third = zeroed
            case (4)
                fourth = zeroed
            end select
        end do
        if (rank == 1) then
            zero_based = first
            call set_empty(error_msg)
            return
        end if
        dim1 = context%derived_types(base_type)%component_dim1(comp_index)
        if (dim1 <= 0 .and. rank == 2) then
            error_msg = 'rank-2 derived array component has no recorded shape'
            return
        end if
        if (rank > 2) then
            if (.not. component_is_alloc_array(context, base_type, comp_index)) then
                error_msg = 'rank-'//trim(rank_text)// &
                            ' derived array component has no recorded shape'
                return
            end if
            if (.not. present(access_index)) then
                error_msg = 'rank-'//trim(rank_text)// &
                            ' allocatable derived array component has no descriptor'
                return
            end if
            call alloc_array_component_descriptor(arena, access_index, context, &
                                                  desc_addr, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i64_load_at(context%session, desc_addr, 8_c_int64_t, &
                    extent1, error_msg)) return
            if (.not. emit_liric_i64_to_i32(context%session, extent1, extent_i32, &
                    error_msg)) return
            dim1 = 0
            scaled = extent_i32
        else
            scaled = i32_immediate(context%session, int(dim1, c_int64_t))
        end if
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, second, scaled, &
                term, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, first, term, &
                accumulated, error_msg)) return
        if (rank >= 3) then
            if (.not. emit_i64_load_at(context%session, desc_addr, 16_c_int64_t, &
                    extent2, error_msg)) return
            if (.not. emit_liric_i64_to_i32(context%session, extent2, extent_i32, &
                    error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, scaled, extent_i32, &
                    next_scaled, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, third, next_scaled, &
                    term, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_ADD, accumulated, term, &
                    next_accumulated, error_msg)) return
            scaled = next_scaled
            accumulated = next_accumulated
        end if
        if (rank == 4) then
            if (.not. emit_i64_load_at(context%session, desc_addr, 24_c_int64_t, &
                    extent3, error_msg)) return
            if (.not. emit_liric_i64_to_i32(context%session, extent3, extent_i32, &
                    error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, scaled, extent_i32, &
                    next_scaled, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, fourth, next_scaled, &
                    term, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_ADD, accumulated, term, &
                    next_accumulated, error_msg)) return
            accumulated = next_accumulated
        end if
        zero_based = accumulated
        call set_empty(error_msg)
    end subroutine component_zero_based_index

    subroutine define_derived_symbol(context, node, name, derived_type_index, &
                                     error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(declaration_node), intent(in) :: node
        character(len=*), intent(in) :: name
        integer, intent(in) :: derived_type_index
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: slot_count
        integer :: index

        index = find_symbol_compat(context, name)
        if (index > 0) then
            ! Re-declaring the pre-bound function result variable (result(p)
            ! with type(t) :: p inside the body) is a no-op; its storage is the
            ! caller-supplied hidden argument.
            if (context%symbols(index)%is_derived .and. &
                context%symbols(index)%derived_type_index == derived_type_index) then
                if (node%is_target) context%symbols(index)%is_target = .true.
                if (node%is_pointer) then
                    context%symbols(index)%is_pointer = .true.
                    context%symbols(index)%is_associated = .false.
                    if (declaration_is_class_pointer(node)) then
                        context%symbols(index)%is_class_pointer = .true.
                    end if
                end if
                call set_empty(error_msg)
                return
            end if
            ! Lazy executable references are seeded before the declaration
            ! walk.  FortFront may expose the constructor target as an
            ! integer-valued inferred expression at that stage, so the seed
            ! is only a name/value placeholder: it has no binding or storage.
            ! Upgrade that placeholder in place once the constructor reveals
            ! the derived layout.  Explicit declarations and procedure
            ! arguments remain conflicts here; silently changing either would
            ! hide a real redeclaration or ABI mismatch.
            if (.not. context%symbols(index)%is_derived .and. &
                .not. context%symbols(index)%has_binding .and. &
                .not. context%symbols(index)%is_parameter .and. &
                .not. context%symbols(index)%is_dummy_argument) then
                slot_count = total_component_slots(context, derived_type_index)
                context%symbols(index)%value_kind = VALUE_DERIVED
                context%symbols(index)%is_derived = .true.
                context%symbols(index)%derived_type_index = derived_type_index
                context%symbols(index)%array_size = slot_count
                if (node%is_pointer) then
                    context%symbols(index)%is_pointer = .true.
                    context%symbols(index)%is_associated = .false.
                end if
                if (declaration_is_class_pointer(node)) then
                    context%symbols(index)%is_class_pointer = .true.
                    call bind_class_allocatable_descriptor(context, index, &
                                                           derived_type_index, &
                                                           error_msg)
                    if (len_trim(error_msg) > 0) return
                end if
                if (node%is_target) then
                    context%symbols(index)%is_target = .true.
                end if
                if (node%is_pointer .and. .not. node%is_target) then
                    call set_empty(error_msg)
                    return
                end if
                if (.not. emit_i32_array_alloca(context%session, slot_count, &
                        context%symbols(index)%element_address, error_msg)) then
                    error_msg = 'derived_alloca['//trim(name)//']: '//error_msg
                    return
                end if
                if (node%is_target) then
                    context%symbols(index)%address = &
                        context%symbols(index)%element_address
                    context%symbols(index)%has_address = .true.
                    context%symbols(index)%is_reference = .true.
                end if
                call init_derived_component_defaults(context, index, &
                                                     derived_type_index, error_msg)
                if (len_trim(error_msg) > 0) return
                call set_empty(error_msg)
                return
            end if
            ! A derived dummy: the parameter pointer is the base address of the
            ! caller's derived storage; component access reads through it.
            if (context%symbols(index)%is_parameter .and. &
                .not. context%symbols(index)%is_derived) then
                context%symbols(index)%value_kind = VALUE_DERIVED
                context%symbols(index)%is_derived = .true.
                context%symbols(index)%derived_type_index = derived_type_index
                context%symbols(index)%array_size = &
                    total_component_slots(context, derived_type_index)
                if (node%is_pointer) then
                    context%symbols(index)%is_pointer = .true.
                    context%symbols(index)%is_associated = .true.
                end if
                if (node%is_target) context%symbols(index)%is_target = .true.
                if (declaration_is_class_polymorphic(node)) then
                    ! class(t) dummy: the parameter pointer is the caller's
                    ! borrowed scalar class descriptor, not the storage. Take
                    ! the storage from its data field and keep the address of
                    ! its dynamic type field so the identity travels onwards.
                    call bind_class_dummy_descriptor(context, index, &
                                                     derived_type_index, error_msg)
                    return
                end if
                context%symbols(index)%element_address = &
                    context%symbols(index)%address
                call set_empty(error_msg)
                return
            end if
            error_msg = 'duplicate derived type declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)

        slot_count = total_component_slots(context, derived_type_index)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_DERIVED
        context%symbols(index)%is_derived = .true.
        context%symbols(index)%derived_type_index = derived_type_index
        context%symbols(index)%array_size = slot_count

        if (node%is_pointer) then
            context%symbols(index)%is_pointer = .true.
            context%symbols(index)%is_associated = .false.
        end if
        if (declaration_is_class_pointer(node)) then
            context%symbols(index)%is_class_pointer = .true.
            call bind_class_allocatable_descriptor(context, index, derived_type_index, &
                                                   error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        if (node%is_target) context%symbols(index)%is_target = .true.

        ! A plain scalar derived pointer has no instance storage until `p => t`.
        ! Keep the type/layout metadata so component references can use the
        ! target's adopted element-address array after association.
        if (node%is_pointer .and. .not. node%is_target) then
            context%symbol_count = index
            call set_empty(error_msg)
            return
        end if

        if (.not. emit_i32_array_alloca(context%session,  &
            slot_count, context%symbols(index)%element_address, &
            error_msg)) then
            error_msg = 'derived_alloca['//trim(name)//']: '//error_msg
            return
        end if

        if (node%is_target) then
            context%symbols(index)%address = context%symbols(index)%element_address
            context%symbols(index)%has_address = .true.
            context%symbols(index)%is_reference = .true.
        end if

        call init_derived_component_defaults(context, index, derived_type_index, &
                                             error_msg)
        if (len_trim(error_msg) > 0) return

        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_derived_symbol

    subroutine derived_component_element_address(arena, access_index, &
            sub_index, context, addr, error_msg, comp_kind)
        ! Address of obj%comp(i): slot = start_slot(comp) + (i - 1) * width,
        ! where width is the per-element i32-slot span of the component kind
        ! (2 for f64, 1 otherwise). access_index points to the
        ! component_access node (obj%comp); the enclosing subscript supplies
        ! sub_index. comp_kind returns the element value kind so the caller
        ! can pick a matching load/store width.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index
        integer, intent(in) :: sub_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(out), optional :: comp_kind
        integer :: symbol_index, type_index, component_index, width
        character(len=:), allocatable :: comp_name
        type(lr_operand_desc_t) :: sub_val, zero_based, scaled
        type(lr_operand_desc_t) :: slot64, byte_offset

        if (present(comp_kind)) comp_kind = VALUE_I32
        if (component_access_is_derived_array(arena, access_index, context)) then
            call derived_array_component_element_address(arena, access_index, &
                sub_index, context, addr, error_msg, comp_kind)
            return
        end if
        call resolve_component_ref(arena, access_index, context, symbol_index, &
                                   type_index, component_index, comp_name, error_msg)
        if (len_trim(error_msg) > 0) return
        if (component_is_alloc_array(context, type_index, component_index)) then
            if (component_alloc_rank_at(context, type_index, component_index) /= 1) then
                error_msg = 'single-index access does not match allocatable component rank'
                return
            end if
            if (present(comp_kind)) &
                comp_kind = component_kind(context, type_index, component_index)
            if (component_kind(context, type_index, component_index) == &
                    VALUE_CHARACTER) then
                error_msg = 'character allocatable array component element access '// &
                            'is not supported'
                return
            end if
            call alloc_array_component_element_address(arena, access_index, &
                sub_index, context, &
                component_kind(context, type_index, component_index), addr, &
                error_msg)
            return
        end if
        if (symbol_index <= 0) then
            ! Fixed-size array components address through one symbol's flat slot
            ! block, which an element or nested base does not provide.
            error_msg = 'fixed-size array component requires a plain derived '// &
                        'variable base: '//trim(comp_name)
            return
        end if
        call resolve_array_component(arena, access_index, context, symbol_index, &
                                     type_index, component_index, error_msg)
        if (len_trim(error_msg) > 0) return
        if (component_kind(context, type_index, component_index) == &
                VALUE_CHARACTER) then
            error_msg = 'character array component element access is not supported'
            return
        end if
        if (present(comp_kind)) &
            comp_kind = component_kind(context, type_index, component_index)
        width = component_slot_width(context, type_index, component_index)

        call lower_i32_expression(arena, sub_index, context, sub_val, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, sub_val, &
                i32_immediate(context%session, 1_c_int64_t), zero_based, &
                error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, zero_based, &
                i32_immediate(context%session, int(width, c_int64_t)), scaled, &
                error_msg)) return
        call component_slot_address(context, symbol_index, type_index, &
                                    component_index, scaled, addr, error_msg)
    end subroutine derived_component_element_address

    subroutine alloc_array_component_descriptor(arena, access_index, context, &
                                                desc_addr, error_msg)
        ! Inline descriptor base address of a rank-1 allocatable array component
        ! (obj%comp): the component's start slot in the instance storage. The
        ! data pointer lives at byte 0, the i64 element extent at byte 8.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: desc_addr
        character(len=:), allocatable, intent(out) :: error_msg

        if (.not. node_exists(arena, access_index)) then
            error_msg = 'allocatable array component base is not an AST node'
            return
        end if
        select type (acc => arena%entries(access_index)%node)
        type is (component_access_node)
            call lower_derived_component_address(arena, acc, context, desc_addr, &
                error_msg, 'allocatable array component')
        class default
            error_msg = 'allocatable array component requires obj%comp form'
        end select
    end subroutine alloc_array_component_descriptor

    subroutine alloc_array_component_element_address(arena, access_index, &
            sub_index, context, comp_kind, addr, error_msg)
        ! Runtime element address of obj%comp(i) for a rank-1 allocatable array
        ! component: load the data pointer, then offset by (i - 1) * elem_size.
        ! The lower bound is 1.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index
        integer, intent(in) :: sub_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr
        type(lr_operand_desc_t) :: idx_i32, zero_based, idx_i64, byte_offset

        call alloc_array_component_descriptor(arena, access_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, desc_addr, data_ptr, error_msg)) &
            return
        call lower_i32_expression(arena, sub_index, context, idx_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx_i32, &
                i32_immediate(context%session, 1_c_int64_t), zero_based, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero_based, idx_i64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx_i64, &
                i64_immediate(context%session, allocatable_elem_size(comp_kind)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                addr, error_msg)) return
        call set_empty(error_msg)
    end subroutine alloc_array_component_element_address

    subroutine alloc_array_component_element_address_2d(arena, access_index, &
            sub_index1, sub_index2, context, comp_kind, addr, error_msg)
        ! Runtime element address of obj%comp(i,j) for a rank-2 intrinsic
        ! allocatable component. The descriptor stores the leading extent at
        ! byte 8; indices are one-based and linearise in column-major order.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index, sub_index1, sub_index2
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr
        type(lr_operand_desc_t) :: idx1, idx2, zero1, zero2
        type(lr_operand_desc_t) :: idx1_i64, idx2_i64, extent1
        type(lr_operand_desc_t) :: column_offset, linear_index, byte_offset

        call alloc_array_component_descriptor(arena, access_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, desc_addr, data_ptr, error_msg)) &
            return
        call lower_i32_expression(arena, sub_index1, context, idx1, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, sub_index2, context, idx2, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx1, &
                i32_immediate(context%session, 1_c_int64_t), zero1, error_msg)) &
            return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx2, &
                i32_immediate(context%session, 1_c_int64_t), zero2, error_msg)) &
            return
        if (.not. emit_liric_i32_to_i64(context%session, zero1, idx1_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero2, idx2_i64, &
                error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 8_c_int64_t, &
                extent1, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx2_i64, extent1, &
                column_offset, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, idx1_i64, &
                column_offset, linear_index, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, linear_index, &
                i64_immediate(context%session, &
                    int(allocatable_elem_size(comp_kind), c_int64_t)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                addr, error_msg)) return
        call set_empty(error_msg)
    end subroutine alloc_array_component_element_address_2d

    subroutine alloc_array_component_element_address_3d(arena, access_index, &
            sub_index1, sub_index2, sub_index3, context, comp_kind, addr, error_msg)
        ! Runtime element address of obj%comp(i,j,k) for a rank-3 intrinsic
        ! allocatable component. The inline descriptor stores extents at byte 8,
        ! 16, and 24; the data is contiguous in Fortran column-major order.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index, sub_index1, sub_index2, sub_index3
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr
        type(lr_operand_desc_t) :: idx1, idx2, idx3, zero1, zero2, zero3
        type(lr_operand_desc_t) :: idx1_i64, idx2_i64, idx3_i64
        type(lr_operand_desc_t) :: extent1, extent2, column2, plane_stride, plane_offset
        type(lr_operand_desc_t) :: linear_index, linear_with_plane, byte_offset

        call alloc_array_component_descriptor(arena, access_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, desc_addr, data_ptr, error_msg)) &
            return
        call lower_i32_expression(arena, sub_index1, context, idx1, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, sub_index2, context, idx2, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, sub_index3, context, idx3, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx1, &
                i32_immediate(context%session, 1_c_int64_t), zero1, error_msg)) &
            return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx2, &
                i32_immediate(context%session, 1_c_int64_t), zero2, error_msg)) &
            return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx3, &
                i32_immediate(context%session, 1_c_int64_t), zero3, error_msg)) &
            return
        if (.not. emit_liric_i32_to_i64(context%session, zero1, idx1_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero2, idx2_i64, &
                error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero3, idx3_i64, &
                error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 8_c_int64_t, &
                extent1, error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 16_c_int64_t, &
                extent2, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx2_i64, extent1, &
                column2, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, idx1_i64, column2, &
                linear_index, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, extent1, extent2, &
                plane_stride, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx3_i64, plane_stride, &
                plane_offset, error_msg)) return
        ! Do not use linear_index as both an input and the output of the LIR
        ! operation. emit_i64_binary has an INTENT(OUT) result, so passing the
        ! same descriptor as an input aliases an output argument and can erase
        ! the input before the LIR instruction is formed. The rank-3 component
        ! path then computed the wrong element address (most visibly for
        ! logical components).
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, linear_index, &
                plane_offset, linear_with_plane, error_msg)) return
        linear_index = linear_with_plane
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, linear_index, &
                i64_immediate(context%session, &
                    int(allocatable_elem_size(comp_kind), c_int64_t)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                addr, error_msg)) return
        call set_empty(error_msg)
    end subroutine alloc_array_component_element_address_3d

    subroutine alloc_array_component_element_address_4d(arena, access_index, &
            sub_index1, sub_index2, sub_index3, sub_index4, context, comp_kind, &
            addr, error_msg)
        ! Runtime element address of obj%comp(i,j,k,l) for a rank-4 intrinsic
        ! allocatable component. The inline descriptor stores extents at byte
        ! 8, 16, 24, and 32; data is contiguous in Fortran column-major order.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index, sub_index1, sub_index2, sub_index3
        integer, intent(in) :: sub_index4
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr
        type(lr_operand_desc_t) :: idx1, idx2, idx3, idx4, zero1, zero2, zero3, zero4
        type(lr_operand_desc_t) :: idx1_i64, idx2_i64, idx3_i64, idx4_i64
        type(lr_operand_desc_t) :: extent1, extent2, extent3
        type(lr_operand_desc_t) :: column2, plane_stride, plane_offset, hyper_stride
        type(lr_operand_desc_t) :: hyper_offset, linear_index, linear_with_hyper
        type(lr_operand_desc_t) :: byte_offset

        call alloc_array_component_descriptor(arena, access_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, desc_addr, data_ptr, error_msg)) &
            return
        call lower_i32_expression(arena, sub_index1, context, idx1, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, sub_index2, context, idx2, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, sub_index3, context, idx3, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i32_expression(arena, sub_index4, context, idx4, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx1, &
                i32_immediate(context%session, 1_c_int64_t), zero1, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx2, &
                i32_immediate(context%session, 1_c_int64_t), zero2, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx3, &
                i32_immediate(context%session, 1_c_int64_t), zero3, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, idx4, &
                i32_immediate(context%session, 1_c_int64_t), zero4, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero1, idx1_i64, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero2, idx2_i64, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero3, idx3_i64, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, zero4, idx4_i64, error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 8_c_int64_t, &
                extent1, error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 16_c_int64_t, &
                extent2, error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 24_c_int64_t, &
                extent3, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx2_i64, extent1, &
                column2, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, idx1_i64, column2, &
                linear_index, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, extent1, extent2, &
                plane_stride, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx3_i64, plane_stride, &
                plane_offset, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, linear_index, &
                plane_offset, linear_with_hyper, error_msg)) return
        linear_index = linear_with_hyper
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, plane_stride, extent3, &
                hyper_stride, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, idx4_i64, hyper_stride, &
                hyper_offset, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, linear_index, &
                hyper_offset, linear_with_hyper, error_msg)) return
        linear_index = linear_with_hyper
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, linear_index, &
                i64_immediate(context%session, &
                    int(allocatable_elem_size(comp_kind), c_int64_t)), &
                byte_offset, error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                addr, error_msg)) return
        call set_empty(error_msg)
    end subroutine alloc_array_component_element_address_4d

    subroutine lower_alloc_array_component_size(arena, arg_index, context, value, &
                                                handled, error_msg, dim_index)
        ! size(obj%comp[,dim]) for a rank-1/rank-2/rank-3/rank-4 intrinsic allocatable array
        ! component. The descriptor stores extents at byte 8, 16, ...; without
        ! DIM the extents are multiplied. Leaves handled .false. for any other
        ! argument.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(in), optional :: dim_index
        type(lr_operand_desc_t) :: desc_addr, extent_i64, extent2_i64, extent3_i64
        type(lr_operand_desc_t) :: extent4_i64
        type(lr_operand_desc_t) :: total_i64, product_i64, product12_i64, product123_i64
        integer :: symbol_index, type_index, component_index, rank
        integer(c_int64_t) :: dim_value
        character(len=:), allocatable :: component_name

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, arg_index)) return
        select type (arg => arena%entries(arg_index)%node)
        type is (component_access_node)
            if (.not. component_access_is_alloc_array(arena, arg, context)) return
            call resolve_component_ref(arena, arg_index, context, symbol_index, &
                                       type_index, component_index, component_name, &
                                       error_msg)
            if (len_trim(error_msg) > 0) return
            rank = component_alloc_rank_at(context, type_index, component_index)
            if (rank < 1 .or. rank > 4) return
            call alloc_array_component_descriptor(arena, arg_index, context, &
                                                  desc_addr, error_msg)
            if (len_trim(error_msg) > 0) return
            if (present(dim_index)) then
                if (dim_index > 0) then
                    call eval_i32_constant(arena, dim_index, context, dim_value, &
                                           error_msg)
                    if (len_trim(error_msg) > 0) return
                    if (dim_value < 1_c_int64_t .or. &
                            dim_value > int(rank, c_int64_t)) then
                        error_msg = 'size dim out of range for allocatable component: '// &
                            trim(component_name)
                        return
                    end if
                else
                    dim_value = 1_c_int64_t
                end if
            else
                dim_value = 1_c_int64_t
            end if
            if (.not. emit_i64_load_at(context%session, desc_addr, 8_c_int64_t, &
                    extent_i64, error_msg)) return
            if (present(dim_index)) then
                if (dim_index > 0) then
                    if (dim_value == 2_c_int64_t) then
                        if (.not. emit_i64_load_at(context%session, desc_addr, &
                                16_c_int64_t, extent_i64, error_msg)) return
                    else if (dim_value == 3_c_int64_t) then
                        if (.not. emit_i64_load_at(context%session, desc_addr, &
                                24_c_int64_t, extent_i64, error_msg)) return
                    else if (dim_value == 4_c_int64_t) then
                        if (.not. emit_i64_load_at(context%session, desc_addr, &
                                32_c_int64_t, extent_i64, error_msg)) return
                    end if
                else
                    total_i64 = extent_i64
                    if (rank >= 2) then
                        if (.not. emit_i64_load_at(context%session, desc_addr, &
                                16_c_int64_t, extent2_i64, error_msg)) return
                        if (.not. emit_i64_binary(context%session, LR_OP_MUL, &
                                total_i64, extent2_i64, product_i64, error_msg)) return
                        total_i64 = product_i64
                        if (rank == 3) then
                            if (.not. emit_i64_load_at(context%session, desc_addr, &
                                    24_c_int64_t, extent3_i64, error_msg)) return
                            if (.not. emit_i64_binary(context%session, LR_OP_MUL, &
                                    total_i64, extent3_i64, product12_i64, error_msg)) return
                            total_i64 = product12_i64
                        else if (rank == 4) then
                            if (.not. emit_i64_load_at(context%session, desc_addr, &
                                    24_c_int64_t, extent3_i64, error_msg)) return
                            if (.not. emit_i64_binary(context%session, LR_OP_MUL, &
                                    total_i64, extent3_i64, product12_i64, error_msg)) return
                            total_i64 = product12_i64
                            if (.not. emit_i64_load_at(context%session, desc_addr, &
                                    32_c_int64_t, extent4_i64, error_msg)) return
                            if (.not. emit_i64_binary(context%session, LR_OP_MUL, &
                                    total_i64, extent4_i64, product123_i64, error_msg)) return
                            total_i64 = product123_i64
                        end if
                    end if
                    extent_i64 = total_i64
                end if
            else
                total_i64 = extent_i64
                if (rank >= 2) then
                    if (.not. emit_i64_load_at(context%session, desc_addr, &
                            16_c_int64_t, extent2_i64, error_msg)) return
                    if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                            extent2_i64, product_i64, error_msg)) return
                    total_i64 = product_i64
                    if (rank == 3) then
                        if (.not. emit_i64_load_at(context%session, desc_addr, &
                                24_c_int64_t, extent3_i64, error_msg)) return
                        if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                                extent3_i64, product12_i64, error_msg)) return
                        total_i64 = product12_i64
                    else if (rank == 4) then
                        if (.not. emit_i64_load_at(context%session, desc_addr, &
                                24_c_int64_t, extent3_i64, error_msg)) return
                        if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                                extent3_i64, product12_i64, error_msg)) return
                        total_i64 = product12_i64
                        if (.not. emit_i64_load_at(context%session, desc_addr, &
                                32_c_int64_t, extent4_i64, error_msg)) return
                        if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                                extent4_i64, product123_i64, error_msg)) return
                        total_i64 = product123_i64
                    end if
                end if
                extent_i64 = total_i64
            end if
            if (.not. emit_liric_i64_to_i32(context%session, extent_i64, value, &
                    error_msg)) return
            handled = .true.
        end select
    end subroutine lower_alloc_array_component_size

    subroutine lower_fixed_char_component_size(arena, array_index, dim_index, &
                                               context, value, handled, error_msg)
        ! Lower size(obj%comp) for a fixed-length character array component.
        ! Its metadata stores the element extent in component_array_size and
        ! uses component_dim1 as the array marker; scalar character components
        ! retain their packed slot-count representation.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: array_index, dim_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index, type_index, component_index
        integer(c_int64_t) :: dim_value
        character(len=:), allocatable :: component_name

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, array_index)) return
        select type (arg => arena%entries(array_index)%node)
        type is (component_access_node)
            call resolve_component_ref(arena, array_index, context, &
                                       symbol_index, type_index, component_index, &
                                       component_name, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. component_is_fixed_char_array(context, type_index, &
                                                    component_index)) return
            if (dim_index > 0) then
                call eval_i32_constant(arena, dim_index, context, &
                                       dim_value, error_msg)
                if (len_trim(error_msg) > 0) return
                if (dim_value /= 1_c_int64_t) then
                    error_msg = 'size dim out of range for: '//trim(component_name)
                    return
                end if
            end if
            value = i32_immediate(context%session, int(context%derived_types( &
                type_index)%component_array_size(component_index), c_int64_t))
            handled = .true.
        end select
    end subroutine lower_fixed_char_component_size

    subroutine resolve_component_ref(arena, access_index, context, symbol_index, &
                                     type_index, component_index, comp_name, &
                                     error_msg)
        ! Resolve obj%comp to (symbol, type, component) indices and the component
        ! name, without applying the fixed-size-array gates. The base must be a
        ! plain derived variable.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: symbol_index, type_index, component_index
        character(len=:), allocatable, intent(out) :: comp_name
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: base_name
        integer :: base_index

        symbol_index = 0
        type_index = 0
        component_index = 0
        if (.not. node_exists(arena, access_index)) then
            error_msg = 'component element base is not an AST node'
            return
        end if
        select type (acc => arena%entries(access_index)%node)
        type is (component_access_node)
            base_index = acc%base_expr_index
            comp_name = acc%component_name
        class default
            error_msg = 'array component access requires obj%comp(i) form'
            return
        end select

        if (is_identifier(arena, base_index)) then
            call component_base_name(arena, base_index, base_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = find_symbol_compat(context, base_name)
            if (symbol_index <= 0) then
                error_msg = 'component base was not declared: '//trim(base_name)
                return
            end if
            if (.not. context%symbols(symbol_index)%is_derived) then
                error_msg = 'component base is not a derived type: '// &
                            trim(base_name)
                return
            end if
            type_index = context%symbols(symbol_index)%derived_type_index
        else
            ! The owning instance is a derived-array element arr(i) or a nested
            ! component x%c rather than a plain symbol. Its declared type still
            ! resolves statically; symbol_index stays 0 so the flat-slot
            ! addressing path (which needs one symbol base) rejects it and the
            ! pointer-based path takes over.
            type_index = component_base_type_index(arena, base_index, context)
            if (type_index <= 0) then
                error_msg = 'component base is not a derived type'
                return
            end if
        end if
        component_index = find_derived_component(context, type_index, comp_name)
        if (component_index <= 0) then
            error_msg = 'component is not declared for type '// &
                trim(context%derived_types(type_index)%name)//': '//trim(comp_name)
            return
        end if
        call set_empty(error_msg)
    end subroutine resolve_component_ref

    subroutine resolve_array_component(arena, access_index, context, symbol_index, &
                                       type_index, component_index, error_msg)
        ! Resolve obj%comp to (symbol, type, component) indices, requiring comp to
        ! be a fixed-size array component of the base derived variable.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: symbol_index, type_index, component_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: comp_name

        call resolve_component_ref(arena, access_index, context, symbol_index, &
                                   type_index, component_index, comp_name, error_msg)
        if (len_trim(error_msg) > 0) return
        if (component_is_alloc_array(context, type_index, component_index)) then
            error_msg = 'component is an allocatable array: '//trim(comp_name)
            return
        end if
        if (component_kind(context, type_index, component_index) == &
            VALUE_CHARACTER) then
            if (.not. component_is_fixed_char_array(context, type_index, &
                                                    component_index)) then
                ! A scalar character component reuses component_array_size as
                ! its slot count, so it is not an intrinsic array.
                error_msg = 'component is not an array: '//trim(comp_name)
                return
            end if
        else if (context%derived_types(type_index)%component_array_size(component_index) &
                 <= 1) then
            error_msg = 'component is not an array: '//trim(comp_name)
            return
        end if
        call set_empty(error_msg)
    end subroutine resolve_array_component

    subroutine resolve_derived_array_component(arena, access_index, context, &
                                                symbol_index, type_index, &
                                                component_index, error_msg)
        ! Resolve a scalar component projected across a fixed-size derived array,
        ! such as arr%i. The projection is an array view whose element stride is
        ! the complete derived instance size, not the scalar component width.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: symbol_index, type_index, component_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: component_name

        call resolve_component_ref(arena, access_index, context, symbol_index, &
                                   type_index, component_index, component_name, &
                                   error_msg)
        if (len_trim(error_msg) > 0) return
        if (symbol_index <= 0) then
            error_msg = 'derived array component requires a plain array base'
            return
        end if
        if (.not. context%symbols(symbol_index)%is_array) then
            error_msg = 'derived array component base is not an array'
            return
        end if
        if (context%symbols(symbol_index)%array_rank < 1) then
            error_msg = 'derived array component base has no array rank'
            return
        end if
        if (component_is_alloc_array(context, type_index, component_index)) then
            error_msg = 'derived array component projection does not support '// &
                        'allocatable components'
            return
        end if
        if (context%derived_types(type_index)%component_type_index(component_index) &
            > 0) then
            error_msg = 'derived array component projection requires a scalar '// &
                        'intrinsic component'
            return
        end if
        if (context%derived_types(type_index)%component_array_size(component_index) &
            /= 1) then
            error_msg = 'derived array component projection requires a scalar '// &
                        'component'
            return
        end if
        call set_empty(error_msg)
    end subroutine resolve_derived_array_component

    logical function component_access_is_derived_array(arena, access_index, &
                                                       context) result(is_projection)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index
        type(lowering_context_t), intent(in) :: context
        integer :: symbol_index, type_index, component_index
        character(len=:), allocatable :: err

        is_projection = .false.
        call resolve_derived_array_component(arena, access_index, context, &
                                             symbol_index, type_index, &
                                             component_index, err)
        if (len_trim(err) == 0) is_projection = .true.
    end function component_access_is_derived_array

    integer function derived_array_component_extent(context, symbol_index) &
            result(extent)
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: symbol_index
        integer :: dim

        extent = 1
        do dim = 1, context%symbols(symbol_index)%array_rank
            extent = extent * context%symbols(symbol_index)%array_dim_sizes(dim)
        end do
    end function derived_array_component_extent

    subroutine derived_array_component_address_at(context, symbol_index, &
            type_index, component_index, linear_index, addr, error_msg)
        ! Address one element of arr%component, where linear_index is already a
        ! zero-based column-major element index of the derived array.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, type_index, component_index
        type(lr_operand_desc_t), intent(in) :: linear_index
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: scaled, slot
        integer :: slots, start_slot

        slots = total_component_slots(context, type_index)
        start_slot = component_start_slot(context, type_index, component_index)
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, linear_index, &
                i32_immediate(context%session, int(slots, c_int64_t)), scaled, &
                error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, scaled, &
                i32_immediate(context%session, int(start_slot, c_int64_t)), slot, &
                error_msg)) return
        if (.not. emit_i32_array_element_addr(context%session, &
                context%symbols(symbol_index)%array_size, &
                context%symbols(symbol_index)%element_address, slot, addr, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine derived_array_component_address_at

    subroutine derived_array_component_element_address(arena, access_index, &
            sub_index, context, addr, error_msg, comp_kind)
        ! Address arr%component(i) for a rank-1 derived-array projection.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index, sub_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(out), optional :: comp_kind
        integer :: symbol_index, type_index, component_index, lower
        type(lr_operand_desc_t) :: sub_value, zero_based

        if (present(comp_kind)) comp_kind = VALUE_I32
        call resolve_derived_array_component(arena, access_index, context, &
                                             symbol_index, type_index, &
                                             component_index, error_msg)
        if (len_trim(error_msg) > 0) return
        if (context%symbols(symbol_index)%array_rank /= 1) then
            error_msg = 'derived array component element access supports rank 1 only'
            return
        end if
        if (present(comp_kind)) comp_kind = component_kind(context, type_index, &
                                                            component_index)
        call lower_i32_expression(arena, sub_index, context, sub_value, error_msg)
        if (len_trim(error_msg) > 0) return
        lower = context%symbols(symbol_index)%array_dim_lowers(1)
        if (.not. emit_i32_binary(context%session, LR_OP_SUB, sub_value, &
                i32_immediate(context%session, int(lower, c_int64_t)), zero_based, &
                error_msg)) return
        call derived_array_component_address_at(context, symbol_index, type_index, &
            component_index, zero_based, addr, error_msg)
    end subroutine derived_array_component_element_address

    subroutine load_derived_array_component_linear(context, symbol_index, &
            type_index, component_index, linear_index, value, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, type_index, component_index
        integer, intent(in) :: linear_index
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr, linear
        integer :: comp_kind

        comp_kind = component_kind(context, type_index, component_index)
        linear = i32_immediate(context%session, int(linear_index, c_int64_t))
        call derived_array_component_address_at(context, symbol_index, type_index, &
            component_index, linear, addr, error_msg)
        if (len_trim(error_msg) > 0) return
        call emit_typed_component_load(context, comp_kind, addr, value, error_msg)
    end subroutine load_derived_array_component_linear

    subroutine component_slot_address(context, symbol_index, type_index, &
                                      component_index, element_offset, addr, &
                                      error_msg)
        ! Element address inside a fixed-size array component: the component's
        ! start slot plus element_offset (already scaled by the element width).
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, type_index, component_index
        type(lr_operand_desc_t), intent(in) :: element_offset
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: slot

        if (.not. emit_i32_binary(context%session, LR_OP_ADD, element_offset, &
                i32_immediate(context%session, &
                    int(component_start_slot(context, type_index, component_index), &
                        c_int64_t)), slot, error_msg)) return
        if (.not. emit_i32_array_element_addr(context%session, &
                total_component_slots(context, type_index), &
                context%symbols(symbol_index)%element_address, slot, addr, &
                error_msg)) then
            error_msg = 'component_element_gep: '//error_msg
            return
        end if
        call set_empty(error_msg)
    end subroutine component_slot_address

    subroutine component_element_address_at(context, symbol_index, type_index, &
                                            component_index, zero_based, addr, &
                                            error_msg)
        ! Element address for a compile-time linear index (0-based) into a
        ! fixed-size array component.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index, type_index, component_index
        integer, intent(in) :: zero_based
        type(lr_operand_desc_t), intent(out) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: width

        width = component_slot_width(context, type_index, component_index)
        call component_slot_address(context, symbol_index, type_index, &
            component_index, &
            i32_immediate(context%session, int(zero_based * width, c_int64_t)), &
            addr, error_msg)
    end subroutine component_element_address_at

    subroutine lower_derived_component_element_assignment(arena, node, target, &
                                                          context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(call_or_subscript_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, addr
        integer :: comp_kind, base_type, comp_index, base_symbol
        type(lr_operand_desc_t) :: base_address
        character(len=:), allocatable :: base_error
        logical :: scalar_wrapper

        scalar_wrapper = .not. allocated(target%arg_indices)
        if (.not. scalar_wrapper) scalar_wrapper = size(target%arg_indices) == 0
        if (scalar_wrapper) then
            ! FortFront may retain a scalar component designator in a
            ! call_or_subscript wrapper.  There is no element index in that
            ! shape; unwrap the component before the generic scalar fallback
            ! mistakes its derived RHS for an integer expression.
            select type (base => arena%entries(target%base_expr_index)%node)
            type is (component_access_node)
                if (component_access_is_polymorphic(arena, base, context)) then
                    call resolve_component_base(arena, base%base_expr_index, context, &
                        base_symbol, base_type, base_address, base_error)
                    if (len_trim(base_error) > 0) base_type = 0
                    comp_index = 0
                    if (base_type > 0) comp_index = find_derived_component(context, &
                        base_type, base%component_name)
                    if (base_type > 0 .and. comp_index > 0) then
                        call lower_polymorphic_component_assignment(arena, node, &
                            base, context, base_type, comp_index, error_msg)
                        return
                    end if
                end if
            end select
            call unsupported_feature_error('derived component element', &
                node%line, node%column, 'only rank-1 through rank-4 array component '// &
                'access is supported', error_msg)
            return
        end if
        if (size(target%arg_indices) < 1 .or. size(target%arg_indices) > 4) then
            call unsupported_feature_error('derived component element', &
                node%line, node%column, 'only rank-1 through rank-4 array component '// &
                'access is supported', error_msg)
            return
        end if
        if (size(target%arg_indices) >= 2) then
            select type (base => arena%entries(target%base_expr_index)%node)
            type is (component_access_node)
                if (.not. component_access_is_alloc_array(arena, base, context)) then
                    error_msg = 'multi-index component element access requires a matching '// &
                                'intrinsic allocatable component'
                    return
                end if
                base_type = component_base_type_index(arena, base%base_expr_index, &
                                                      context)
                comp_index = 0
                if (base_type > 0) comp_index = find_derived_component(context, &
                    base_type, base%component_name)
                comp_kind = derived_component_access_kind(arena, base, context)
                if (size(target%arg_indices) == 2) then
                    if (component_alloc_rank_at(context, base_type, comp_index) /= 2) then
                        error_msg = 'rank-2 subscript does not match component rank'
                        return
                    end if
                    call alloc_array_component_element_address_2d(arena, &
                        target%base_expr_index, target%arg_indices(1), &
                        target%arg_indices(2), context, comp_kind, addr, error_msg)
                else if (size(target%arg_indices) == 3) then
                    if (component_alloc_rank_at(context, base_type, comp_index) /= 3) then
                        error_msg = 'rank-3 subscript does not match component rank'
                        return
                    end if
                    call alloc_array_component_element_address_3d(arena, &
                        target%base_expr_index, target%arg_indices(1), &
                        target%arg_indices(2), target%arg_indices(3), context, &
                        comp_kind, addr, error_msg)
                else
                    if (component_alloc_rank_at(context, base_type, comp_index) /= 4) then
                        error_msg = 'rank-4 subscript does not match component rank'
                        return
                    end if
                    call alloc_array_component_element_address_4d(arena, &
                        target%base_expr_index, target%arg_indices(1), &
                        target%arg_indices(2), target%arg_indices(3), &
                        target%arg_indices(4), context, comp_kind, addr, error_msg)
                end if
            class default
                error_msg = 'multi-index component element access requires obj%component'
                return
            end select
        else
            select type (base => arena%entries(target%base_expr_index)%node)
            type is (component_access_node)
                if (component_access_is_polymorphic(arena, base, context)) then
                    call resolve_component_base(arena, base%base_expr_index, context, &
                        base_symbol, base_type, base_address, base_error)
                    if (len_trim(base_error) > 0) base_type = 0
                    comp_index = 0
                    if (base_type > 0) comp_index = find_derived_component(context, &
                        base_type, base%component_name)
                    if (base_type > 0) then
                        if (comp_index > 0) then
                            call lower_polymorphic_component_assignment(arena, node, &
                                base, context, base_type, comp_index, error_msg)
                            return
                        end if
                    end if
                end if
            end select
            call derived_component_element_address(arena, target%base_expr_index, &
                target%arg_indices(1), context, addr, error_msg, comp_kind)
        end if
        if (len_trim(error_msg) > 0) return
        call lower_component_rhs_value(arena, node%value_index, comp_kind, &
                                       context, value, error_msg)
        if (len_trim(error_msg) > 0) return
        call emit_typed_component_store(context, comp_kind, value, addr, error_msg)
    end subroutine lower_derived_component_element_assignment

    subroutine method_call_info(arena, node, context, base_var_index, &
                                impl_name, pass_name, found, error_msg, &
                                receiver_symbol, binding_slot, receiver_type)
        ! For obj%m(args): resolve m to its bound implementation via obj's
        ! derived type, returning the base variable's node index, the
        ! implementation name, and the pass(name) dummy (empty for default pass).
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer, intent(out) :: base_var_index
        character(len=:), allocatable, intent(out) :: impl_name
        character(len=:), allocatable, intent(out) :: pass_name
        logical, intent(out) :: found
        character(len=:), allocatable, intent(out) :: error_msg
        integer, intent(out), optional :: receiver_symbol
        integer, intent(out), optional :: binding_slot
        integer, intent(out), optional :: receiver_type
        character(len=:), allocatable :: var_name, method_name
        integer :: symbol_index, type_index, b
        logical :: pass_arg

        found = .false.
        base_var_index = 0
        if (present(receiver_symbol)) receiver_symbol = 0
        if (present(binding_slot)) binding_slot = 0
        if (present(receiver_type)) receiver_type = 0
        call set_empty(error_msg)
        call set_empty(impl_name)
        call set_empty(pass_name)
        if (node%base_expr_index <= 0) return
        if (.not. node_exists(arena, node%base_expr_index)) return
        select type (ca => arena%entries(node%base_expr_index)%node)
        type is (component_access_node)
            if (.not. allocated(ca%component_name)) return
            method_name = trim(ca%component_name)
            base_var_index = ca%base_expr_index
        class default
            return
        end select
        symbol_index = 0
        if (is_identifier(arena, base_var_index)) then
            call get_identifier_name(arena, base_var_index, var_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = find_symbol_compat(context, var_name)
            if (symbol_index <= 0) return
            if (.not. context%symbols(symbol_index)%is_derived) return
            type_index = context%symbols(symbol_index)%derived_type_index
        else
            ! A scalar derived component x%c receives the call; its declared
            ! type is its dynamic type.
            if (.not. scalar_derived_component(base_var_index)) return
            type_index = component_base_type_index(arena, base_var_index, context)
        end if
        if (type_index <= 0) return
        if (.not. allocated(context%derived_types(type_index)%binding_method_names)) &
            return
        do b = 1, context%derived_types(type_index)%binding_count
            if (same_name(context%derived_types(type_index)% &
                          binding_method_names(b), method_name)) then
                if (allocated(context%derived_types(type_index)%binding_pass_names)) &
                    pass_name = trim(context%derived_types(type_index)% &
                                     binding_pass_names(b))
                pass_arg = .true.
                if (allocated(context%derived_types(type_index)%binding_pass_args)) &
                    pass_arg = context%derived_types(type_index)%binding_pass_args(b)
                if (pass_arg .and. symbol_index > 0 .and. &
                    class_receiver_dispatches_dynamically(context, symbol_index)) then
                    call reject_unsupported_runtime_binding(context, type_index, b, &
                        error_msg)
                    if (len_trim(error_msg) > 0) return
                end if
                call resolve_type_bound_target(arena, type_index, b, &
                    node%arg_indices, pass_arg, context, impl_name, error_msg)
                if (len_trim(error_msg) > 0) return
                if (present(receiver_symbol)) receiver_symbol = symbol_index
                if (present(binding_slot)) binding_slot = b
                if (present(receiver_type)) receiver_type = type_index
                found = .true.
                return
            end if
        end do

    contains

        logical function scalar_derived_component(index) result(is_scalar)
            ! x%c where c is a nonallocatable, nonpointer scalar of derived type.
            integer, intent(in) :: index
            integer :: outer, c, inner

            is_scalar = .false.
            select type (component => arena%entries(index)%node)
            type is (component_access_node)
                if (.not. allocated(component%component_name)) return
                outer = component_base_type_index(arena, component%base_expr_index, &
                                                  context)
                if (outer <= 0) return
                c = find_derived_component(context, outer, component%component_name)
                if (c <= 0) return
                inner = context%derived_types(outer)%component_type_index(c)
                if (inner <= 0) return
                if (component_is_allocatable(context, outer, c) .or. &
                    component_is_pointer(context, outer, c) .or. &
                    component_is_alloc_array(context, outer, c)) return
                is_scalar = context%derived_types(outer)%component_array_size(c) == &
                    total_component_slots(context, inner)
            end select
        end function scalar_derived_component
    end subroutine method_call_info

    subroutine resolve_type_bound_target(arena, type_index, binding_slot, &
                                         arg_indices, pass_arg, context, &
                                         impl_name, error_msg)
        ! Resolve a type-bound generic from the actual signature. The type
        ! record stores the complete target set; local procedures use the
        ! registered AST signature and imported procedures use their .fmod
        ! signature. A single non-generic binding remains a direct alias.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: type_index, binding_slot
        integer, allocatable, intent(in) :: arg_indices(:)
        logical, intent(in) :: pass_arg
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable, intent(out) :: impl_name
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: targets, target, pass_name
        integer :: actual_count, expected_position, i, k, sep
        integer :: fn_idx, ext_idx
        integer :: expected_count, expected_kind, expected_rank
        integer :: actual_kinds(MAX_PROC_ARGS), actual_ranks(MAX_PROC_ARGS)
        logical :: matches, matched

        call set_empty(error_msg)
        call set_empty(impl_name)
        call set_empty(pass_name)
        if (type_index <= 0) return
        if (binding_slot <= 0) return
        if (allocated(context%derived_types(type_index)%binding_pass_names)) then
            pass_name = trim(context%derived_types(type_index)% &
                binding_pass_names(binding_slot))
        end if
        if (allocated(context%derived_types(type_index)%binding_specific_names)) then
            targets = trim(context%derived_types(type_index)% &
                binding_specific_names(binding_slot))
        else
            targets = trim(context%derived_types(type_index)% &
                binding_target_names(binding_slot))
        end if
        if (len_trim(targets) == 0) targets = trim(context%derived_types(type_index)% &
            binding_target_names(binding_slot))
        if (len_trim(targets) == 0) return
        if (index(trim(targets), ' ') == 0) then
            impl_name = trim(targets)
            return
        end if

        actual_count = 0
        if (allocated(arg_indices)) actual_count = size(arg_indices)
        if (pass_arg) actual_count = actual_count + 1
        if (actual_count > MAX_PROC_ARGS) then
            error_msg = 'too many actual arguments for type-bound procedure'
            return
        end if
        matched = .false.
        do while (len_trim(targets) > 0)
            sep = index(targets, ' ')
            if (sep == 0) then
                target = trim(targets)
                targets = ''
            else
                target = trim(targets(1:sep - 1))
                targets = adjustl(targets(sep + 1:))
            end if
            if (len_trim(target) == 0) cycle
            expected_count = 0
            ext_idx = 0
            fn_idx = find_function_index(context, target)
            if (fn_idx > 0) then
                expected_count = context%function_param_counts(fn_idx)
            else
                ext_idx = external_procedure_index(context, target)
                if (ext_idx > 0) expected_count = &
                    context%external_procedures(ext_idx)%arg_count
            end if
            if (fn_idx <= 0) then
                if (ext_idx <= 0) cycle
            end if
            if (expected_count /= actual_count) cycle

            ! The passed object is not required to be the first dummy. Resolve
            ! its position for each specific before laying out the actual
            ! signature; otherwise pass(value, self) is compared as though
            ! self were value and valid generics are rejected.
            if (fn_idx > 0) then
                expected_position = resolved_impl_pass_position(arena, target, &
                    pass_name, pass_arg, context)
            else
                expected_position = 1
                if (.not. pass_arg) expected_position = 0
                if (pass_arg .and. len_trim(pass_name) > 0) then
                    do i = 1, context%external_procedures(ext_idx)%arg_count
                        if (trim(context%external_procedures(ext_idx)%arg_names(i)) &
                            == trim(pass_name)) then
                            expected_position = i
                            exit
                        end if
                    end do
                end if
            end if
            actual_kinds = VALUE_I32
            actual_ranks = 0
            k = 0
            do i = 1, actual_count
                if (i == expected_position) then
                    actual_kinds(i) = VALUE_DERIVED
                else
                    k = k + 1
                    if (allocated(arg_indices)) then
                        if (is_real_literal(arena, arg_indices(k))) then
                            ! Generic resolution uses the source literal kind.
                            ! An unsuffixed real literal is default REAL (F32),
                            ! not the F64 fallback used by expression lowering.
                            if (scalar_real_expr_kind(arena, arg_indices(k), &
                                    context) == VALUE_F32) then
                                actual_kinds(i) = VALUE_F32
                            else
                                actual_kinds(i) = VALUE_F64
                            end if
                        else
                            actual_kinds(i) = expression_value_kind(arena, &
                                arg_indices(k), context, VALUE_I32)
                        end if
                        actual_ranks(i) = expression_value_rank(arena, &
                            arg_indices(k), context)
                    end if
                end if
            end do
            matches = .true.
            do i = 1, actual_count
                ! The passed object is the dispatch receiver, not an
                ! overload operand. Local AST scans may not see its dummy
                ! declaration in the procedure body; ABI compatibility is
                ! established by the type-bound slot itself.
                if (i == expected_position) cycle
                if (fn_idx > 0) then
                    expected_kind = specific_arg_kind(context, fn_idx, i)
                    expected_rank = specific_arg_rank(context, fn_idx, i)
                else if (ext_idx > 0) then
                    expected_kind = context%external_procedures(ext_idx)% &
                        arg_value_kinds(i)
                    expected_rank = context%external_procedures(ext_idx)% &
                        arg_ranks(i)
                else
                    matches = .false.
                    exit
                end if
                if (fn_idx == 0) then
                    if (context%external_procedures(ext_idx)%arg_is_opaque(i)) cycle
                end if
                if (expected_kind /= actual_kinds(i) .or. &
                    expected_rank /= actual_ranks(i)) then
                    matches = .false.
                    exit
                end if
            end do
            if (matches) then
                if (matched) then
                    error_msg = 'ambiguous type-bound generic binding for '// &
                        trim(context%derived_types(type_index)% &
                             binding_method_names(binding_slot))
                    return
                end if
                impl_name = trim(target)
                matched = .true.
            end if
        end do
        if (.not. matched) then
            error_msg = 'no matching specific for type-bound generic binding "'// &
                trim(context%derived_types(type_index)% &
                     binding_method_names(binding_slot))//'"'
        end if
    end subroutine resolve_type_bound_target

    subroutine resolve_named_derived_instance(context, path, address, type_index, &
                                              root_symbol, nested, error_msg)
        ! Resolve a scalar derived path such as `model%deps` and return the
        ! address and final derived type. Type-bound subroutine calls arrive
        ! from the parser as a dotted name, so this is the address equivalent
        ! of the AST component projection path used by expression lowering.
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: path
        type(lr_operand_desc_t), intent(out) :: address
        integer, intent(out) :: type_index, root_symbol
        logical, intent(out) :: nested
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: rest, part
        integer :: sep, symbol_index, component_index, next_type, start
        type(lr_operand_desc_t) :: base

        call set_empty(error_msg)
        type_index = 0
        root_symbol = 0
        nested = .false.
        rest = trim(path)
        sep = index(rest, '%')
        if (sep == 0) then
            part = trim(rest)
            rest = ''
        else
            part = trim(rest(1:sep - 1))
            rest = adjustl(rest(sep + 1:))
        end if
        symbol_index = find_symbol_compat(context, part)
        if (symbol_index <= 0) then
            error_msg = 'type-bound call base was not declared: '//trim(part)
            return
        end if
        if (.not. context%symbols(symbol_index)%is_derived) then
            error_msg = 'type-bound call base is not a derived type: '//trim(part)
            return
        end if
        root_symbol = symbol_index
        type_index = context%symbols(symbol_index)%derived_type_index
        address = context%symbols(symbol_index)%element_address
        do while (len_trim(rest) > 0)
            nested = .true.
            sep = index(rest, '%')
            if (sep == 0) then
                part = trim(rest)
                rest = ''
            else
                part = trim(rest(1:sep - 1))
                rest = adjustl(rest(sep + 1:))
            end if
            component_index = find_derived_component(context, type_index, part)
            if (component_index <= 0) then
                error_msg = 'component is not declared for type '// &
                    trim(context%derived_types(type_index)%name)//': '//trim(part)
                return
            end if
            next_type = context%derived_types(type_index)% &
                component_type_index(component_index)
            if (next_type <= 0) then
                error_msg = 'type-bound call base component is not a derived type: '// &
                    trim(part)
                return
            end if
            if (component_is_allocatable(context, type_index, component_index)) then
                error_msg = 'type-bound call base cannot use an allocatable component: '// &
                    trim(part)
                return
            end if
            if (component_is_alloc_array(context, type_index, component_index)) then
                error_msg = 'type-bound call base cannot use an array component: '// &
                    trim(part)
                return
            end if
            if (component_is_pointer(context, type_index, component_index)) then
                error_msg = 'type-bound call base cannot use a pointer component: '// &
                    trim(part)
                return
            end if
            if (context%derived_types(type_index)%component_array_size(component_index) &
                /= total_component_slots(context, next_type)) then
                error_msg = 'type-bound call base must be a scalar derived component: '// &
                    trim(part)
                return
            end if
            start = component_start_slot(context, type_index, component_index)
            base = address
            if (.not. emit_ptr_offset(context%session, base, &
                    int(start * 4, c_int64_t), address, error_msg)) return
            type_index = next_type
        end do
    end subroutine resolve_named_derived_instance

    function type_bound_emit_name(arena, impl_name, context) result(emit_name)
        ! Imported type-bound implementations are registered as external
        ! procedures under their Fortran name, while their link name is the
        ! module-mangled c_name. Local implementations keep the ordinary
        ! call_emit_name path.
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: impl_name
        type(lowering_context_t), intent(in) :: context
        character(len=:), allocatable :: emit_name
        integer :: external_index

        external_index = external_procedure_index(context, trim(impl_name))
        if (external_index > 0) then
            emit_name = trim(context%external_procedures(external_index)%c_name)
        else
            emit_name = call_emit_name(arena, impl_name, context)
        end if
    end function type_bound_emit_name

    integer function impl_pass_position(arena, impl_name, pass_name, pass_arg) &
            result(pos)
        ! 1-based position of the dummy named pass_name in impl's parameter
        ! list; 1 (the default pass position) when pass_name is empty. NOPASS
        ! has no implicit receiver and therefore returns zero.
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: impl_name
        character(len=*), intent(in) :: pass_name
        logical, intent(in) :: pass_arg
        integer :: n, p
        integer, allocatable :: params(:)
        character(len=:), allocatable :: pname, perr

        pos = 1
        if (.not. pass_arg) then
            pos = 0
            return
        end if
        if (len_trim(pass_name) == 0) return
        call impl_param_indices(arena, impl_name, params)
        if (.not. allocated(params)) return
        do p = 1, size(params)
            call parameter_name(arena, params(p), pname, perr)
            if (len_trim(perr) > 0) cycle
            if (trim(pname) == trim(pass_name)) then
                pos = p
                return
            end if
        end do
    end function impl_pass_position

    integer function resolved_impl_pass_position(arena, impl_name, pass_name, &
                                                 pass_arg, context) result(pos)
        ! Generic bindings may omit PASS(name) even when their specific
        ! procedure declares a named passed object. Recover that position from
        ! the specific signature so generic matching and call lowering agree.
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: impl_name, pass_name
        logical, intent(in) :: pass_arg
        type(lowering_context_t), intent(in) :: context
        integer :: fn_idx, i

        pos = impl_pass_position(arena, impl_name, pass_name, pass_arg)
        if (.not. pass_arg .or. len_trim(pass_name) > 0) return
        fn_idx = find_function_index(context, impl_name)
        if (fn_idx <= 0) return
        do i = 1, context%function_param_counts(fn_idx)
            if (specific_arg_kind(context, fn_idx, i) == VALUE_DERIVED .and. &
                specific_arg_rank(context, fn_idx, i) == 0) then
                pos = i
                return
            end if
        end do
    end function resolved_impl_pass_position

    subroutine impl_param_indices(arena, impl_name, params)
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: impl_name
        integer, allocatable, intent(out) :: params(:)
        integer :: n

        do n = 1, arena%size
            if (.not. node_exists(arena, n)) cycle
            select type (node => arena%entries(n)%node)
            type is (subroutine_def_node)
                if (allocated(node%name)) then
                    if (same_name(node%name, impl_name)) then
                        if (allocated(node%param_indices)) params = node%param_indices
                        return
                    end if
                end if
            type is (function_def_node)
                if (allocated(node%name)) then
                    if (same_name(node%name, impl_name)) then
                        if (allocated(node%param_indices)) params = node%param_indices
                        return
                    end if
                end if
            end select
        end do
    end subroutine impl_param_indices

    logical function is_type_bound_method_call(arena, node, context)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: base_var_index
        character(len=:), allocatable :: impl_name, pass_name, err

        if (proc_component_call_kind(arena, node, context) /= 0) then
            is_type_bound_method_call = .true.
            return
        end if
        call method_call_info(arena, node, context, base_var_index, impl_name, &
                              pass_name, is_type_bound_method_call, err)
        ! Keep the method path selected when resolution produced a diagnostic;
        ! the lowering caller must report that diagnostic instead of treating
        ! the expression as an ordinary derived component access.
        if (len_trim(err) > 0) is_type_bound_method_call = .true.
    end function is_type_bound_method_call

    integer function method_call_value_kind(arena, node, context) &
            result(value_kind)
        ! Result kind of the implementation bound to obj%m(args). Zero when the
        ! call is not a resolvable type-bound function.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: base_var_index, external_index, n
        character(len=:), allocatable :: impl_name, pass_name, err
        logical :: found

        value_kind = proc_component_call_kind(arena, node, context)
        if (value_kind /= 0) then
            value_kind = max(value_kind, 0)
            return
        end if
        call method_call_info(arena, node, context, base_var_index, impl_name, &
                              pass_name, found, err)
        if (.not. found) return
        value_kind = contained_function_kind(context, impl_name)
        if (value_kind /= 0) return
        external_index = external_procedure_index(context, impl_name)
        if (external_index > 0) then
            value_kind = context%external_procedures(external_index)%return_value_kind
            return
        end if
        ! A deferred binding resolves to its abstract interface body, which is
        ! no registered procedure but still declares the result.
        do n = 1, arena%size
            if (.not. node_exists(arena, n)) cycle
            select type (fn => arena%entries(n)%node)
            type is (function_def_node)
                if (.not. allocated(fn%name)) cycle
                if (.not. same_name(fn%name, impl_name)) cycle
                value_kind = procedure_value_kind(context, n)
                return
            end select
        end do
    end function method_call_value_kind

    subroutine method_call_arg_indices(node, base_var_index, position, combined)
        ! Insert obj (base_var_index) at the pass position; explicit method
        ! arguments fill the remaining slots in order.
        type(call_or_subscript_node), intent(in) :: node
        integer, intent(in) :: base_var_index
        integer, intent(in) :: position
        integer, allocatable, intent(out) :: combined(:)
        integer :: n, i, k, pos

        n = 0
        if (allocated(node%arg_indices)) n = size(node%arg_indices)
        if (position <= 0) then
            allocate (combined(n))
            if (n > 0) combined = node%arg_indices
            return
        end if
        allocate (combined(n + 1))
        pos = position
        if (pos < 1 .or. pos > n + 1) pos = 1
        combined(pos) = base_var_index
        k = 0
        do i = 1, n + 1
            if (i == pos) cycle
            k = k + 1
            combined(i) = node%arg_indices(k)
        end do
    end subroutine method_call_arg_indices

    logical function is_method_subroutine_call(name)
        ! A type-bound subroutine call is parsed as `var%method`.
        character(len=*), intent(in) :: name

        is_method_subroutine_call = index(name, '%') > 0
    end function is_method_subroutine_call

    subroutine lower_method_subroutine_call(arena, name, arg_indices, context, &
                                            error_msg)
        ! call obj%m(args) -> m_impl(obj, args). obj is passed first.
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: name
        integer, allocatable, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: var_name, method_name, impl_name
        character(len=:), allocatable :: pass_name
        integer :: pct, symbol_index, type_index, b, n, position, i, k, slot
        logical :: pass_arg
        logical :: nested_receiver
        type(lr_operand_desc_t), allocatable :: method_args(:), all_args(:)
        type(lr_operand_desc_t) :: receiver_addr
        type(lr_operand_desc_t) :: callee_ptr
        integer, allocatable :: copyback_indices(:)

        call set_empty(error_msg)
        pct = index(name, '%', back=.true.)
        var_name = trim(name(1:pct - 1))
        method_name = trim(name(pct + 1:))
        call resolve_named_derived_instance(context, var_name, receiver_addr, &
            type_index, symbol_index, nested_receiver, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. nested_receiver) then
            b = find_derived_component(context, type_index, method_name)
            if (b > 0) then
                if (component_kind(context, type_index, b) == VALUE_PROC_PTR) then
                    call lower_proc_component_subroutine_call(arena, &
                        symbol_index, type_index, b, arg_indices, context, &
                        error_msg)
                    return
                end if
            end if
        end if
        call set_empty(impl_name)
        call set_empty(pass_name)
        pass_arg = .true.
        slot = 0
        do b = 1, context%derived_types(type_index)%binding_count
            if (same_name(context%derived_types(type_index)% &
                          binding_method_names(b), method_name)) then
                if (allocated(context%derived_types(type_index)%binding_pass_names)) &
                    pass_name = trim(context%derived_types(type_index)% &
                                     binding_pass_names(b))
                if (allocated(context%derived_types(type_index)%binding_pass_args)) &
                    pass_arg = context%derived_types(type_index)%binding_pass_args(b)
                slot = b
                exit
            end if
        end do
        if (slot <= 0) then
            error_msg = 'no type-bound procedure "'//method_name//'" on '//var_name
            return
        end if
        if (pass_arg .and. class_receiver_dispatches_dynamically(context, symbol_index)) then
            call reject_unsupported_runtime_binding(context, type_index, slot, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        call resolve_type_bound_target(arena, type_index, slot, arg_indices, &
            pass_arg, context, impl_name, error_msg)
        if (len_trim(error_msg) > 0) return

        position = resolved_impl_pass_position(arena, impl_name, pass_name, &
                                               pass_arg, context)
        if (allocated(arg_indices)) then
            call prepare_reference_args(arena, arg_indices, context, VALUE_I32, &
                                        impl_name, method_args, copyback_indices, &
                                        error_msg, self_position=position)
            if (len_trim(error_msg) > 0) return
        else
            allocate (method_args(0))
            allocate (copyback_indices(0))
        end if
        n = size(method_args)
        if (position > 0) then
            allocate (all_args(n + 1))
            if (position > n + 1) position = 1
            if (nested_receiver) then
                call nested_receiver_argument(all_args(position))
            else
                call class_receiver_argument(context, arena, impl_name, position, &
                                             symbol_index, all_args(position), error_msg)
            end if
            if (len_trim(error_msg) > 0) return
            k = 0
            do i = 1, n + 1
                if (i == position) cycle
                k = k + 1
                all_args(i) = method_args(k)
            end do
        else
            allocate (all_args(n))
            if (n > 0) all_args = method_args
        end if
        ! A receiver that carries a runtime type identity dispatches through
        ! its dynamic type's vtable, so an override of the most-derived type is
        ! reached instead of the declared type's implementation (#420).
        if (pass_arg .and. slot > 0 .and. &
            class_receiver_dispatches_dynamically(context, symbol_index)) then
            call class_dispatch_callee(context, symbol_index, slot, callee_ptr, &
                                       error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_void_indirect_call(context%session, callee_ptr, &
                    all_args, error_msg)) return
        else
            if (.not. emit_void_call(context%session, &
                    type_bound_emit_name(arena, impl_name, context), all_args, &
                    error_msg)) return
        end if
        call copy_back_reference_args(context, method_args, copyback_indices, &
                                      error_msg)

    contains

        subroutine nested_receiver_argument(argument)
            ! A component receiver has its declared type as dynamic type; a
            ! class(t) passed-object dummy takes a descriptor of it.
            type(lr_operand_desc_t), intent(out) :: argument
            type(lr_operand_desc_t) :: dynamic_id
            integer :: declared_index

            call set_empty(error_msg)
            argument = receiver_addr
            call class_dummy_declared_type_index(context, arena, impl_name, &
                                                 position, declared_index)
            if (declared_index <= 0) return
            call type_identity(context, type_index, dynamic_id, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_class_scalar_descriptor(context, receiver_addr, &
                declared_index, dynamic_id, argument, error_msg)
        end subroutine nested_receiver_argument
    end subroutine lower_method_subroutine_call

    subroutine lower_method_call_i32(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        call lower_method_call_value(arena, node, context, VALUE_I32, value, &
                                     error_msg)
    end subroutine lower_method_call_i32

    subroutine lower_method_call_value(arena, node, context, value_kind, value, &
                                       error_msg)
        ! Lower a scalar type-bound function for any supported intrinsic result
        ! kind.  The receiver and generic-resolution path are shared with the
        ! integer method path; only the result ABI and actual argument kind vary.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: value_kind
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: base_var_index, position, receiver_symbol, slot, receiver_type
        logical :: dispatch
        character(len=:), allocatable :: impl_name, pass_name
        logical :: found, pass_arg
        integer, allocatable :: explicit_args(:)
        type(lr_operand_desc_t), allocatable :: args(:), all_args(:)
        type(lr_operand_desc_t) :: receiver_arg
        type(lr_operand_desc_t) :: callee_ptr
        integer, allocatable :: copyback_indices(:)
        integer :: n, i, k

        if (proc_component_call_kind(arena, node, context) /= 0) then
            call lower_proc_component_call(arena, node, context, value, error_msg)
            return
        end if
        call method_call_info(arena, node, context, base_var_index, impl_name, &
                              pass_name, found, error_msg, receiver_symbol, slot, &
                              receiver_type)
        if (len_trim(error_msg) > 0) return
        if (.not. found) then
            error_msg = 'not a type-bound method call'
            return
        end if
        pass_arg = .true.
        if (allocated(context%derived_types(receiver_type)%binding_pass_args)) &
            pass_arg = context%derived_types(receiver_type)%binding_pass_args(slot)
        position = resolved_impl_pass_position(arena, impl_name, pass_name, &
                                               pass_arg, context)
        if (allocated(node%arg_indices)) then
            explicit_args = node%arg_indices
        else
            allocate (explicit_args(0))
        end if
        call prepare_reference_args(arena, explicit_args, context, value_kind, &
                                    impl_name, args, copyback_indices, error_msg, &
                                    self_position=position)
        if (len_trim(error_msg) > 0) return
        n = size(args)
        if (position > 0) then
            allocate (all_args(n + 1))
            if (receiver_symbol > 0) then
                call class_receiver_argument(context, arena, impl_name, position, &
                                             receiver_symbol, receiver_arg, error_msg)
            else
                call component_receiver_argument(receiver_arg)
            end if
            if (len_trim(error_msg) > 0) return
            k = 0
            do i = 1, n + 1
                if (i == position) then
                    all_args(i) = receiver_arg
                else
                    k = k + 1
                    all_args(i) = args(k)
                end if
            end do
        else
            allocate (all_args(n))
            if (n > 0) all_args = args
        end if
        dispatch = .false.
        if (pass_arg .and. slot > 0 .and. receiver_symbol > 0) &
            dispatch = class_receiver_dispatches_dynamically(context, &
                                                             receiver_symbol)
        if (dispatch) then
            call class_dispatch_callee(context, receiver_symbol, slot, &
                                       callee_ptr, error_msg)
            if (len_trim(error_msg) > 0) return
            if (value_kind == VALUE_F64) then
                if (.not. emit_f64_indirect_call(context%session, callee_ptr, &
                        all_args, value, error_msg)) return
            else if (value_kind == VALUE_F32) then
                if (.not. emit_f32_indirect_call(context%session, callee_ptr, &
                        all_args, value, error_msg)) return
            else
                if (.not. emit_i32_indirect_call(context%session, callee_ptr, &
                        all_args, value, error_msg)) return
            end if
        else
            if (value_kind == VALUE_F64) then
                if (.not. emit_liric_f64_call(context%session, &
                        type_bound_emit_name(arena, impl_name, context), all_args, &
                        value, error_msg)) return
            else if (value_kind == VALUE_F32) then
                if (.not. emit_liric_f32_call(context%session, &
                        type_bound_emit_name(arena, impl_name, context), all_args, &
                        value, error_msg)) return
            else
                if (.not. emit_i32_call(context%session, &
                        type_bound_emit_name(arena, impl_name, context), all_args, &
                        value, error_msg)) return
            end if
        end if
        call copy_back_reference_args(context, args, copyback_indices, error_msg)

    contains

        subroutine component_receiver_argument(argument)
            ! A component receiver has its declared type as dynamic type; a
            ! class(t) passed-object dummy takes a descriptor of it.
            type(lr_operand_desc_t), intent(out) :: argument
            type(lr_operand_desc_t) :: dynamic_id, address
            integer :: declared_index

            select type (component => arena%entries(base_var_index)%node)
            type is (component_access_node)
                call lower_derived_component_address(arena, component, context, &
                    address, error_msg, 'type-bound call receiver')
            end select
            if (len_trim(error_msg) > 0) return
            argument = address
            call class_dummy_declared_type_index(context, arena, impl_name, &
                                                 position, declared_index)
            if (declared_index <= 0) return
            call type_identity(context, receiver_type, dynamic_id, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_class_scalar_descriptor(context, address, declared_index, &
                                              dynamic_id, argument, error_msg)
        end subroutine component_receiver_argument
    end subroutine lower_method_call_value

    subroutine lower_derived_component_element_load(arena, node, context, value, &
                                                    error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr
        integer :: comp_kind, base_type, comp_index

        if (.not. allocated(node%arg_indices) .or. &
            (size(node%arg_indices) < 1 .or. size(node%arg_indices) > 4)) then
            call unsupported_feature_error('derived component element', &
                node%line, node%column, 'only rank-1 through rank-4 array component '// &
                'access is supported', error_msg)
            return
        end if
        if (size(node%arg_indices) >= 2) then
            select type (base => arena%entries(node%base_expr_index)%node)
            type is (component_access_node)
                if (.not. component_access_is_alloc_array(arena, base, context)) then
                    error_msg = 'multi-index component element access requires a matching '// &
                                'intrinsic allocatable component'
                    return
                end if
                base_type = component_base_type_index(arena, base%base_expr_index, &
                                                      context)
                comp_index = 0
                if (base_type > 0) comp_index = find_derived_component(context, &
                    base_type, base%component_name)
                comp_kind = derived_component_access_kind(arena, base, context)
                if (size(node%arg_indices) == 2) then
                    if (component_alloc_rank_at(context, base_type, comp_index) /= 2) then
                        error_msg = 'rank-2 subscript does not match component rank'
                        return
                    end if
                    call alloc_array_component_element_address_2d(arena, &
                        node%base_expr_index, node%arg_indices(1), &
                        node%arg_indices(2), context, comp_kind, addr, error_msg)
                else if (size(node%arg_indices) == 3) then
                    if (component_alloc_rank_at(context, base_type, comp_index) /= 3) then
                        error_msg = 'rank-3 subscript does not match component rank'
                        return
                    end if
                    call alloc_array_component_element_address_3d(arena, &
                        node%base_expr_index, node%arg_indices(1), &
                        node%arg_indices(2), node%arg_indices(3), context, &
                        comp_kind, addr, error_msg)
                else
                    if (component_alloc_rank_at(context, base_type, comp_index) /= 4) then
                        error_msg = 'rank-4 subscript does not match component rank'
                        return
                    end if
                    call alloc_array_component_element_address_4d(arena, &
                        node%base_expr_index, node%arg_indices(1), &
                        node%arg_indices(2), node%arg_indices(3), &
                        node%arg_indices(4), context, comp_kind, addr, error_msg)
                end if
            class default
                error_msg = 'multi-index component element access requires obj%component'
                return
            end select
        else
            call derived_component_element_address(arena, node%base_expr_index, &
                node%arg_indices(1), context, addr, error_msg, comp_kind)
        end if
        if (len_trim(error_msg) > 0) return
        call emit_typed_component_load(context, comp_kind, addr, value, error_msg)
    end subroutine lower_derived_component_element_load

    logical function derived_subobject_target(context, type_index, comp_index, &
                                              name)
        ! A plain scalar derived component, or a parent component (which has
        ! no component entry of its own).
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index, comp_index
        character(len=*), intent(in) :: name

        derived_subobject_target = .false.
        if (type_index <= 0) return
        if (comp_index <= 0) then
            derived_subobject_target = parent_component_type(context, type_index, &
                                                             name) > 0
            return
        end if
        if (context%derived_types(type_index)%component_type_index(comp_index) &
            <= 0) return
        if (component_is_indirect(context, type_index, comp_index)) return
        if (component_is_polymorphic(context, type_index, comp_index)) return
        if (context%derived_types(type_index)%component_array_size(comp_index) /= &
            total_component_slots(context, &
                context%derived_types(type_index)%component_type_index(comp_index))) &
            return
        derived_subobject_target = .true.
    end function derived_subobject_target

    subroutine lower_derived_component_assignment(arena, node, target, context, &
                                                  value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: component_address
        integer :: comp_kind
        integer :: type_index, comp_index, dest_len, base_symbol
        type(lr_operand_desc_t) :: base_address
        character(len=:), allocatable :: base_error
        logical :: is_array_component, is_array_projection

        type_index = component_base_type_index(arena, target%base_expr_index, context)
        comp_index = 0
        if (type_index > 0) comp_index = find_derived_component(context, type_index, &
            target%component_name)
        if (derived_subobject_target(context, type_index, comp_index, &
                                     target%component_name)) then
            value = i32_immediate(context%session, 0_c_int64_t)
            call lower_derived_subobject_assignment(arena, node%target_index, &
                node%value_index, derived_designator_type(arena, &
                node%target_index, context), context, error_msg)
            return
        end if
        if (component_access_is_alloc_array(arena, target, context) .or. &
            component_alloc_rank_at(context, type_index, comp_index) == 2) then
            value = i32_immediate(context%session, 0_c_int64_t)
            call lower_alloc_array_component_assignment(arena, node, target, &
                                                        context, error_msg)
            return
        end if

        is_array_projection = component_access_is_derived_array(arena, &
            node%target_index, context)
        if (is_array_projection) then
            value = i32_immediate(context%session, 0_c_int64_t)
            call lower_derived_array_component_assignment(arena, node, context, &
                                                          error_msg)
            return
        end if

        call component_target_is_array(arena, node%target_index, context, &
                                       is_array_component)
        if (is_array_component) then
            value = i32_immediate(context%session, 0_c_int64_t)
            call lower_derived_component_array_assignment(arena, node, context, &
                                                          error_msg)
            return
        end if

        call resolve_component_base(arena, target%base_expr_index, context, &
            base_symbol, type_index, base_address, base_error)
        if (len_trim(base_error) > 0) type_index = 0
        comp_index = 0
        if (type_index > 0) comp_index = find_derived_component(context, type_index, &
            target%component_name)
        if (comp_index > 0) then
            if (component_is_polymorphic(context, type_index, comp_index)) then
                value = i32_immediate(context%session, 0_c_int64_t)
                call lower_polymorphic_component_assignment(arena, node, target, &
                                                            context, type_index, &
                                                            comp_index, error_msg)
                return
            end if
        end if

        comp_kind = derived_component_access_kind(arena, target, context)
        if (comp_kind == VALUE_CHARACTER) then
            if (component_access_is_alloc_array(arena, target, context)) then
                error_msg = 'character allocatable array component assignment '// &
                            'is not supported'
                return
            end if
            call lower_derived_component_address(arena, target, context, &
                component_address, error_msg, &
                'derived type character component assignment target')
            if (len_trim(error_msg) > 0) return
            type_index = component_base_type_index(arena, target%base_expr_index, &
                                                   context)
            comp_index = 0
            if (type_index > 0) comp_index = find_derived_component(context, &
                type_index, target%component_name)
            if (comp_index > 0) then
                if (component_is_alloc_char(context, type_index, comp_index)) then
                    call store_alloc_char_component(arena, node%value_index, &
                        component_address, context, error_msg)
                    value = i32_immediate(context%session, 0_c_int64_t)
                    return
                end if
            end if
            dest_len = 0
            if (comp_index > 0) dest_len = derived_component_char_length(context, &
                type_index, comp_index)
            if (dest_len <= 0) then
                call unsupported_feature_error('derived type character '// &
                    'component access', target%line, target%column, &
                    'writing a character component is not supported by '// &
                    'direct LIRIC session', error_msg)
                return
            end if
            call store_char_component_value(arena, node%value_index, &
                component_address, dest_len, context, error_msg)
            value = i32_immediate(context%session, 0_c_int64_t)
            return
        end if
        call lower_component_rhs_value(arena, node%value_index, comp_kind, &
                                       context, value, error_msg)
        if (len_trim(error_msg) > 0) return

        call lower_derived_component_address(arena, target, context, &
                                             component_address, error_msg, &
                                             'derived type component assignment target')
        if (len_trim(error_msg) > 0) return

        if (component_access_is_indirect(arena, target, context)) then
            call store_allocatable_component_value(context, component_address, &
                                                   comp_kind, value, error_msg)
            return
        end if

        call emit_typed_component_store(context, comp_kind, value, &
                                        component_address, error_msg)
    end subroutine lower_derived_component_assignment

    subroutine lower_polymorphic_component_assignment(arena, node, target, &
                                                      context, base_type, &
                                                      component_index, error_msg)
        ! Assign a scalar polymorphic allocatable component from a derived
        ! actual. The component itself is an inline class descriptor; its data
        ! block has the RHS dynamic layout and is independently owned.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: base_type, component_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: source_name, id_error
        integer :: source_index, declared_type, dynamic_type
        type(lr_operand_desc_t) :: descriptor, source_data, old_data
        type(lr_operand_desc_t) :: data_ptr, dynamic_id, size_bytes, field_addr, declared_id

        call set_empty(error_msg)
        if (.not. is_identifier(arena, node%value_index)) then
            call unsupported_feature_error('polymorphic allocatable component '// &
                'assignment', node%line, node%column, &
                'the rhs must be a derived actual', error_msg)
            return
        end if
        call get_identifier_name(arena, node%value_index, source_name, id_error)
        if (len_trim(id_error) > 0) then
            error_msg = id_error
            return
        end if
        source_index = find_symbol_compat(context, source_name)
        if (source_index <= 0) then
            call unsupported_feature_error('polymorphic allocatable component '// &
                'assignment', node%line, node%column, &
                'the rhs is not a derived actual', error_msg)
            return
        end if
        if (.not. context%symbols(source_index)%is_derived) then
            call unsupported_feature_error('polymorphic allocatable component '// &
                'assignment', node%line, node%column, &
                'the rhs is not a derived actual', error_msg)
            return
        end if
        ! The component descriptor can preserve a dynamic identity, but this
        ! lowering unit does not yet have a safe copy path for a source whose
        ! storage/layout is known only through that descriptor.  Do not treat
        ! its declared type as the dynamic type or copy an unverified size.
        if (context%symbols(source_index)%is_polymorphic) then
            call unsupported_feature_error('polymorphic allocatable component '// &
                'assignment', node%line, node%column, &
                'a polymorphic rhs has no safe descriptor copy lowering', error_msg)
            return
        end if

        declared_type = context%derived_types(base_type)%component_type_index( &
            component_index)
        dynamic_type = context%symbols(source_index)%derived_type_index
        if (declared_type <= 0 .or. dynamic_type <= 0) then
            error_msg = 'polymorphic component assignment has no derived type'
            return
        end if
        if (.not. derived_type_extends(context, dynamic_type, declared_type)) then
            call unsupported_feature_error('polymorphic allocatable component '// &
                'assignment', node%line, node%column, &
                'the rhs dynamic type is incompatible with the component', error_msg)
            return
        end if

        call lower_derived_component_address(arena, target, context, descriptor, &
            error_msg, 'polymorphic component assignment target')
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, descriptor, old_data, error_msg)) &
            return
        if (.not. emit_free(context%session, old_data, error_msg)) return

        if (context%symbols(source_index)%is_polymorphic .and. &
            context%symbols(source_index)%has_dynamic_type_address) then
            call load_dynamic_identity(context, source_index, dynamic_id, error_msg)
            if (len_trim(error_msg) > 0) return
            call dynamic_type_size_bytes(context, source_index, dynamic_id, &
                dynamic_type, size_bytes, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            call type_identity(context, dynamic_type, dynamic_id, error_msg)
            if (len_trim(error_msg) > 0) return
            size_bytes = i64_immediate(context%session, int( &
                total_component_slots(context, dynamic_type), c_int64_t) * 4_c_int64_t)
        end if
        source_data = context%symbols(source_index)%element_address
        if (.not. emit_malloc(context%session, size_bytes, data_ptr, error_msg)) return
        if (.not. emit_memcpy(context%session, data_ptr, source_data, size_bytes, &
                error_msg)) return
        if (.not. context%symbols(source_index)%is_polymorphic) then
            call deep_copy_derived_array_element_components(context, data_ptr, &
                source_data, dynamic_type, error_msg)
            if (len_trim(error_msg) > 0) return
        end if

        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, error_msg)) &
            return
        if (.not. emit_ptr_offset(context%session, descriptor, &
                int(POLYMORPHIC_DESCRIPTOR_DECLARED_TYPE_OFFSET, c_int64_t), &
                field_addr, error_msg)) return
        call type_identity(context, declared_type, declared_id, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i64_store(context%session, declared_id, field_addr, &
                error_msg)) return
        if (.not. emit_ptr_offset(context%session, descriptor, &
                int(POLYMORPHIC_DESCRIPTOR_DYNAMIC_TYPE_OFFSET, c_int64_t), &
                field_addr, error_msg)) return
        if (.not. emit_i64_store(context%session, dynamic_id, field_addr, &
                error_msg)) return
        if (.not. emit_ptr_offset(context%session, descriptor, &
                int(POLYMORPHIC_DESCRIPTOR_OWNERSHIP_OFFSET, c_int64_t), &
                field_addr, error_msg)) return
        if (.not. emit_i32_store(context%session, i32_immediate(context%session, &
                int(POLYMORPHIC_OWNERSHIP_OWNED, c_int64_t)), field_addr, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_polymorphic_component_assignment

    subroutine lower_derived_array_component_assignment(arena, node, context, &
                                                        error_msg)
        ! arr%component = rhs for a scalar intrinsic component projected across
        ! a fixed-size derived array. The projection is strided by one complete
        ! derived instance, so it cannot use the ordinary flat array path.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, addr
        integer, allocatable :: flat(:)
        integer :: symbol_index, type_index, component_index, comp_kind
        integer :: extent, i
        logical :: broadcast

        call resolve_derived_array_component(arena, node%target_index, context, &
                                             symbol_index, type_index, &
                                             component_index, error_msg)
        if (len_trim(error_msg) > 0) return
        comp_kind = component_kind(context, type_index, component_index)
        if (comp_kind == VALUE_CHARACTER) then
            call unsupported_feature_error('derived array component assignment', &
                node%line, node%column, 'character component projections are not '// &
                'supported', error_msg)
            return
        end if
        extent = derived_array_component_extent(context, symbol_index)
        if (extent <= 0) then
            error_msg = 'derived array component assignment requires a positive '// &
                        'extent'
            return
        end if

        broadcast = is_scalar_broadcast_rhs(arena, node%value_index, context)
        if (broadcast) then
            call lower_component_rhs_value(arena, node%value_index, comp_kind, &
                                           context, value, error_msg)
            if (len_trim(error_msg) > 0) return
        else if (node_exists(arena, node%value_index)) then
            select type (rhs => arena%entries(node%value_index)%node)
            type is (array_literal_node)
                if (is_implied_do_constructor(arena, rhs) .or. &
                    .not. allocated(rhs%element_indices)) then
                    error_msg = 'derived array component assignment requires an '// &
                                'explicit array constructor'
                    return
                end if
                allocate (flat(0))
                call flatten_constructor_elements(arena, rhs%element_indices, flat, &
                                                  error_msg)
                if (len_trim(error_msg) > 0) return
                if (size(flat) /= extent) then
                    error_msg = 'derived array component constructor size does not '// &
                                'match the target extent'
                    return
                end if
            class default
                ! A whole-array identifier or component source is loaded below.
            end select
        end if

        do i = 0, extent - 1
            if (.not. broadcast) then
                if (allocated(flat)) then
                    call lower_component_rhs_value(arena, flat(i + 1), comp_kind, &
                                                   context, value, error_msg)
                else
                    call load_derived_array_component_source(arena, node%value_index, &
                        comp_kind, extent, i, context, value, error_msg)
                end if
                if (len_trim(error_msg) > 0) return
            end if
            call derived_array_component_address_at(context, symbol_index, &
                type_index, component_index, &
                i32_immediate(context%session, int(i, c_int64_t)), addr, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_typed_component_store(context, comp_kind, value, addr, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        call set_empty(error_msg)
    end subroutine lower_derived_array_component_assignment

    subroutine load_derived_array_component_source(arena, value_index, comp_kind, &
            extent, zero_based, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index, comp_kind, extent, zero_based
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: source_symbol, source_type, source_component
        type(lr_operand_desc_t) :: addr

        if (.not. node_exists(arena, value_index)) then
            error_msg = 'derived array component rhs is not an AST node'
            return
        end if
        if (is_identifier(arena, value_index)) then
            call get_identifier_name(arena, value_index, name, error_msg)
            if (len_trim(error_msg) > 0) return
            source_symbol = find_symbol_compat(context, name)
            if (source_symbol <= 0) then
                error_msg = 'derived array component rhs was not declared: '// &
                            trim(name)
                return
            end if
            if (.not. is_elementwise_array_operand(context, source_symbol)) then
                error_msg = 'derived array component assignment requires an array rhs'
                return
            end if
            if (.not. context%symbols(source_symbol)%is_allocatable) then
                if (context%symbols(source_symbol)%array_size /= extent) then
                    error_msg = 'derived array component rhs size does not match'
                    return
                end if
            end if
            call load_array_linear_element(context, source_symbol, &
                int(zero_based, c_int64_t), value, error_msg)
            return
        end if
        select type (rhs => arena%entries(value_index)%node)
        type is (component_access_node)
            call resolve_derived_array_component(arena, value_index, context, &
                                                 source_symbol, source_type, &
                                                 source_component, error_msg)
            if (len_trim(error_msg) > 0) return
            if (derived_array_component_extent(context, source_symbol) /= extent) then
                error_msg = 'derived array component rhs size does not match'
                return
            end if
            if (component_kind(context, source_type, source_component) /= comp_kind) then
                error_msg = 'derived array component rhs kind does not match'
                return
            end if
            call load_derived_array_component_linear(context, source_symbol, &
                source_type, source_component, zero_based, value, error_msg)
            return
        class default
        end select
        call unsupported_feature_error('derived array component assignment', &
            get_node_line(arena, value_index), get_node_column(arena, value_index), &
            'rhs must be a conforming array or explicit constructor', error_msg)
    end subroutine load_derived_array_component_source

    subroutine component_target_is_array(arena, target_index, context, is_array)
        ! True when obj%comp names a fixed-size array component of a plain
        ! derived variable, so the whole-component array assignment path applies.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: target_index
        type(lowering_context_t), intent(in) :: context
        logical, intent(out) :: is_array
        character(len=:), allocatable :: err
        integer :: symbol_index, type_index, component_index

        is_array = .false.
        call resolve_array_component(arena, target_index, context, symbol_index, &
                                     type_index, component_index, err)
        if (len_trim(err) == 0) is_array = .true.
    end subroutine component_target_is_array

    subroutine lower_derived_component_array_assignment(arena, node, context, &
                                                        error_msg)
        ! obj%v = rhs for a fixed-size intrinsic array component: an array
        ! constructor, a scalar broadcast, or a whole-array copy from another
        ! array. Character and derived-array components stay out of this path.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index, type_index, component_index, comp_kind, array_size

        call resolve_array_component(arena, node%target_index, context, &
                                     symbol_index, type_index, component_index, &
                                     error_msg)
        if (len_trim(error_msg) > 0) return
        comp_kind = component_kind(context, type_index, component_index)
        array_size = context%derived_types(type_index)% &
                     component_array_size(component_index)
        if (comp_kind == VALUE_CHARACTER) then
            call unsupported_feature_error('array component assignment', &
                node%line, node%column, 'character array component assignment '// &
                'is not supported', error_msg)
            return
        end if
        if (node_exists(arena, node%value_index)) then
            select type (rhs => arena%entries(node%value_index)%node)
            type is (array_literal_node)
                call store_component_array_constructor(arena, rhs, symbol_index, &
                    type_index, component_index, comp_kind, array_size, context, &
                    error_msg)
                return
            end select
        end if
        call store_component_array_copy(arena, node%value_index, symbol_index, &
            type_index, component_index, comp_kind, array_size, context, error_msg)
    end subroutine lower_derived_component_array_assignment

    subroutine store_component_array_constructor(arena, ctor, symbol_index, &
            type_index, component_index, comp_kind, array_size, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(array_literal_node), intent(in) :: ctor
        integer, intent(in) :: symbol_index, type_index, component_index
        integer, intent(in) :: comp_kind, array_size
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, addr
        integer, allocatable :: flat(:)
        integer :: i

        if (is_implied_do_constructor(arena, ctor) .or. &
            .not. allocated(ctor%element_indices)) then
            call unsupported_feature_error('array component assignment', &
                ctor%line, ctor%column, 'only an explicit array constructor '// &
                'is supported for array components', error_msg)
            return
        end if
        allocate (flat(0))
        call flatten_constructor_elements(arena, ctor%element_indices, flat, &
                                          error_msg)
        if (len_trim(error_msg) > 0) return
        if (size(flat) /= array_size) then
            error_msg = 'array constructor element count does not match the '// &
                'declared component size'
            return
        end if
        do i = 1, array_size
            call lower_component_rhs_value(arena, flat(i), comp_kind, context, &
                                           value, error_msg)
            if (len_trim(error_msg) > 0) return
            call component_element_address_at(context, symbol_index, type_index, &
                                              component_index, i - 1, addr, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_typed_component_store(context, comp_kind, value, addr, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        call set_empty(error_msg)
    end subroutine store_component_array_constructor

    subroutine store_component_array_copy(arena, value_index, symbol_index, &
            type_index, component_index, comp_kind, array_size, context, error_msg)
        ! obj%v = scalar (broadcast) or obj%v = other_array (elementwise copy
        ! from a plain array variable or another array component).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        integer, intent(in) :: symbol_index, type_index, component_index
        integer, intent(in) :: comp_kind, array_size
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, addr
        logical :: broadcast
        integer :: i

        broadcast = is_scalar_broadcast_rhs(arena, value_index, context)
        if (broadcast) then
            call lower_component_rhs_value(arena, value_index, comp_kind, context, &
                                           value, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        do i = 1, array_size
            if (.not. broadcast) then
                call load_component_array_source(arena, value_index, comp_kind, &
                    array_size, i - 1, context, value, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            call component_element_address_at(context, symbol_index, type_index, &
                                              component_index, i - 1, addr, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_typed_component_store(context, comp_kind, value, addr, &
                                            error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        call set_empty(error_msg)
    end subroutine store_component_array_copy

    subroutine load_component_array_source(arena, value_index, comp_kind, &
            array_size, zero_based, context, value, error_msg)
        ! Load element zero_based of a whole-array RHS: a plain array variable or
        ! another fixed-size array component. Anything else declines.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index, comp_kind, array_size, zero_based
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr
        character(len=:), allocatable :: name
        integer :: sym, src_type, src_comp

        if (.not. node_exists(arena, value_index)) then
            error_msg = 'array component assignment rhs is not an AST node'
            return
        end if
        if (is_identifier(arena, value_index)) then
            call get_identifier_name(arena, value_index, name, error_msg)
            if (len_trim(error_msg) > 0) return
            sym = find_symbol_compat(context, name)
            if (sym <= 0) then
                error_msg = 'array component assignment rhs was not declared: '// &
                            trim(name)
                return
            end if
            if (.not. is_elementwise_array_operand(context, sym)) then
                error_msg = 'array component assignment requires an array rhs'
                return
            end if
            if (context%symbols(sym)%array_size /= array_size) then
                error_msg = 'array component assignment rhs size does not match'
                return
            end if
            call load_array_linear_element(context, sym, &
                int(zero_based, c_int64_t), value, error_msg)
            return
        end if
        select type (rhs => arena%entries(value_index)%node)
        type is (component_access_node)
            call resolve_array_component(arena, value_index, context, sym, &
                                         src_type, src_comp, error_msg)
            if (len_trim(error_msg) > 0) return
            if (context%derived_types(src_type)% &
                component_array_size(src_comp) /= array_size) then
                error_msg = 'array component assignment rhs size does not match'
                return
            end if
            call component_element_address_at(context, sym, src_type, src_comp, &
                                              zero_based, addr, error_msg)
            if (len_trim(error_msg) > 0) return
            call emit_typed_component_load(context, comp_kind, addr, value, &
                                           error_msg)
            return
        end select
        call unsupported_feature_error('array component assignment', &
            get_node_line(arena, value_index), get_node_column(arena, value_index), &
            'this array component rhs form is not supported', error_msg)
    end subroutine load_component_array_source

    subroutine try_load_array_component_element(arena, access_index, zero_based, &
                                                context, value, handled, error_msg)
        ! Load element zero_based of an array component obj%v used as a whole-array
        ! operand. handled stays .false. when obj%v is not a fixed-size intrinsic
        ! array component, leaving the caller's other paths untouched.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: access_index, zero_based
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: addr
        integer :: sym, type_index, comp_index, comp_kind
        logical :: alloc_array

        handled = .false.
        call set_empty(error_msg)
        if (component_access_is_derived_array(arena, access_index, context)) then
            call resolve_derived_array_component(arena, access_index, context, sym, &
                                                 type_index, comp_index, error_msg)
            if (len_trim(error_msg) > 0) then
                call set_empty(error_msg)
                return
            end if
            call load_derived_array_component_linear(context, sym, type_index, &
                comp_index, zero_based, value, error_msg)
            if (len_trim(error_msg) > 0) return
            handled = .true.
            return
        end if
        alloc_array = .false.
        if (node_exists(arena, access_index)) then
            select type (access => arena%entries(access_index)%node)
            type is (component_access_node)
                alloc_array = component_access_is_alloc_array(arena, access, context)
            end select
        end if
        if (alloc_array) then
            select type (access => arena%entries(access_index)%node)
            type is (component_access_node)
                type_index = component_base_type_index(arena, access%base_expr_index, &
                                                       context)
                comp_index = find_derived_component(context, type_index, &
                                                    access%component_name)
            class default
                return
            end select
            if (component_alloc_rank_at(context, type_index, comp_index) /= 1) return
            comp_kind = derived_component_access_kind_at(arena, access_index, context)
            if (comp_kind == VALUE_CHARACTER) return
            call alloc_array_component_descriptor(arena, access_index, context, &
                                                  addr, error_msg)
            if (len_trim(error_msg) > 0) return
            call load_alloc_component_element(context, addr, comp_kind, &
                                              i32_immediate(context%session, &
                                                            int(zero_based, c_int64_t)), &
                                              value, error_msg)
            if (len_trim(error_msg) > 0) return
            handled = .true.
            return
        end if
        call resolve_array_component(arena, access_index, context, sym, type_index, &
                                     comp_index, error_msg)
        if (len_trim(error_msg) > 0) then
            call set_empty(error_msg)
            return
        end if
        comp_kind = component_kind(context, type_index, comp_index)
        if (comp_kind == VALUE_CHARACTER) return
        call component_element_address_at(context, sym, type_index, comp_index, &
                                          zero_based, addr, error_msg)
        if (len_trim(error_msg) > 0) return
        call emit_typed_component_load(context, comp_kind, addr, value, error_msg)
        handled = .true.
    end subroutine try_load_array_component_element

    subroutine store_allocatable_component_value(context, slot_address, comp_kind, &
                                                 value, error_msg)
        ! Write a scalar allocatable component: load the inline data pointer from
        ! its slot, then store the value through that pointer. The component must
        ! already be allocated.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: slot_address
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(in) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: data_ptr

        if (.not. emit_ptr_load(context%session, slot_address, data_ptr, &
                                error_msg)) return
        call emit_typed_component_store(context, comp_kind, value, data_ptr, &
                                        error_msg)
    end subroutine store_allocatable_component_value

    subroutine lower_allocate_scalar_component(arena, target_index, context, &
                                               handled, error_msg)
        ! allocate(x%c) for a scalar allocatable component: malloc a typed slot
        ! and store its pointer into the component's inline descriptor. Leaves
        ! handled .false. for any other target so the caller keeps its own paths.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: target_index
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: slot_address, data_ptr
        integer :: comp_kind

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, target_index)) return
        select type (target => arena%entries(target_index)%node)
        type is (component_access_node)
            if (.not. component_access_is_allocatable(arena, target, context)) return
            if (component_access_is_polymorphic(arena, target, context)) then
                call lower_allocate_polymorphic_component(arena, target, context, &
                    handled, error_msg)
                return
            end if
            comp_kind = derived_component_access_kind(arena, target, context)
            call lower_derived_component_address(arena, target, context, &
                slot_address, error_msg, 'allocate component target')
            if (len_trim(error_msg) > 0) return
            if (.not. emit_malloc(context%session, &
                    i64_immediate(context%session, &
                        allocatable_elem_size(comp_kind)), data_ptr, error_msg)) &
                return
            if (.not. emit_ptr_store(context%session, data_ptr, slot_address, &
                                     error_msg)) return
            handled = .true.
        end select
    end subroutine lower_allocate_scalar_component

    subroutine lower_allocate_polymorphic_component(arena, target, context, &
                                                     handled, error_msg)
        ! Allocate a polymorphic component at its declared type. A later
        ! intrinsic assignment may replace the data block with an extension.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: descriptor, data_ptr, field_addr, declared_id
        integer :: base_type, component_index, declared_type
        integer(c_int64_t) :: bytes

        handled = .false.
        call set_empty(error_msg)
        base_type = component_base_type_index(arena, target%base_expr_index, context)
        if (base_type <= 0) return
        component_index = find_derived_component(context, base_type, &
            target%component_name)
        if (component_index <= 0) return
        declared_type = context%derived_types(base_type)%component_type_index( &
            component_index)
        bytes = int(total_component_slots(context, declared_type), c_int64_t) * &
            4_c_int64_t
        call lower_derived_component_address(arena, target, context, descriptor, &
            error_msg, 'allocate polymorphic component target')
        if (len_trim(error_msg) > 0) return
        if (.not. emit_malloc(context%session, i64_immediate(context%session, bytes), &
                data_ptr, error_msg)) return
        if (.not. emit_ptr_store(context%session, data_ptr, descriptor, error_msg)) &
            return
        if (.not. emit_ptr_offset(context%session, descriptor, &
                int(POLYMORPHIC_DESCRIPTOR_DECLARED_TYPE_OFFSET, c_int64_t), &
                field_addr, error_msg)) return
        call type_identity(context, declared_type, declared_id, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i64_store(context%session, declared_id, field_addr, &
                error_msg)) return
        if (.not. emit_ptr_offset(context%session, descriptor, &
                int(POLYMORPHIC_DESCRIPTOR_DYNAMIC_TYPE_OFFSET, c_int64_t), &
                field_addr, error_msg)) return
        if (.not. emit_i64_store(context%session, declared_id, field_addr, &
                error_msg)) return
        if (.not. emit_ptr_offset(context%session, descriptor, &
                int(POLYMORPHIC_DESCRIPTOR_OWNERSHIP_OFFSET, c_int64_t), &
                field_addr, error_msg)) return
        if (.not. emit_i32_store(context%session, i32_immediate(context%session, &
                int(POLYMORPHIC_OWNERSHIP_OWNED, c_int64_t)), field_addr, &
                error_msg)) return
        handled = .true.
    end subroutine lower_allocate_polymorphic_component

    subroutine lower_allocate_array_component(arena, target_index, context, &
                                              handled, error_msg)
        ! allocate(obj%comp(n)), allocate(obj%comp(m,n)), or
        ! allocate(obj%comp(m,n,p)) for a bounded-rank intrinsic allocatable
        ! allocatable array component: malloc the runtime-sized data block and
        ! store one i64 extent per dimension after the data pointer. Leaves
        ! handled .false. for any other target so the caller keeps its own paths.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: target_index
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr, n_i32, n_i64, bytes_i64
        type(lr_operand_desc_t) :: n2_i32, n2_i64, n3_i32, n3_i64, n4_i32, n4_i64
        type(lr_operand_desc_t) :: total_i64
        type(lr_operand_desc_t) :: total12_i64, total123_i64
        integer :: comp_kind, base_type, comp_index, inner_bytes, comp_rank
        integer :: component_access_index, shape_index, shape_index2, shape_index3, shape_index4

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, target_index)) return
        inner_bytes = 0
        shape_index2 = 0
        shape_index3 = 0
        shape_index4 = 0
        select type (target => arena%entries(target_index)%node)
        type is (call_or_subscript_node)
            if (target%base_expr_index <= 0) return
            if (.not. allocated(target%arg_indices)) return
            if (size(target%arg_indices) < 1 .or. size(target%arg_indices) > 4) return
            component_access_index = target%base_expr_index
            shape_index = target%arg_indices(1)
            if (size(target%arg_indices) == 2) shape_index2 = target%arg_indices(2)
            if (size(target%arg_indices) == 3) then
                shape_index2 = target%arg_indices(2)
                shape_index3 = target%arg_indices(3)
            else if (size(target%arg_indices) == 4) then
                shape_index2 = target%arg_indices(2)
                shape_index3 = target%arg_indices(3)
                shape_index4 = target%arg_indices(4)
            end if
        type is (array_slice_node)
            if (target%array_index <= 0 .or. target%num_dimensions /= 1) return
            component_access_index = target%array_index
            shape_index = target%bounds_indices(1)
        class default
            return
        end select

        if (.not. node_exists(arena, component_access_index)) return
        select type (base => arena%entries(component_access_index)%node)
            type is (component_access_node)
                if (.not. component_access_is_alloc_array(arena, base, context)) &
                    return
                comp_kind = derived_component_access_kind(arena, base, context)
                if (comp_kind == VALUE_CHARACTER) then
                    error_msg = 'character allocatable array component allocation '// &
                                'is not supported'
                    return
                end if
                base_type = component_base_type_index(arena, base%base_expr_index, &
                                                      context)
                if (base_type > 0) then
                    comp_index = find_derived_component(context, base_type, &
                                                        base%component_name)
                    if (comp_index > 0) then
                        comp_rank = component_alloc_rank_at(context, base_type, &
                                                            comp_index)
                        inner_bytes = alloc_derived_inner_bytes(context, base_type, &
                                                                comp_index)
                    else
                        comp_rank = 0
                    end if
                else
                    comp_rank = 0
                end if
                if (comp_rank < 1 .or. comp_rank > 4) then
                    error_msg = 'allocatable array component has unsupported rank'
                    return
                end if
                if ((comp_rank == 1 .and. shape_index2 > 0) .or. &
                    (comp_rank == 2 .and. (shape_index2 <= 0 .or. shape_index3 > 0)) .or. &
                    (comp_rank == 3 .and. (shape_index2 <= 0 .or. shape_index3 <= 0 .or. &
                                           shape_index4 > 0)) .or. &
                    (comp_rank == 4 .and. (shape_index2 <= 0 .or. shape_index3 <= 0 .or. &
                                           shape_index4 <= 0))) then
                    error_msg = 'allocate shape rank does not match allocatable '// &
                                'component rank'
                    return
                end if
            class default
                return
        end select

        call alloc_array_component_descriptor(arena, component_access_index, &
                                              context, desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_alloc_component_shape_extent(arena, shape_index, context, n_i32, &
                                                error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, n_i32, n_i64, &
                error_msg)) return
        n2_i32 = i32_immediate(context%session, 1_c_int64_t)
        n2_i64 = i64_immediate(context%session, 1_c_int64_t)
        n3_i32 = i32_immediate(context%session, 1_c_int64_t)
        n3_i64 = i64_immediate(context%session, 1_c_int64_t)
        n4_i32 = i32_immediate(context%session, 1_c_int64_t)
        n4_i64 = i64_immediate(context%session, 1_c_int64_t)
        if (comp_rank == 2) then
            call lower_alloc_component_shape_extent(arena, shape_index2, context, &
                                                    n2_i32, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, n2_i32, n2_i64, &
                    error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, n_i64, n2_i64, &
                    total_i64, error_msg)) return
        else if (comp_rank == 3) then
            call lower_alloc_component_shape_extent(arena, shape_index2, context, &
                                                    n2_i32, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, n2_i32, n2_i64, &
                    error_msg)) return
            call lower_alloc_component_shape_extent(arena, shape_index3, context, &
                                                    n3_i32, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, n3_i32, n3_i64, &
                    error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, n_i64, n2_i64, &
                    total12_i64, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, total12_i64, &
                    n3_i64, total_i64, error_msg)) return
        else if (comp_rank == 4) then
            call lower_alloc_component_shape_extent(arena, shape_index2, context, &
                                                    n2_i32, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, n2_i32, n2_i64, &
                    error_msg)) return
            call lower_alloc_component_shape_extent(arena, shape_index3, context, &
                                                    n3_i32, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, n3_i32, n3_i64, &
                    error_msg)) return
            call lower_alloc_component_shape_extent(arena, shape_index4, context, &
                                                    n4_i32, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_to_i64(context%session, n4_i32, n4_i64, &
                    error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, n_i64, n2_i64, &
                    total12_i64, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, total12_i64, &
                    n3_i64, total123_i64, error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, total123_i64, &
                    n4_i64, total_i64, error_msg)) return
        else
            total_i64 = n_i64
        end if
        if (inner_bytes > 0) then
            ! Allocatable array of a derived element type: zero-initialise so
            ! every element's inline component descriptors start unallocated.
            if (.not. emit_calloc(context%session, total_i64, &
                    i64_immediate(context%session, &
                        int(inner_bytes, c_int64_t)), data_ptr, error_msg)) return
        else
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, total_i64, &
                    i64_immediate(context%session, &
                        allocatable_elem_size(comp_kind)), bytes_i64, &
                    error_msg)) return
            if (.not. emit_malloc(context%session, bytes_i64, data_ptr, &
                    error_msg)) return
        end if
        if (.not. emit_ptr_store(context%session, data_ptr, desc_addr, &
                                 error_msg)) return
        if (.not. emit_i64_store_at(context%session, n_i64, desc_addr, &
                8_c_int64_t, error_msg)) return
        if (comp_rank == 2) then
            if (.not. emit_i64_store_at(context%session, n2_i64, desc_addr, &
                    16_c_int64_t, error_msg)) return
        else if (comp_rank == 3) then
            if (.not. emit_i64_store_at(context%session, n2_i64, desc_addr, &
                    16_c_int64_t, error_msg)) return
            if (.not. emit_i64_store_at(context%session, n3_i64, desc_addr, &
                    24_c_int64_t, error_msg)) return
        else if (comp_rank == 4) then
            if (.not. emit_i64_store_at(context%session, n2_i64, desc_addr, &
                    16_c_int64_t, error_msg)) return
            if (.not. emit_i64_store_at(context%session, n3_i64, desc_addr, &
                    24_c_int64_t, error_msg)) return
            if (.not. emit_i64_store_at(context%session, n4_i64, desc_addr, &
                    32_c_int64_t, error_msg)) return
        end if
        handled = .true.
    end subroutine lower_allocate_array_component

    subroutine lower_alloc_component_shape_extent(arena, shape_index, context, &
                                                   extent, error_msg)
        ! Lower one allocate shape item. Explicit scalar extents and the
        ! existing lower:upper forms are accepted; the result is the number of
        ! elements in that dimension.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: shape_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: extent
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: lower, upper, difference

        if (.not. node_exists(arena, shape_index)) then
            error_msg = 'allocatable component shape is not an AST node'
            return
        end if
        select type (shape => arena%entries(shape_index)%node)
        type is (range_expression_node)
            lower = i32_immediate(context%session, 1_c_int64_t)
            if (shape%start_index > 0) then
                call lower_i32_expression(arena, shape%start_index, context, &
                                          lower, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            if (shape%end_index <= 0) then
                error_msg = 'allocatable component shape has no upper bound'
                return
            end if
            call lower_i32_expression(arena, shape%end_index, context, upper, &
                                      error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i32_binary(context%session, LR_OP_SUB, upper, lower, &
                    difference, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_ADD, difference, &
                    i32_immediate(context%session, 1_c_int64_t), extent, &
                    error_msg)) return
        type is (array_bounds_node)
            lower = i32_immediate(context%session, 1_c_int64_t)
            if (shape%lower_bound_index > 0) then
                call lower_i32_expression(arena, shape%lower_bound_index, context, &
                                          lower, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            if (shape%upper_bound_index <= 0) then
                error_msg = 'allocatable component shape has no upper bound'
                return
            end if
            call lower_i32_expression(arena, shape%upper_bound_index, context, &
                                      upper, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_i32_binary(context%session, LR_OP_SUB, upper, lower, &
                    difference, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_ADD, difference, &
                    i32_immediate(context%session, 1_c_int64_t), extent, &
                    error_msg)) return
        class default
            call lower_i32_expression(arena, shape_index, context, extent, &
                                      error_msg)
        end select
    end subroutine lower_alloc_component_shape_extent

    subroutine lower_alloc_array_component_assignment(arena, node, target, &
                                                      context, error_msg)
        ! obj%v = rhs for a rank-1 allocatable array component: reallocate the
        ! component to the rhs extent, then store each element in order. Supports
        ! an explicit array constructor and a whole plain-array or allocatable
        ! variable rhs whose extent is known at compile time.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: comp_kind, n, i, src_sym
        integer, allocatable :: flat(:)
        type(lr_operand_desc_t) :: desc_addr, data_ptr, elem_val
        logical :: from_ctor

        block
            integer :: base_type, comp_index
            base_type = component_base_type_index(arena, target%base_expr_index, &
                                                   context)
            comp_index = 0
            if (base_type > 0) comp_index = find_derived_component(context, &
                base_type, target%component_name)
            if (component_alloc_rank_at(context, base_type, comp_index) == 2) then
                call lower_alloc_rank2_component_assignment(arena, node, target, &
                                                            context, error_msg)
                return
            else if (component_alloc_rank_at(context, base_type, comp_index) == 3) then
                call lower_alloc_rank3_component_assignment(arena, node, target, &
                                                           context, error_msg)
                return
            else if (component_alloc_rank_at(context, base_type, comp_index) == 4) then
                call lower_alloc_rank4_component_assignment(arena, node, target, &
                                                           context, error_msg)
                return
            else if (component_alloc_rank_at(context, base_type, comp_index) /= 1) then
                call unsupported_feature_error('allocatable array component '// &
                    'assignment', target%line, target%column, &
                    'whole-component assignment supports rank-1 components only', &
                    error_msg)
                return
            end if
        end block
        comp_kind = derived_component_access_kind(arena, target, context)
        if (comp_kind == VALUE_DERIVED) then
            call lower_alloc_derived_array_component_assignment(arena, node, target, &
                                                                context, error_msg)
            return
        end if
        if (comp_kind == VALUE_CHARACTER) then
            call unsupported_feature_error('allocatable array component '// &
                'assignment', target%line, target%column, 'character allocatable '// &
                'array component assignment is not supported', error_msg)
            return
        end if
        ! A scalar rhs does NOT reallocate: F2018 7.2.3.3 broadcasts the
        ! scalar over the CURRENT shape, whose extent is a runtime property
        ! living in the component descriptor. Route it to the counted-loop
        ! broadcast before the realloc-on-extent classifier, which accepts
        ! only constructors and compile-time-sized array rhs forms.
        if (component_assign_rhs_is_scalar(arena, node%value_index, context)) then
            call lower_alloc_rank1_component_scalar_broadcast(arena, node, &
                                                               target, comp_kind, &
                                                               context, error_msg)
            return
        end if
        call alloc_component_assign_shape(arena, node%value_index, context, &
                                          from_ctor, flat, src_sym, n, error_msg)
        if (len_trim(error_msg) > 0) return
        call alloc_array_component_descriptor(arena, node%target_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        call realloc_alloc_component(context, desc_addr, comp_kind, n, data_ptr, &
                                     error_msg)
        if (len_trim(error_msg) > 0) return
        do i = 1, n
            if (from_ctor) then
                call lower_component_rhs_value(arena, flat(i), comp_kind, context, &
                                               elem_val, error_msg)
            else
                call load_array_linear_element(context, src_sym, &
                    int(i - 1, c_int64_t), elem_val, error_msg)
            end if
            if (len_trim(error_msg) > 0) return
            call store_alloc_component_element(context, data_ptr, comp_kind, &
                                               i - 1, elem_val, error_msg)
            if (len_trim(error_msg) > 0) return
        end do
        call set_empty(error_msg)
    end subroutine lower_alloc_array_component_assignment

    subroutine lower_alloc_rank2_component_assignment(arena, node, target, &
                                                       context, error_msg)
        ! Whole assignment for an intrinsic rank-2 allocatable component.  A
        ! rank-2 whole-array source supplies both descriptor extents; a scalar
        ! or flat constructor writes the already allocated target in its
        ! column-major linear order.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr, value
        type(lr_operand_desc_t) :: extent1, extent2_i64, extent2_i32
        type(lr_operand_desc_t) :: total_extent, entry_idx, header_idx, backedge_idx
        type(lr_operand_desc_t) :: condition, next_idx
        integer :: comp_kind, source_sym, i, n, n1, n2
        integer :: entry_block, header_block, body_block, latch_block, exit_block
        integer :: idx_vreg
        integer, allocatable :: flat(:)
        character(len=:), allocatable :: name
        logical :: is_constructor, is_scalar

        call set_empty(error_msg)
        comp_kind = derived_component_access_kind(arena, target, context)
        if (comp_kind == VALUE_DERIVED .or. comp_kind == VALUE_CHARACTER) then
            call unsupported_feature_error('rank-2 allocatable array component assignment', &
                target%line, target%column, 'only integer, real, and logical '// &
                'allocatable array components are supported', error_msg)
            return
        end if

        call alloc_array_component_descriptor(arena, node%target_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        is_constructor = .false.
        is_scalar = .false.
        source_sym = 0
        n1 = 0
        n2 = 0
        if (.not. node_exists(arena, node%value_index)) then
            error_msg = 'rank-2 allocatable component assignment rhs is not a node'
            return
        end if
        select type (rhs => arena%entries(node%value_index)%node)
        type is (array_literal_node)
            if (is_implied_do_constructor(arena, rhs) .or. &
                .not. allocated(rhs%element_indices)) then
                call unsupported_feature_error('rank-2 allocatable array component '// &
                    'assignment', rhs%line, rhs%column, &
                    'only an explicit array constructor is supported', error_msg)
                return
            end if
            call unsupported_feature_error('rank-2 allocatable array component '// &
                'assignment', rhs%line, rhs%column, &
                'an array constructor is rank 1; use a rank-2 whole-array rhs', &
                error_msg)
            return
        class default
            if (is_identifier(arena, node%value_index)) then
                call get_identifier_name(arena, node%value_index, name, error_msg)
                if (len_trim(error_msg) > 0) return
                source_sym = find_symbol_compat(context, name)
                if (source_sym <= 0) then
                    error_msg = 'rank-2 allocatable component assignment rhs was not '// &
                        'declared: '//trim(name)
                    return
                end if
                if (context%symbols(source_sym)%array_rank == 0) then
                    is_scalar = .true.
                else if (context%symbols(source_sym)%array_rank == 2) then
                    n1 = context%symbols(source_sym)%array_dim_sizes(1)
                    n2 = context%symbols(source_sym)%array_dim_sizes(2)
                    if (n1 <= 0 .or. n2 <= 0) then
                        error_msg = 'rank-2 whole-array rhs has no positive shape'
                        return
                    end if
                else
                    call unsupported_feature_error('rank-2 allocatable array component '// &
                        'assignment', get_node_line(arena, node%value_index), &
                        get_node_column(arena, node%value_index), &
                        'a whole-array rhs must also have rank 2', error_msg)
                    return
                end if
            else
                select type (rhs => arena%entries(node%value_index)%node)
                type is (call_or_subscript_node)
                    if (rhs%base_expr_index > 0 .or. .not. allocated(rhs%name) .or. &
                        (allocated(rhs%arg_indices) .and. &
                         size(rhs%arg_indices) /= 0)) then
                        is_scalar = .true.
                    else
                        name = rhs%name
                        source_sym = find_symbol_compat(context, name)
                        if (source_sym <= 0) then
                            error_msg = 'rank-2 allocatable component assignment rhs '// &
                                'was not declared: '//trim(name)
                            return
                        end if
                        if (context%symbols(source_sym)%array_rank /= 2) then
                            call unsupported_feature_error( &
                                'rank-2 allocatable array component assignment', &
                                get_node_line(arena, node%value_index), &
                                get_node_column(arena, node%value_index), &
                                'a whole-array rhs must also have rank 2', error_msg)
                            return
                        end if
                        n1 = context%symbols(source_sym)%array_dim_sizes(1)
                        n2 = context%symbols(source_sym)%array_dim_sizes(2)
                        if (n1 <= 0 .or. n2 <= 0) then
                            error_msg = 'rank-2 whole-array rhs has no positive shape'
                            return
                        end if
                    end if
                class default
                    is_scalar = .true.
                end select
            end if
        end select

        if (source_sym > 0 .and. .not. is_scalar .and. .not. is_constructor) then
            call realloc_alloc_component_rank2(context, desc_addr, comp_kind, n1, n2, &
                                                data_ptr, error_msg)
            if (len_trim(error_msg) > 0) return
            n = n1 * n2
            do i = 1, n
                call load_array_linear_element(context, source_sym, &
                    int(i - 1, c_int64_t), value, error_msg)
                if (len_trim(error_msg) > 0) return
                call store_alloc_component_element(context, data_ptr, comp_kind, &
                                                   i - 1, value, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
            return
        end if

        if (is_constructor) then
            do i = 1, n
                call lower_component_rhs_value(arena, flat(i), comp_kind, context, &
                                               value, error_msg)
                if (len_trim(error_msg) > 0) return
                call store_alloc_component_element_runtime(context, desc_addr, &
                    comp_kind, i32_immediate(context%session, int(i - 1, c_int64_t)), &
                    value, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
            return
        end if

        call lower_component_rhs_value(arena, node%value_index, comp_kind, context, &
                                       value, error_msg)
        if (len_trim(error_msg) > 0) return
        call alloc_component_extent_i32(context, desc_addr, extent1, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 16_c_int64_t, &
                                   extent2_i64, error_msg)) return
        if (.not. emit_liric_i64_to_i32(context%session, extent2_i64, extent2_i32, &
                                        error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, extent2_i32, &
                                  total_extent, error_msg)) return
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
        if (idx_vreg <= 0) then
            error_msg = 'LIRIC could not reserve a rank-2 component index vreg'
            return
        end if
        backedge_idx = i32_vreg(context%session, idx_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_idx, entry_block, &
                backedge_idx, latch_block, header_idx, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_idx, &
                total_extent, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                exit_block, error_msg)) return
        if (.not. set_liric_block(context%session, body_block, error_msg)) return
        context%current_block_id = body_block
        context%current_block_terminated = .false.
        call store_alloc_component_element_runtime(context, desc_addr, comp_kind, &
            header_idx, value, error_msg)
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
    end subroutine lower_alloc_rank2_component_assignment

    subroutine lower_alloc_rank3_component_assignment(arena, node, target, &
                                                       context, error_msg)
        ! Whole assignment for an intrinsic rank-3 allocatable component. A
        ! rank-3 whole-array source reallocates the component to its shape;
        ! scalar assignment fills the existing allocation in column-major order.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr, value
        type(lr_operand_desc_t) :: extent1, extent2_i64, extent3_i64
        type(lr_operand_desc_t) :: extent2_i32, extent3_i32, total12, total_extent
        type(lr_operand_desc_t) :: entry_idx, header_idx, backedge_idx
        type(lr_operand_desc_t) :: condition, next_idx
        integer :: comp_kind, source_sym, i, n, n1, n2, n3
        integer :: entry_block, header_block, body_block, latch_block, exit_block
        integer :: idx_vreg
        character(len=:), allocatable :: name
        logical :: is_scalar

        call set_empty(error_msg)
        comp_kind = derived_component_access_kind(arena, target, context)
        if (comp_kind == VALUE_DERIVED .or. comp_kind == VALUE_CHARACTER) then
            call unsupported_feature_error('rank-3 allocatable array component assignment', &
                target%line, target%column, 'only integer, real, and logical '// &
                'allocatable array components are supported', error_msg)
            return
        end if
        call alloc_array_component_descriptor(arena, node%target_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        source_sym = 0
        is_scalar = .false.
        n1 = 0
        n2 = 0
        n3 = 0
        if (.not. node_exists(arena, node%value_index)) then
            error_msg = 'rank-3 allocatable component assignment rhs is not a node'
            return
        end if
        select type (rhs => arena%entries(node%value_index)%node)
        type is (array_literal_node)
            call unsupported_feature_error('rank-3 allocatable array component '// &
                'assignment', rhs%line, rhs%column, &
                'an array constructor is rank 1; use a rank-3 whole-array rhs', &
                error_msg)
            return
        class default
            if (is_identifier(arena, node%value_index)) then
                call get_identifier_name(arena, node%value_index, name, error_msg)
                if (len_trim(error_msg) > 0) return
                source_sym = find_symbol_compat(context, name)
                if (source_sym <= 0) then
                    error_msg = 'rank-3 allocatable component assignment rhs was not '// &
                        'declared: '//trim(name)
                    return
                end if
                if (context%symbols(source_sym)%array_rank == 0) then
                    is_scalar = .true.
                else if (context%symbols(source_sym)%array_rank == 3) then
                    n1 = context%symbols(source_sym)%array_dim_sizes(1)
                    n2 = context%symbols(source_sym)%array_dim_sizes(2)
                    n3 = context%symbols(source_sym)%array_dim_sizes(3)
                else
                    call unsupported_feature_error( &
                        'rank-3 allocatable array component assignment', &
                        get_node_line(arena, node%value_index), &
                        get_node_column(arena, node%value_index), &
                        'a whole-array rhs must also have rank 3', error_msg)
                    return
                end if
            else
                select type (rhs => arena%entries(node%value_index)%node)
                type is (call_or_subscript_node)
                    if (rhs%base_expr_index > 0 .or. .not. allocated(rhs%name) .or. &
                        (allocated(rhs%arg_indices) .and. &
                         size(rhs%arg_indices) /= 0)) then
                        is_scalar = .true.
                    else
                        name = rhs%name
                        source_sym = find_symbol_compat(context, name)
                        if (source_sym <= 0) then
                            error_msg = 'rank-3 allocatable component assignment rhs '// &
                                'was not declared: '//trim(name)
                            return
                        end if
                        if (context%symbols(source_sym)%array_rank /= 3) then
                            call unsupported_feature_error( &
                                'rank-3 allocatable array component assignment', &
                                get_node_line(arena, node%value_index), &
                                get_node_column(arena, node%value_index), &
                                'a whole-array rhs must also have rank 3', error_msg)
                            return
                        end if
                        n1 = context%symbols(source_sym)%array_dim_sizes(1)
                        n2 = context%symbols(source_sym)%array_dim_sizes(2)
                        n3 = context%symbols(source_sym)%array_dim_sizes(3)
                    end if
                class default
                    is_scalar = .true.
                end select
            end if
        end select

        if (.not. is_scalar) then
            if (n1 <= 0 .or. n2 <= 0 .or. n3 <= 0) then
                error_msg = 'rank-3 whole-array rhs has no positive shape'
                return
            end if
            call realloc_alloc_component_rank3(context, desc_addr, comp_kind, n1, n2, n3, &
                                                data_ptr, error_msg)
            if (len_trim(error_msg) > 0) return
            n = n1 * n2 * n3
            do i = 1, n
                call load_array_linear_element(context, source_sym, &
                    int(i - 1, c_int64_t), value, error_msg)
                if (len_trim(error_msg) > 0) return
                call store_alloc_component_element(context, data_ptr, comp_kind, &
                                                   i - 1, value, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
            return
        end if

        call lower_component_rhs_value(arena, node%value_index, comp_kind, context, &
                                       value, error_msg)
        if (len_trim(error_msg) > 0) return
        call alloc_component_extent_i32(context, desc_addr, extent1, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 16_c_int64_t, &
                                   extent2_i64, error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 24_c_int64_t, &
                                   extent3_i64, error_msg)) return
        if (.not. emit_liric_i64_to_i32(context%session, extent2_i64, extent2_i32, &
                                        error_msg)) return
        if (.not. emit_liric_i64_to_i32(context%session, extent3_i64, extent3_i32, &
                                        error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, extent2_i32, &
                                  total12, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, total12, extent3_i32, &
                                  total_extent, error_msg)) return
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
        if (idx_vreg <= 0) then
            error_msg = 'LIRIC could not reserve a rank-3 component index vreg'
            return
        end if
        backedge_idx = i32_vreg(context%session, idx_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_idx, entry_block, &
                backedge_idx, latch_block, header_idx, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_idx, &
                total_extent, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                exit_block, error_msg)) return
        if (.not. set_liric_block(context%session, body_block, error_msg)) return
        context%current_block_id = body_block
        context%current_block_terminated = .false.
        call store_alloc_component_element_runtime(context, desc_addr, comp_kind, &
            header_idx, value, error_msg)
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
    end subroutine lower_alloc_rank3_component_assignment

    subroutine lower_alloc_rank4_component_assignment(arena, node, target, &
                                                       context, error_msg)
        ! Whole assignment for an intrinsic rank-4 allocatable component. A
        ! rank-4 whole-array source reallocates the component to its shape;
        ! scalar assignment fills the existing allocation in column-major order.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr, value
        type(lr_operand_desc_t) :: extent1, extent2_i64, extent3_i64, extent4_i64
        type(lr_operand_desc_t) :: extent2_i32, extent3_i32, extent4_i32
        type(lr_operand_desc_t) :: total12, total123, total_extent
        type(lr_operand_desc_t) :: entry_idx, header_idx, backedge_idx
        type(lr_operand_desc_t) :: condition, next_idx
        integer :: comp_kind, source_sym, i, n, n1, n2, n3, n4
        integer :: entry_block, header_block, body_block, latch_block, exit_block
        integer :: idx_vreg
        character(len=:), allocatable :: name
        logical :: is_scalar

        call set_empty(error_msg)
        comp_kind = derived_component_access_kind(arena, target, context)
        if (comp_kind == VALUE_DERIVED .or. comp_kind == VALUE_CHARACTER) then
            call unsupported_feature_error('rank-4 allocatable array component assignment', &
                target%line, target%column, 'only integer, real, and logical '// &
                'allocatable array components are supported', error_msg)
            return
        end if
        call alloc_array_component_descriptor(arena, node%target_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        source_sym = 0
        is_scalar = .false.
        n1 = 0
        n2 = 0
        n3 = 0
        n4 = 0
        if (.not. node_exists(arena, node%value_index)) then
            error_msg = 'rank-4 allocatable component assignment rhs is not a node'
            return
        end if
        select type (rhs => arena%entries(node%value_index)%node)
        type is (array_literal_node)
            call unsupported_feature_error('rank-4 allocatable array component '// &
                'assignment', rhs%line, rhs%column, &
                'an array constructor is rank 1; use a rank-4 whole-array rhs', &
                error_msg)
            return
        class default
            if (is_identifier(arena, node%value_index)) then
                call get_identifier_name(arena, node%value_index, name, error_msg)
                if (len_trim(error_msg) > 0) return
                source_sym = find_symbol_compat(context, name)
                if (source_sym <= 0) then
                    error_msg = 'rank-4 allocatable component assignment rhs was not '// &
                        'declared: '//trim(name)
                    return
                end if
                if (context%symbols(source_sym)%array_rank == 0) then
                    is_scalar = .true.
                else if (context%symbols(source_sym)%array_rank == 4) then
                    n1 = context%symbols(source_sym)%array_dim_sizes(1)
                    n2 = context%symbols(source_sym)%array_dim_sizes(2)
                    n3 = context%symbols(source_sym)%array_dim_sizes(3)
                    n4 = context%symbols(source_sym)%array_dim_sizes(4)
                else
                    call unsupported_feature_error( &
                        'rank-4 allocatable array component assignment', &
                        get_node_line(arena, node%value_index), &
                        get_node_column(arena, node%value_index), &
                        'a whole-array rhs must also have rank 4', error_msg)
                    return
                end if
            else
                select type (rhs => arena%entries(node%value_index)%node)
                type is (call_or_subscript_node)
                    if (rhs%base_expr_index > 0 .or. .not. allocated(rhs%name) .or. &
                        (allocated(rhs%arg_indices) .and. &
                         size(rhs%arg_indices) /= 0)) then
                        is_scalar = .true.
                    else
                        name = rhs%name
                        source_sym = find_symbol_compat(context, name)
                        if (source_sym <= 0) then
                            error_msg = 'rank-4 allocatable component assignment rhs '// &
                                'was not declared: '//trim(name)
                            return
                        end if
                        if (context%symbols(source_sym)%array_rank /= 4) then
                            call unsupported_feature_error( &
                                'rank-4 allocatable array component assignment', &
                                get_node_line(arena, node%value_index), &
                                get_node_column(arena, node%value_index), &
                                'a whole-array rhs must also have rank 4', error_msg)
                            return
                        end if
                        n1 = context%symbols(source_sym)%array_dim_sizes(1)
                        n2 = context%symbols(source_sym)%array_dim_sizes(2)
                        n3 = context%symbols(source_sym)%array_dim_sizes(3)
                        n4 = context%symbols(source_sym)%array_dim_sizes(4)
                    end if
                class default
                    is_scalar = .true.
                end select
            end if
        end select

        if (.not. is_scalar) then
            if (n1 <= 0 .or. n2 <= 0 .or. n3 <= 0 .or. n4 <= 0) then
                error_msg = 'rank-4 whole-array rhs has no positive shape'
                return
            end if
            call realloc_alloc_component_rank4(context, desc_addr, comp_kind, &
                                                n1, n2, n3, n4, data_ptr, error_msg)
            if (len_trim(error_msg) > 0) return
            n = n1 * n2 * n3 * n4
            do i = 1, n
                call load_array_linear_element(context, source_sym, &
                    int(i - 1, c_int64_t), value, error_msg)
                if (len_trim(error_msg) > 0) return
                call store_alloc_component_element(context, data_ptr, comp_kind, &
                                                   i - 1, value, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
            return
        end if

        call lower_component_rhs_value(arena, node%value_index, comp_kind, context, &
                                       value, error_msg)
        if (len_trim(error_msg) > 0) return
        call alloc_component_extent_i32(context, desc_addr, extent1, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 16_c_int64_t, &
                                   extent2_i64, error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 24_c_int64_t, &
                                   extent3_i64, error_msg)) return
        if (.not. emit_i64_load_at(context%session, desc_addr, 32_c_int64_t, &
                                   extent4_i64, error_msg)) return
        if (.not. emit_liric_i64_to_i32(context%session, extent2_i64, extent2_i32, &
                                        error_msg)) return
        if (.not. emit_liric_i64_to_i32(context%session, extent3_i64, extent3_i32, &
                                        error_msg)) return
        if (.not. emit_liric_i64_to_i32(context%session, extent4_i64, extent4_i32, &
                                        error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent1, extent2_i32, &
                                  total12, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, total12, extent3_i32, &
                                  total123, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, total123, extent4_i32, &
                                  total_extent, error_msg)) return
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
        if (idx_vreg <= 0) then
            error_msg = 'LIRIC could not reserve a rank-4 component index vreg'
            return
        end if
        backedge_idx = i32_vreg(context%session, idx_vreg)
        if (.not. emit_liric_i32_phi(context%session, entry_idx, entry_block, &
                backedge_idx, latch_block, header_idx, error_msg)) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLT, header_idx, &
                total_extent, condition, error_msg)) return
        if (.not. emit_liric_condbr(context%session, condition, body_block, &
                exit_block, error_msg)) return
        if (.not. set_liric_block(context%session, body_block, error_msg)) return
        context%current_block_id = body_block
        context%current_block_terminated = .false.
        call store_alloc_component_element_runtime(context, desc_addr, comp_kind, &
            header_idx, value, error_msg)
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
    end subroutine lower_alloc_rank4_component_assignment

    subroutine lower_alloc_derived_array_component_assignment(arena, node, target, &
                                                              context, error_msg)
        ! Handle a derived allocatable component constructor that combines an
        ! existing derived array with one or more derived constructors. The old
        ! component is snapshotted first because the source and destination may
        ! be the same component (Fortran evaluates the whole RHS before store).
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: source_desc, target_desc, source_data
        type(lr_operand_desc_t) :: old_target_data, snapshot, new_data
        type(lr_operand_desc_t) :: source_extent, old_bytes, new_extent, new_bytes
        type(lr_operand_desc_t) :: offset_elements, offset_bytes, destination
        type(lr_operand_desc_t) :: next_offset
        integer :: type_index, component_index, element_type
        integer :: source_count, constructor_count, i, source_index
        integer(c_int64_t) :: element_bytes
        logical :: is_source

        call set_empty(error_msg)
        type_index = component_base_type_index(arena, target%base_expr_index, &
                                               context)
        if (type_index <= 0) then
            error_msg = 'allocatable derived array component has no base type'
            return
        end if
        component_index = find_derived_component(context, type_index, &
                                                 target%component_name)
        if (component_index <= 0) then
            error_msg = 'allocatable derived array component was not declared'
            return
        end if
        element_type = context%derived_types(type_index)% &
            component_type_index(component_index)
        if (element_type <= 0) then
            error_msg = 'allocatable derived array component has no element type'
            return
        end if
        if (.not. node_exists(arena, node%value_index)) then
            error_msg = 'allocatable derived array component rhs is not a node'
            return
        end if
        select type (rhs => arena%entries(node%value_index)%node)
        type is (array_literal_node)
            if (is_implied_do_constructor(arena, rhs) .or. &
                .not. allocated(rhs%element_indices)) then
                error_msg = 'allocatable derived array component requires an '// &
                            'explicit constructor'
                return
            end if
            source_count = 0
            constructor_count = 0
            source_index = 0
            do i = 1, size(rhs%element_indices)
                is_source = .false.
                if (node_exists(arena, rhs%element_indices(i))) then
                    select type (item => arena%entries(rhs%element_indices(i))%node)
                    type is (component_access_node)
                        if (component_access_is_alloc_array(arena, item, context)) then
                            is_source = .true.
                            source_count = source_count + 1
                            source_index = rhs%element_indices(i)
                        end if
                    end select
                end if
                if (is_source) then
                    cycle
                else if (is_derived_constructor_call(arena, &
                        rhs%element_indices(i), context, element_type)) then
                    constructor_count = constructor_count + 1
                else
                    error_msg = 'allocatable derived array component constructor '// &
                                'contains an unsupported element'
                    return
                end if
            end do
        class default
            error_msg = 'allocatable derived array component requires an array '// &
                        'constructor'
            return
        end select
        if (source_count /= 1) then
            error_msg = 'allocatable derived array component constructor requires '// &
                        'one existing derived array'
            return
        end if

        element_bytes = int(total_component_slots(context, element_type), &
                            c_int64_t) * 4_c_int64_t
        call alloc_array_component_descriptor(arena, source_index, context, &
                                              source_desc, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, source_desc, source_data, &
                                error_msg)) return
        if (.not. emit_i64_load_at(context%session, source_desc, 8_c_int64_t, &
                                   source_extent, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, source_extent, &
                i64_immediate(context%session, element_bytes), old_bytes, &
                error_msg)) return
        if (.not. emit_malloc(context%session, old_bytes, snapshot, error_msg)) return
        if (.not. emit_memcpy(context%session, snapshot, source_data, old_bytes, &
                              error_msg)) return

        call alloc_array_component_descriptor(arena, node%target_index, context, &
                                              target_desc, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_ptr_load(context%session, target_desc, old_target_data, &
                                error_msg)) return
        if (.not. emit_free(context%session, old_target_data, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, source_extent, &
                i64_immediate(context%session, int(constructor_count, c_int64_t)), &
                new_extent, error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, new_extent, &
                i64_immediate(context%session, element_bytes), new_bytes, &
                error_msg)) return
        if (.not. emit_malloc(context%session, new_bytes, new_data, error_msg)) return
        if (.not. emit_ptr_store(context%session, new_data, target_desc, &
                                 error_msg)) return
        if (.not. emit_i64_store_at(context%session, new_extent, target_desc, &
                                    8_c_int64_t, error_msg)) return

        offset_elements = i64_immediate(context%session, 0_c_int64_t)
        select type (rhs => arena%entries(node%value_index)%node)
        type is (array_literal_node)
            do i = 1, size(rhs%element_indices)
                is_source = .false.
                if (rhs%element_indices(i) == source_index) is_source = .true.
                if (is_source) then
                    if (.not. emit_i64_binary(context%session, LR_OP_MUL, &
                            offset_elements, i64_immediate(context%session, &
                                element_bytes), offset_bytes, error_msg)) return
                    if (.not. emit_ptr_offset_dyn(context%session, new_data, &
                            offset_bytes, destination, error_msg)) return
                    if (.not. emit_memcpy(context%session, destination, snapshot, &
                                          old_bytes, error_msg)) return
                    next_offset = offset_elements
                    if (.not. emit_i64_binary(context%session, LR_OP_ADD, &
                            next_offset, source_extent, offset_elements, &
                            error_msg)) return
                else
                    if (.not. emit_i64_binary(context%session, LR_OP_MUL, &
                            offset_elements, i64_immediate(context%session, &
                                element_bytes), offset_bytes, error_msg)) return
                    if (.not. emit_ptr_offset_dyn(context%session, new_data, &
                            offset_bytes, destination, error_msg)) return
                    call emit_nested_constructor_at_address(arena, &
                        rhs%element_indices(i), context, destination, element_type, &
                        error_msg)
                    if (len_trim(error_msg) > 0) return
                    next_offset = offset_elements
                    if (.not. emit_i64_binary(context%session, LR_OP_ADD, &
                            next_offset, i64_immediate(context%session, &
                                1_c_int64_t), offset_elements, error_msg)) return
                end if
            end do
        end select
        if (.not. emit_free(context%session, snapshot, error_msg)) return
        call set_empty(error_msg)
    end subroutine lower_alloc_derived_array_component_assignment

    subroutine lower_alloc_array_component_section_assignment(arena, node, target, &
                                                               context, error_msg)
        ! Assign a scalar or constructor to an allocatable component section.
        ! Whole sections use the descriptor extents and retain the descriptor's
        ! column-major linear layout. Scalar broadcast is supported through rank 4.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(array_slice_node), intent(in) :: target
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, data_ptr, value
        type(lr_operand_desc_t) :: second_extent_i64, second_extent_i32, total_extent
        type(lr_operand_desc_t), allocatable :: rhs_values(:)
        integer, allocatable :: flat(:)
        integer :: comp_kind, i, n, comp_rank, base_type, comp_index
        logical :: extent_handled
        integer(c_int32_t) :: entry_block, header_block, body_block, &
                              latch_block, exit_block, idx_vreg
        type(lr_operand_desc_t) :: extent, entry_idx, header_idx, backedge_idx
        type(lr_operand_desc_t) :: condition, next_idx

        call set_empty(error_msg)
        if (target%array_index <= 0) then
            error_msg = 'allocatable component section has no base'
            return
        end if
        select type (component => arena%entries(target%array_index)%node)
        type is (component_access_node)
            if (.not. component_access_is_alloc_array(arena, component, context)) then
                error_msg = 'array section is not an allocatable component'
                return
            end if
            comp_kind = derived_component_access_kind(arena, component, context)
            base_type = component_base_type_index(arena, component%base_expr_index, &
                                                  context)
            comp_index = 0
            if (base_type > 0) comp_index = find_derived_component(context, &
                                                                    base_type, &
                                                                    component%component_name)
            comp_rank = component_alloc_rank_at(context, base_type, comp_index)
            if (target%num_dimensions /= comp_rank) then
                error_msg = 'allocatable component section rank does not match '// &
                            'component rank'
                return
            end if
            if (comp_rank < 1 .or. comp_rank > 4) then
                error_msg = 'allocatable component section assignment supports '// &
                            'ranks 1 through 4 only'
                return
            end if
        class default
            error_msg = 'allocatable component section requires obj%component'
            return
        end select
        call alloc_array_component_descriptor(arena, target%array_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return

        if (node_exists(arena, node%value_index)) then
            select type (rhs => arena%entries(node%value_index)%node)
            type is (array_literal_node)
                if (is_implied_do_constructor(arena, rhs) .or. &
                    .not. allocated(rhs%element_indices)) then
                    error_msg = 'allocatable component section constructor is not supported'
                    return
                end if
                allocate (flat(0))
                call flatten_constructor_elements(arena, rhs%element_indices, flat, &
                                                  error_msg)
                if (len_trim(error_msg) > 0) return
                n = size(flat)
                allocate (rhs_values(n))
                do i = 1, n
                    call lower_component_rhs_value(arena, flat(i), comp_kind, context, &
                                                   rhs_values(i), error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
                call realloc_alloc_component(context, desc_addr, comp_kind, n, &
                                             data_ptr, error_msg)
                if (len_trim(error_msg) > 0) return
                do i = 1, n
                    call store_alloc_component_element(context, data_ptr, comp_kind, &
                                                       i - 1, rhs_values(i), error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
                return
            class default
            end select
        end if

        call lower_component_rhs_value(arena, node%value_index, comp_kind, context, &
                                       value, error_msg)
        if (len_trim(error_msg) > 0) return
        idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg == 0_c_int32_t) idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve a positive component index vreg'
            return
        end if
        call alloc_component_extent_i32(context, desc_addr, extent, error_msg)
        if (len_trim(error_msg) > 0) return
        if (comp_rank == 2) then
            if (.not. emit_i64_load_at(context%session, desc_addr, 16_c_int64_t, &
                                       second_extent_i64, error_msg)) return
            if (.not. emit_liric_i64_to_i32(context%session, second_extent_i64, &
                                            second_extent_i32, error_msg)) return
            if (.not. emit_i32_binary(context%session, LR_OP_MUL, extent, &
                                      second_extent_i32, total_extent, error_msg)) return
            extent = total_extent
        else if (comp_rank >= 3) then
            call lower_alloc_array_component_size(arena, target%array_index, context, &
                                                  extent, extent_handled, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. extent_handled) then
                error_msg = 'allocatable component section extent was not handled'
                return
            end if
        end if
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
        call store_alloc_component_element_runtime(context, desc_addr, comp_kind, &
                                                   header_idx, value, error_msg)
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
    end subroutine lower_alloc_array_component_section_assignment

    logical function component_assign_rhs_is_scalar(arena, value_index, context)
        ! Classify the rhs of a whole-component assignment: an array
        ! constructor or an array-valued identifier is NOT scalar; a
        ! literal, a scalar identifier, or a scalar expression IS.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable :: name
        character(len=:), allocatable :: id_err
        integer :: sym

        component_assign_rhs_is_scalar = .false.
        if (.not. node_exists(arena, value_index)) return
        select type (rhs => arena%entries(value_index)%node)
        type is (array_literal_node)
            return
        type is (call_or_subscript_node)
            if (.not. allocated(rhs%name)) then
                component_assign_rhs_is_scalar = .true.
                return
            end if
            if (allocated(rhs%arg_indices) .and. size(rhs%arg_indices) > 0) then
                component_assign_rhs_is_scalar = .true.
                return
            end if
            sym = find_symbol_compat(context, rhs%name)
            if (sym > 0) then
                if (context%symbols(sym)%is_array) return
            end if
            component_assign_rhs_is_scalar = .true.
            return
        class default
            if (is_identifier(arena, value_index)) then
                call get_identifier_name(arena, value_index, name, id_err)
                if (len_trim(id_err) > 0) return
                sym = find_symbol_compat(context, name)
                if (sym > 0 .and. context%symbols(sym)%is_array) return
            end if
            component_assign_rhs_is_scalar = .true.
        end select
    end function component_assign_rhs_is_scalar

    subroutine lower_alloc_rank1_component_scalar_broadcast(arena, node, target, &
                                                             comp_kind, context, &
                                                             error_msg)
        ! obj%v = scalar for a rank-1 allocatable array component: broadcast
        ! the scalar into the CURRENT shape, no reallocation. Extent comes
        ! from the component descriptor at runtime; the counted loop is the
        ! same header/phi/condbr idiom used by the component section
        ! assignment and the plain-allocatable scalar broadcast.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(component_access_node), intent(in) :: target
        integer, intent(in) :: comp_kind
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: desc_addr, value, extent, entry_idx
        type(lr_operand_desc_t) :: header_idx, backedge_idx, condition, next_idx
        integer :: idx_vreg
        integer :: entry_block, header_block, body_block, latch_block, exit_block

        call alloc_array_component_descriptor(arena, node%target_index, context, &
                                              desc_addr, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_component_rhs_value(arena, node%value_index, comp_kind, &
                                        context, value, error_msg)
        if (len_trim(error_msg) > 0) return
        call alloc_component_extent_i32(context, desc_addr, extent, error_msg)
        if (len_trim(error_msg) > 0) return
        idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg == 0_c_int32_t) idx_vreg = reserve_i32_vreg(context%session)
        if (idx_vreg <= 0_c_int32_t) then
            error_msg = 'LIRIC could not reserve a positive broadcast index vreg'
            return
        end if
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
        call store_alloc_component_element_runtime(context, desc_addr, comp_kind, &
                                                   header_idx, value, error_msg)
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
    end subroutine lower_alloc_rank1_component_scalar_broadcast

    subroutine store_alloc_component_element_runtime(context, desc_addr, comp_kind, &
                                                      index_i32, value, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: desc_addr, index_i32, value
        integer, intent(in) :: comp_kind
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: data_ptr, index_i64, byte_offset, addr

        if (.not. emit_ptr_load(context%session, desc_addr, data_ptr, error_msg)) return
        if (.not. emit_liric_i32_to_i64(context%session, index_i32, index_i64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_MUL, index_i64, &
                i64_immediate(context%session, &
                    int(allocatable_elem_size(comp_kind), c_int64_t)), byte_offset, &
                error_msg)) return
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, addr, &
                error_msg)) return
        if (.not. emit_allocatable_element_store(context, comp_kind, value, addr, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine store_alloc_component_element_runtime

    subroutine alloc_component_assign_shape(arena, value_index, context, &
                                            from_ctor, flat, src_sym, n, error_msg)
        ! Classify the rhs of a whole allocatable-array-component assignment:
        ! an explicit array constructor (from_ctor, flat holds element indices),
        ! or a whole array/allocatable variable of compile-time extent n (src_sym).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(in) :: context
        logical, intent(out) :: from_ctor
        integer, allocatable, intent(out) :: flat(:)
        integer, intent(out) :: src_sym, n
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name

        from_ctor = .false.
        src_sym = 0
        n = 0
        if (.not. node_exists(arena, value_index)) then
            error_msg = 'allocatable array component assignment rhs is not a node'
            return
        end if
        select type (rhs => arena%entries(value_index)%node)
        type is (array_literal_node)
            if (is_implied_do_constructor(arena, rhs) .or. &
                .not. allocated(rhs%element_indices)) then
                call unsupported_feature_error('allocatable array component '// &
                    'assignment', rhs%line, rhs%column, 'only an explicit array '// &
                    'constructor is supported for a constructor rhs', error_msg)
                return
            end if
            allocate (flat(0))
            call flatten_constructor_elements(arena, rhs%element_indices, flat, &
                                              error_msg)
            if (len_trim(error_msg) > 0) return
            n = size(flat)
            from_ctor = .true.
            call set_empty(error_msg)
            return
        end select
        if (.not. is_identifier(arena, value_index)) then
            call unsupported_feature_error('allocatable array component '// &
                'assignment', get_node_line(arena, value_index), &
                get_node_column(arena, value_index), 'this rhs form is not '// &
                'supported for an allocatable array component', error_msg)
            return
        end if
        call get_identifier_name(arena, value_index, name, error_msg)
        if (len_trim(error_msg) > 0) return
        src_sym = find_symbol_compat(context, name)
        if (src_sym <= 0) then
            error_msg = 'allocatable array component assignment rhs was not '// &
                        'declared: '//trim(name)
            return
        end if
        if (.not. is_elementwise_array_operand(context, src_sym)) then
            call unsupported_feature_error('allocatable array component '// &
                'assignment', get_node_line(arena, value_index), &
                get_node_column(arena, value_index), 'a whole-array rhs must be '// &
                'a compile-time-sized array', error_msg)
            return
        end if
        if (context%symbols(src_sym)%is_allocatable) then
            n = context%symbols(src_sym)%allocatable_static_size
        else
            n = context%symbols(src_sym)%array_size
        end if
        if (n <= 0) then
            call unsupported_feature_error('allocatable array component '// &
                'assignment', get_node_line(arena, value_index), &
                get_node_column(arena, value_index), 'a whole-array rhs must have '// &
                'a positive compile-time extent', error_msg)
            return
        end if
        call set_empty(error_msg)
    end subroutine alloc_component_assign_shape

    subroutine realloc_alloc_component(context, desc_addr, comp_kind, n, data_ptr, &
                                       error_msg)
        ! Size a rank-1 allocatable array component to n elements: free any
        ! current data (free(null) is a no-op on the default-nulled descriptor),
        ! malloc n * elem_size, then store the data pointer at byte 0 and the i64
        ! element extent at byte 8. Returns the fresh data pointer.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: desc_addr
        integer, intent(in) :: comp_kind, n
        type(lr_operand_desc_t), intent(out) :: data_ptr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: old_ptr, bytes, extent
        integer(c_int64_t) :: elem_size

        elem_size = allocatable_elem_size(comp_kind)
        if (.not. emit_ptr_load(context%session, desc_addr, old_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, old_ptr, error_msg)) return
        bytes = i64_immediate(context%session, int(n, c_int64_t) * elem_size)
        if (.not. emit_malloc(context%session, bytes, data_ptr, error_msg)) return
        if (.not. emit_ptr_store(context%session, data_ptr, desc_addr, error_msg)) &
            return
        extent = i64_immediate(context%session, int(n, c_int64_t))
        if (.not. emit_i64_store_at(context%session, extent, desc_addr, &
                8_c_int64_t, error_msg)) return
        call set_empty(error_msg)
    end subroutine realloc_alloc_component

    subroutine realloc_alloc_component_rank2(context, desc_addr, comp_kind, n1, n2, &
                                              data_ptr, error_msg)
        ! Reallocate a rank-2 intrinsic allocatable component and record both
        ! extents in the inline descriptor.  Element zero follows Fortran's
        ! column-major order: the first dimension is contiguous.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: desc_addr
        integer, intent(in) :: comp_kind, n1, n2
        type(lr_operand_desc_t), intent(out) :: data_ptr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: old_ptr, bytes, extent1, extent2
        integer(c_int64_t) :: elem_size, total

        elem_size = allocatable_elem_size(comp_kind)
        total = int(n1, c_int64_t) * int(n2, c_int64_t)
        if (.not. emit_ptr_load(context%session, desc_addr, old_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, old_ptr, error_msg)) return
        bytes = i64_immediate(context%session, total * elem_size)
        if (.not. emit_malloc(context%session, bytes, data_ptr, error_msg)) return
        if (.not. emit_ptr_store(context%session, data_ptr, desc_addr, error_msg)) &
            return
        extent1 = i64_immediate(context%session, int(n1, c_int64_t))
        extent2 = i64_immediate(context%session, int(n2, c_int64_t))
        if (.not. emit_i64_store_at(context%session, extent1, desc_addr, &
                                    8_c_int64_t, error_msg)) return
        if (.not. emit_i64_store_at(context%session, extent2, desc_addr, &
                                    16_c_int64_t, error_msg)) return
        call set_empty(error_msg)
    end subroutine realloc_alloc_component_rank2

    subroutine realloc_alloc_component_rank3(context, desc_addr, comp_kind, n1, n2, n3, &
                                              data_ptr, error_msg)
        ! Reallocate a rank-3 intrinsic allocatable component and record all
        ! three extents in the inline descriptor.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: desc_addr
        integer, intent(in) :: comp_kind, n1, n2, n3
        type(lr_operand_desc_t), intent(out) :: data_ptr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: old_ptr, bytes, extent1, extent2, extent3
        integer(c_int64_t) :: elem_size, total

        elem_size = allocatable_elem_size(comp_kind)
        total = int(n1, c_int64_t) * int(n2, c_int64_t) * int(n3, c_int64_t)
        if (.not. emit_ptr_load(context%session, desc_addr, old_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, old_ptr, error_msg)) return
        bytes = i64_immediate(context%session, total * elem_size)
        if (.not. emit_malloc(context%session, bytes, data_ptr, error_msg)) return
        if (.not. emit_ptr_store(context%session, data_ptr, desc_addr, error_msg)) &
            return
        extent1 = i64_immediate(context%session, int(n1, c_int64_t))
        extent2 = i64_immediate(context%session, int(n2, c_int64_t))
        extent3 = i64_immediate(context%session, int(n3, c_int64_t))
        if (.not. emit_i64_store_at(context%session, extent1, desc_addr, &
                                    8_c_int64_t, error_msg)) return
        if (.not. emit_i64_store_at(context%session, extent2, desc_addr, &
                                    16_c_int64_t, error_msg)) return
        if (.not. emit_i64_store_at(context%session, extent3, desc_addr, &
                                    24_c_int64_t, error_msg)) return
        call set_empty(error_msg)
    end subroutine realloc_alloc_component_rank3

    subroutine realloc_alloc_component_rank4(context, desc_addr, comp_kind, n1, n2, n3, n4, &
                                              data_ptr, error_msg)
        ! Reallocate a rank-4 intrinsic allocatable component and record all
        ! four extents in the inline descriptor.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: desc_addr
        integer, intent(in) :: comp_kind, n1, n2, n3, n4
        type(lr_operand_desc_t), intent(out) :: data_ptr
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: old_ptr, bytes, extent1, extent2, extent3, extent4
        integer(c_int64_t) :: elem_size, total

        elem_size = allocatable_elem_size(comp_kind)
        total = int(n1, c_int64_t) * int(n2, c_int64_t) * &
                int(n3, c_int64_t) * int(n4, c_int64_t)
        if (.not. emit_ptr_load(context%session, desc_addr, old_ptr, error_msg)) &
            return
        if (.not. emit_free(context%session, old_ptr, error_msg)) return
        bytes = i64_immediate(context%session, total * elem_size)
        if (.not. emit_malloc(context%session, bytes, data_ptr, error_msg)) return
        if (.not. emit_ptr_store(context%session, data_ptr, desc_addr, error_msg)) &
            return
        extent1 = i64_immediate(context%session, int(n1, c_int64_t))
        extent2 = i64_immediate(context%session, int(n2, c_int64_t))
        extent3 = i64_immediate(context%session, int(n3, c_int64_t))
        extent4 = i64_immediate(context%session, int(n4, c_int64_t))
        if (.not. emit_i64_store_at(context%session, extent1, desc_addr, &
                                    8_c_int64_t, error_msg)) return
        if (.not. emit_i64_store_at(context%session, extent2, desc_addr, &
                                    16_c_int64_t, error_msg)) return
        if (.not. emit_i64_store_at(context%session, extent3, desc_addr, &
                                    24_c_int64_t, error_msg)) return
        if (.not. emit_i64_store_at(context%session, extent4, desc_addr, &
                                    32_c_int64_t, error_msg)) return
        call set_empty(error_msg)
    end subroutine realloc_alloc_component_rank4

    subroutine store_alloc_component_element(context, data_ptr, comp_kind, &
                                             zero_based, value, error_msg)
        ! Store value at element zero_based of an allocatable array component whose
        ! data pointer is data_ptr.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: data_ptr
        integer, intent(in) :: comp_kind, zero_based
        type(lr_operand_desc_t), intent(in) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: off, addr

        off = i64_immediate(context%session, &
            int(zero_based, c_int64_t) * allocatable_elem_size(comp_kind))
        if (.not. emit_ptr_offset_dyn(context%session, data_ptr, off, addr, &
                error_msg)) return
        call emit_typed_component_store(context, comp_kind, value, addr, error_msg)
    end subroutine store_alloc_component_element

    subroutine lower_component_rhs_value(arena, value_index, comp_kind, context, &
                                         value, error_msg)
        ! Evaluate a scalar RHS in the component's kind so the store width and
        ! the value type agree.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        integer, intent(in) :: comp_kind
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        if (comp_kind == VALUE_CHARACTER) then
            error_msg = 'character component access is not supported by direct '// &
                        'LIRIC session'
            return
        end if
        select case (comp_kind)
        case (VALUE_I64)
            call lower_i64_expression(arena, value_index, context, value, error_msg)
        case (VALUE_F64)
            call lower_f64_operand(arena, value_index, context, value, error_msg)
        case (VALUE_F32)
            call lower_f32_operand(arena, value_index, context, value, error_msg)
        case (VALUE_LOGICAL)
            call lower_logical_expression(arena, value_index, context, value, &
                                          error_msg)
        case (VALUE_C_PTR)
            call lower_c_ptr_expression(arena, value_index, context, value, &
                                        error_msg)
        case default
            call lower_i32_assigned_value(arena, value_index, context, value, &
                                          error_msg)
        end select
    end subroutine lower_component_rhs_value

    subroutine lower_derived_component_load(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: component_address
        integer :: comp_kind

        if (component_access_is_alloc_array(arena, node, context)) then
            call unsupported_feature_error('allocatable array component access', &
                node%line, node%column, 'reading a whole allocatable array '// &
                'component is not supported by direct LIRIC session', error_msg)
            return
        end if
        comp_kind = derived_component_access_kind(arena, node, context)
        if (comp_kind == VALUE_CHARACTER) then
            call unsupported_feature_error('derived type character component '// &
                'access', node%line, node%column, 'reading a character '// &
                'component is not supported by direct LIRIC session', error_msg)
            return
        end if
        call lower_derived_component_address(arena, node, context, &
                                             component_address, error_msg, &
                                             'derived type component expression')
        if (len_trim(error_msg) > 0) return

        if (component_access_is_indirect(arena, node, context)) then
            call load_allocatable_component_value(context, component_address, &
                                                  comp_kind, value, error_msg)
            return
        end if

        call emit_typed_component_load(context, comp_kind, component_address, &
                                       value, error_msg)
    end subroutine lower_derived_component_load

    logical function component_access_is_allocatable(arena, node, context) &
            result(is_alloc)
        ! True when a component_access node names a scalar allocatable component.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: type_index, component_index

        is_alloc = .false.
        type_index = component_base_type_index(arena, node%base_expr_index, context)
        if (type_index <= 0) return
        component_index = find_derived_component(context, type_index, &
                                                 node%component_name)
        if (component_index <= 0) return
        is_alloc = component_is_allocatable(context, type_index, component_index)
    end function component_access_is_allocatable

    logical function component_access_is_polymorphic(arena, node, context) &
            result(is_polymorphic)
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer :: type_index, component_index, base_symbol
        type(lr_operand_desc_t) :: base_address
        character(len=:), allocatable :: base_error

        is_polymorphic = .false.
        call resolve_component_base(arena, node%base_expr_index, context, &
            base_symbol, type_index, base_address, base_error)
        if (len_trim(base_error) > 0) type_index = 0
        if (type_index <= 0) return
        component_index = find_derived_component(context, type_index, &
                                                 node%component_name)
        if (component_index <= 0) return
        is_polymorphic = component_is_polymorphic(context, type_index, component_index)
    end function component_access_is_polymorphic

    logical function component_access_is_alloc_array(arena, node, context) &
            result(is_alloc)
        ! True when a component_access node names a rank-1 allocatable array
        ! component.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: type_index, component_index

        is_alloc = .false.
        type_index = component_base_type_index(arena, node%base_expr_index, context)
        if (type_index <= 0) return
        component_index = find_derived_component(context, type_index, &
                                                 node%component_name)
        if (component_index <= 0) return
        is_alloc = component_is_alloc_array(context, type_index, component_index)
    end function component_access_is_alloc_array

    logical function component_access_is_alloc_char(arena, node, context) &
            result(is_alloc_char)
        ! True when a component_access node names a deferred-length allocatable
        ! character component.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: type_index, component_index

        is_alloc_char = .false.
        type_index = component_base_type_index(arena, node%base_expr_index, context)
        if (type_index <= 0) return
        component_index = find_derived_component(context, type_index, &
                                                 node%component_name)
        if (component_index <= 0) return
        is_alloc_char = component_is_alloc_char(context, type_index, component_index)
    end function component_access_is_alloc_char

    logical function component_access_is_indirect(arena, node, context) &
            result(is_indirect)
        ! True when a component_access node names a scalar component whose
        ! value is reached through an inline address slot (allocatable or
        ! data pointer).
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: type_index, component_index

        is_indirect = .false.
        type_index = component_base_type_index(arena, node%base_expr_index, context)
        if (type_index <= 0) return
        component_index = find_derived_component(context, type_index, &
                                                 node%component_name)
        if (component_index <= 0) return
        is_indirect = component_is_indirect(context, type_index, component_index)
    end function component_access_is_indirect

    subroutine load_allocatable_component_value(context, slot_address, comp_kind, &
                                                value, error_msg)
        ! Read a scalar allocatable component: load the inline data pointer from
        ! its slot, then load the value through that pointer.
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(in) :: slot_address
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: data_ptr

        if (.not. emit_ptr_load(context%session, slot_address, data_ptr, &
                                error_msg)) return
        call emit_typed_component_load(context, comp_kind, data_ptr, value, &
                                       error_msg)
    end subroutine load_allocatable_component_value

    logical function is_derived_result_call(arena, value_index, context)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(in) :: context

        is_derived_result_call = .false.
        if (.not. node_exists(arena, value_index)) return
        select type (v => arena%entries(value_index)%node)
        type is (call_or_subscript_node)
            if (allocated(v%name) .and. v%base_expr_index == 0 .and. &
                .not. v%is_array_access) &
                is_derived_result_call = is_contained_derived_function(context, &
                                                                       v%name)
        end select
    end function is_derived_result_call

    logical function is_array_result_call(arena, value_index, context)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(in) :: context

        is_array_result_call = .false.
        if (.not. node_exists(arena, value_index)) return
        select type (v => arena%entries(value_index)%node)
        type is (call_or_subscript_node)
            if (allocated(v%name) .and. v%base_expr_index == 0 .and. &
                .not. v%is_array_access) &
                is_array_result_call = is_contained_array_function(context, v%name)
        end select
    end function is_array_result_call

    subroutine lower_array_result_call(arena, value_index, dest_symbol_index, &
                                       context, error_msg)
        ! r = vec_fn(...): pass r's array storage as the hidden sret pointer; the
        ! callee writes its array result straight into r (array function results).
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        integer, intent(in) :: dest_symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(call_or_subscript_node) :: call_node
        type(lr_operand_desc_t), allocatable :: user_args(:), all_args(:)
        integer, allocatable :: copyback_indices(:)
        character(len=:), allocatable :: func_name
        integer :: i

        select type (v => arena%entries(value_index)%node)
        type is (call_or_subscript_node)
            call_node = v
        class default
            error_msg = 'expected function call for array result'
            return
        end select
        func_name = call_node%name

        if (allocated(call_node%arg_indices)) then
            call prepare_reference_args(arena, call_node%arg_indices, context, &
                                        VALUE_I32, call_node%name, user_args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            allocate (user_args(0))
            allocate (copyback_indices(0))
        end if

        allocate (all_args(size(user_args) + 1))
        all_args(1) = context%symbols(dest_symbol_index)%element_address
        do i = 1, size(user_args)
            all_args(i + 1) = user_args(i)
        end do

        if (.not. emit_void_call(context%session, &
                                 call_emit_name(arena, trim(func_name), context), &
                                 all_args, error_msg)) return
        call copy_back_reference_args(context, user_args, copyback_indices, &
                                      error_msg)
    end subroutine lower_array_result_call

    subroutine lower_derived_result_call(arena, value_index, dest_symbol_index, &
                                         context, error_msg)
        ! q = make_point(): pass q's storage as the hidden result pointer; the
        ! callee writes its derived result directly into it.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        integer, intent(in) :: dest_symbol_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(call_or_subscript_node) :: call_node
        type(lr_operand_desc_t), allocatable :: user_args(:), all_args(:)
        integer, allocatable :: copyback_indices(:)
        character(len=:), allocatable :: func_name
        integer :: i

        select type (v => arena%entries(value_index)%node)
        type is (call_or_subscript_node)
            call_node = v
        class default
            error_msg = 'expected function call for derived result'
            return
        end select
        func_name = call_node%name

        if (allocated(call_node%arg_indices)) then
            call prepare_reference_args(arena, call_node%arg_indices, context, &
                                        VALUE_I32, call_node%name, user_args, &
                                        copyback_indices, error_msg)
            if (len_trim(error_msg) > 0) return
        else
            allocate (user_args(0))
            allocate (copyback_indices(0))
        end if

        allocate (all_args(size(user_args) + 1))
        all_args(1) = context%symbols(dest_symbol_index)%element_address
        do i = 1, size(user_args)
            all_args(i + 1) = user_args(i)
        end do

        if (.not. emit_void_call(context%session, &
                                 call_emit_name(arena, trim(func_name), context), &
                                 all_args, error_msg)) return
        call copy_back_reference_args(context, user_args, copyback_indices, &
                                      error_msg)
    end subroutine lower_derived_result_call

    subroutine lower_derived_operator_assignment(arena, value_index, &
                                                  dest_symbol_index, context, &
                                                  handled, error_msg)
        ! A defined operator returning a derived value uses the same hidden
        ! sret convention as an ordinary derived function.  Materialize it
        ! directly in the assignment target instead of trying to represent a
        ! derived aggregate as a scalar expression operand.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        integer, intent(in) :: dest_symbol_index
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: op_name, specific
        integer :: slot, left_index, right_index, line, column, ret_kind
        integer, allocatable :: actual_indices(:)
        type(lr_operand_desc_t), allocatable :: user_args(:), all_args(:)
        integer, allocatable :: copyback_indices(:)
        integer :: i

        handled = .false.
        call set_empty(error_msg)
        if (.not. node_exists(arena, value_index)) return
        if (.not. is_binary_op(arena, value_index)) return
        call defined_operation_operands(arena, value_index, op_name, &
                                        left_index, right_index, line, column, &
                                        error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. overloaded_operator_slot(arena, value_index, context, slot)) &
            return
        ret_kind = operator_return_kind(context, slot)
        if (ret_kind /= VALUE_DERIVED) return
        specific = operator_specific_name(context, slot)
        if (left_index == 0) then
            allocate(actual_indices(1))
            actual_indices(1) = right_index
        else
            allocate(actual_indices(2))
            actual_indices = [left_index, right_index]
        end if
        call prepare_reference_args(arena, actual_indices, context, VALUE_I32, &
                                    specific, user_args, copyback_indices, &
                                    error_msg)
        if (len_trim(error_msg) > 0) return
        allocate(all_args(size(user_args) + 1))
        all_args(1) = context%symbols(dest_symbol_index)%element_address
        do i = 1, size(user_args)
            all_args(i + 1) = user_args(i)
        end do
        if (.not. emit_void_call(context%session, &
                call_emit_name(arena, specific, context), all_args, error_msg)) return
        call copy_back_reference_args(context, user_args, copyback_indices, error_msg)
        handled = len_trim(error_msg) == 0
    end subroutine lower_derived_operator_assignment

    recursive subroutine resolve_component_base(arena, base_index, context, &
                                      symbol_index, type_index, element_base, &
                                      error_msg)
        ! Resolve the base of a component access to (symbol, type, element slot
        ! base). For a plain derived scalar `x` the element base is 0; for an
        ! element of a derived array `arr(i)` it is (i - 1) * slots-per-element.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: base_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: symbol_index
        integer, intent(out) :: type_index
        type(lr_operand_desc_t), intent(out) :: element_base
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: sub_val, zero_based
        integer :: slots
        character(len=:), allocatable :: id_name

        symbol_index = 0
        type_index = 0
        if (.not. node_exists(arena, base_index)) then
            error_msg = 'component base index does not reference an AST node'
            return
        end if
        if (is_identifier(arena, base_index)) then
            call get_identifier_name(arena, base_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = find_symbol_compat(context, id_name)
            if (symbol_index <= 0) then
                error_msg = 'component base was not declared: '//trim(id_name)
                return
            end if
            element_base = i32_immediate(context%session, 0_c_int64_t)
        else
        select type (base => arena%entries(base_index)%node)
        type is (call_or_subscript_node)
            if (base%base_expr_index > 0) then
                ! Subscripted nested derived-array component obj%comp(i): the base
                ! of the subscript is itself a component access. Resolve it to the
                ! array's start slot, then step in by (i - 1) inner instances.
                call resolve_subscripted_nested_base(arena, base, context, &
                    symbol_index, type_index, element_base, error_msg)
                return
            end if
            if (.not. allocated(base%name) .or. .not. allocated(base%arg_indices)) &
                then
                error_msg = 'array component base requires arr(i) form'
                return
            end if
            symbol_index = find_symbol_compat(context, base%name)
            if (symbol_index <= 0) then
                error_msg = 'component base was not declared: '//trim(base%name)
                return
            end if
            if (.not. context%symbols(symbol_index)%is_array) then
                error_msg = 'component base is not an array: '//trim(base%name)
                return
            end if
            type_index = context%symbols(symbol_index)%derived_type_index
            slots = total_component_slots(context, type_index)
            call derived_array_slot_offset(arena, base%arg_indices, context, &
                symbol_index, slots, element_base, error_msg)
            if (len_trim(error_msg) > 0) return
        type is (component_access_node)
            ! Nested derived base x%c: resolve x%c to (symbol, inner type, slot
            ! base) so the leaf access x%c%field adds its own start slot on top.
            call resolve_nested_component_base(arena, base, context, &
                symbol_index, type_index, element_base, error_msg)
            return
        class default
            error_msg = 'nested component access is not supported'
            return
        end select
        end if
        if (.not. context%symbols(symbol_index)%is_derived) then
            error_msg = 'component base is not a derived type'
            return
        end if
        type_index = context%symbols(symbol_index)%derived_type_index
        call set_empty(error_msg)
    end subroutine resolve_component_base

    recursive subroutine resolve_nested_component_base(arena, node, context, &
            symbol_index, type_index, element_base, error_msg, &
            owner_type_index, owner_component_index)
        ! Resolve a derived component access x%c (the base of a deeper access) to
        ! the owning symbol, the inner component's derived type index, and the
        ! slot offset of the inner aggregate within the flat instance layout.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: symbol_index
        integer, intent(out) :: type_index
        type(lr_operand_desc_t), intent(out) :: element_base
        character(len=:), allocatable, intent(out) :: error_msg
        ! Owning type and component slot of the resolved component, for callers
        ! that need its declared shape.
        integer, intent(out), optional :: owner_type_index
        integer, intent(out), optional :: owner_component_index
        integer :: outer_type, component_index
        type(lr_operand_desc_t) :: base_off

        call resolve_component_base(arena, node%base_expr_index, context, &
                                    symbol_index, outer_type, base_off, error_msg)
        if (len_trim(error_msg) > 0) return
        component_index = find_derived_component(context, outer_type, &
                                                 node%component_name)
        if (component_index <= 0) then
            type_index = parent_component_type(context, outer_type, &
                                               node%component_name)
            if (type_index > 0) then
                if (present(owner_type_index)) owner_type_index = outer_type
                if (present(owner_component_index)) owner_component_index = 0
                element_base = base_off
                call set_empty(error_msg)
                return
            end if
            error_msg = 'component is not declared for type '// &
                trim(context%derived_types(outer_type)%name)//': '// &
                trim(node%component_name)
            return
        end if
        if (component_is_alloc_array(context, outer_type, component_index)) then
            error_msg = 'allocatable derived array component needs an element '// &
                'subscript: '//trim(node%component_name)
            return
        end if
        type_index = context%derived_types(outer_type)% &
                     component_type_index(component_index)
        if (type_index <= 0) then
            error_msg = 'component is not a derived type: '// &
                trim(node%component_name)
            return
        end if
        if (present(owner_type_index)) owner_type_index = outer_type
        if (present(owner_component_index)) owner_component_index = component_index
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, base_off, &
                i32_immediate(context%session, &
                    int(component_start_slot(context, outer_type, &
                        component_index), c_int64_t)), element_base, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine resolve_nested_component_base

    recursive subroutine resolve_subscripted_nested_base(arena, node, context, &
            symbol_index, type_index, element_base, error_msg)
        ! Resolve a subscripted nested derived-array component obj%comp(i) that is
        ! the base of a deeper access. node is the call_or_subscript wrapping the
        ! obj%comp component access. Returns the owning symbol, the element derived
        ! type, and the slot offset of element i within the flat instance layout.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: symbol_index
        integer, intent(out) :: type_index
        type(lr_operand_desc_t), intent(out) :: element_base
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: array_base, zero_based, scaled
        integer :: inner_slots, outer_type, component_index

        symbol_index = 0
        type_index = 0
        if (.not. allocated(node%arg_indices)) then
            error_msg = 'nested derived array component requires comp(i) form'
            return
        end if
        if (.not. node_exists(arena, node%base_expr_index)) then
            error_msg = 'nested derived array component base is not an AST node'
            return
        end if
        select type (acc => arena%entries(node%base_expr_index)%node)
        type is (component_access_node)
            call resolve_nested_component_base(arena, acc, context, symbol_index, &
                                               type_index, array_base, error_msg, &
                                               outer_type, component_index)
        class default
            error_msg = 'nested derived array component requires obj%comp(i) form'
            return
        end select
        if (len_trim(error_msg) > 0) return
        inner_slots = total_component_slots(context, type_index)
        call component_zero_based_index(arena, node%arg_indices, context, &
            outer_type, component_index, zero_based, error_msg, &
            node%base_expr_index)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_i32_binary(context%session, LR_OP_MUL, zero_based, &
                i32_immediate(context%session, int(inner_slots, c_int64_t)), &
                scaled, error_msg)) return
        if (.not. emit_i32_binary(context%session, LR_OP_ADD, array_base, scaled, &
                element_base, error_msg)) return
        call set_empty(error_msg)
    end subroutine resolve_subscripted_nested_base

    integer function alloc_derived_inner_bytes(context, type_index, comp_index) &
            result(bytes)
        ! Byte span of one heap element of an allocatable derived array
        ! component: the element type's total i32 slots times four.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index
        integer :: elem_type

        bytes = 0
        elem_type = context%derived_types(type_index)%component_type_index(comp_index)
        if (elem_type <= 0) return
        bytes = total_component_slots(context, elem_type) * 4
    end function alloc_derived_inner_bytes

    recursive logical function access_chain_has_heap_hop(arena, node_index, &
            context) result(hop)
        ! True when reaching the derived scalar instance denoted by node_index
        ! passes through an allocatable array component's heap data pointer, so
        ! the flat-slot resolver cannot express its address and the pointer-based
        ! path must be used instead. False for every access that existing lowering
        ! already handled (plain variables, fixed-size nested arrays), keeping
        ! their generated IR unchanged.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(in) :: context
        integer :: bt, ci

        hop = .false.
        if (.not. node_exists(arena, node_index)) return
        if (is_identifier(arena, node_index)) return
        select type (base => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (base%base_expr_index <= 0) return
            if (.not. node_exists(arena, base%base_expr_index)) return
            select type (acc => arena%entries(base%base_expr_index)%node)
            type is (component_access_node)
                bt = component_base_type_index(arena, acc%base_expr_index, context)
                if (bt > 0) then
                    ci = find_derived_component(context, bt, acc%component_name)
                    if (ci > 0) then
                        if (component_is_alloc_array(context, bt, ci)) then
                            hop = .true.
                            return
                        end if
                    end if
                end if
                hop = access_chain_has_heap_hop(arena, acc%base_expr_index, context)
            end select
        type is (component_access_node)
            hop = access_chain_has_heap_hop(arena, base%base_expr_index, context)
        end select
    end function access_chain_has_heap_hop

    recursive subroutine derived_instance_addr(arena, node_index, context, addr, &
            type_index, error_msg)
        ! Byte address of the first slot of the derived scalar instance denoted by
        ! node_index, plus its derived type index. Handles a plain derived
        ! variable, a derived-array element arr(i), a nested scalar derived
        ! component x%c, a fixed-size nested derived array element x%c(i), and an
        ! allocatable derived array element x%c(i) reached through the component's
        ! heap data pointer. Steps nest arbitrarily.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: addr
        integer, intent(out) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: id_name
        integer :: symbol_index, slots
        type(lr_operand_desc_t) :: sub_val, zero_based, scaled
        type(lr_operand_desc_t) :: descriptor, data_ptr, slot64, byte_offset

        type_index = 0
        if (.not. node_exists(arena, node_index)) then
            error_msg = 'derived instance base is not an AST node'
            return
        end if
        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, id_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = find_symbol_compat(context, id_name)
            if (symbol_index <= 0) then
                error_msg = 'component base was not declared: '//trim(id_name)
                return
            end if
            if (.not. context%symbols(symbol_index)%is_derived) then
                error_msg = 'component base is not a derived type: '//trim(id_name)
                return
            end if
            type_index = context%symbols(symbol_index)%derived_type_index
            if (.not. emit_i32_array_element_addr(context%session, &
                    context%symbols(symbol_index)%array_size, &
                    context%symbols(symbol_index)%element_address, &
                    i32_immediate(context%session, 0_c_int64_t), addr, error_msg)) &
                return
            call set_empty(error_msg)
            return
        end if
        select type (base => arena%entries(node_index)%node)
        type is (call_or_subscript_node)
            if (base%base_expr_index > 0) then
                call derived_element_addr(arena, base, context, addr, type_index, &
                                          error_msg)
                return
            end if
            if (.not. allocated(base%name) .or. &
                .not. allocated(base%arg_indices)) then
                error_msg = 'derived array element requires arr(i) form'
                return
            end if
            symbol_index = find_symbol_compat(context, base%name)
            if (symbol_index <= 0) then
                error_msg = 'component base was not declared: '//trim(base%name)
                return
            end if
            if (.not. context%symbols(symbol_index)%is_derived .or. &
                .not. context%symbols(symbol_index)%is_array) then
                error_msg = 'component base is not a derived array: '// &
                    trim(base%name)
                return
            end if
            type_index = context%symbols(symbol_index)%derived_type_index
            slots = total_component_slots(context, type_index)
            call derived_array_slot_offset(arena, base%arg_indices, context, &
                symbol_index, slots, scaled, error_msg)
            if (len_trim(error_msg) > 0) return
            if (context%symbols(symbol_index)%is_allocatable) then
                if (.not. emit_ptr_load(context%session, &
                    context%symbols(symbol_index)%allocatable_descriptor_address, &
                    data_ptr, error_msg)) return
                if (.not. emit_liric_i32_to_i64(context%session, scaled, slot64, &
                                                error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, slot64, &
                        i64_immediate(context%session, 4_c_int64_t), byte_offset, &
                        error_msg)) return
                if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                                              addr, error_msg)) return
            else
                if (.not. emit_i32_array_element_addr(context%session, &
                        context%symbols(symbol_index)%array_size, &
                        context%symbols(symbol_index)%element_address, scaled, addr, &
                        error_msg)) return
            end if
            call set_empty(error_msg)
        type is (component_access_node)
            call nested_scalar_component_addr(arena, base, context, addr, &
                                              type_index, error_msg)
        class default
            error_msg = 'nested component access is not supported'
        end select
    end subroutine derived_instance_addr

    recursive subroutine derived_element_addr(arena, node, context, addr, &
            type_index, error_msg)
        ! Address of obj%c(i) where c is a derived array component: a fixed-size
        ! nested array steps within the parent's flat slots; an allocatable
        ! derived array loads the component's heap data pointer and steps in by
        ! whole inner instances. type_index returns the element derived type.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: addr
        integer, intent(out) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: base_addr, desc_addr, data_ptr
        type(lr_operand_desc_t) :: sub_val, zero_based, slot, slot64, byte_off
        type(lr_operand_desc_t) :: element_slot
        integer :: base_type, comp_index, elem_type, start, inner_slots

        type_index = 0
        if (.not. allocated(node%arg_indices)) then
            error_msg = 'nested derived array element requires comp(i) form'
            return
        end if
        if (.not. node_exists(arena, node%base_expr_index)) then
            error_msg = 'nested derived array element base is not an AST node'
            return
        end if
        select type (acc => arena%entries(node%base_expr_index)%node)
        type is (component_access_node)
            call derived_instance_addr(arena, acc%base_expr_index, context, &
                                       base_addr, base_type, error_msg)
            if (len_trim(error_msg) > 0) return
            comp_index = find_derived_component(context, base_type, &
                                                acc%component_name)
            if (comp_index <= 0) then
                error_msg = 'component is not declared for type '// &
                    trim(context%derived_types(base_type)%name)//': '// &
                    trim(acc%component_name)
                return
            end if
            elem_type = context%derived_types(base_type)% &
                        component_type_index(comp_index)
            if (elem_type <= 0) then
                error_msg = 'component is not a derived array: '// &
                    trim(acc%component_name)
                return
            end if
            start = component_start_slot(context, base_type, comp_index)
            call component_zero_based_index(arena, node%arg_indices, context, &
                base_type, comp_index, zero_based, error_msg, &
                node%base_expr_index)
            if (len_trim(error_msg) > 0) return
            if (component_is_alloc_array(context, base_type, comp_index)) then
                if (.not. emit_ptr_offset(context%session, base_addr, &
                        int(start * 4, c_int64_t), desc_addr, error_msg)) return
                if (.not. emit_ptr_load(context%session, desc_addr, data_ptr, &
                        error_msg)) return
                if (.not. emit_liric_i32_to_i64(context%session, zero_based, &
                        slot64, error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, slot64, &
                        i64_immediate(context%session, &
                            int(alloc_derived_inner_bytes(context, base_type, &
                                comp_index), c_int64_t)), byte_off, error_msg)) &
                    return
                if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_off, &
                        addr, error_msg)) return
            else
                inner_slots = total_component_slots(context, elem_type)
                if (.not. emit_i32_binary(context%session, LR_OP_MUL, zero_based, &
                        i32_immediate(context%session, &
                            int(inner_slots, c_int64_t)), element_slot, &
                        error_msg)) return
                if (.not. emit_i32_binary(context%session, LR_OP_ADD, element_slot, &
                        i32_immediate(context%session, int(start, c_int64_t)), &
                        slot, error_msg)) return
                if (.not. emit_liric_i32_to_i64(context%session, slot, slot64, &
                        error_msg)) return
                if (.not. emit_i64_binary(context%session, LR_OP_MUL, slot64, &
                        i64_immediate(context%session, 4_c_int64_t), byte_off, &
                        error_msg)) return
                if (.not. emit_ptr_offset_dyn(context%session, base_addr, &
                        byte_off, addr, error_msg)) return
            end if
            type_index = elem_type
            call set_empty(error_msg)
        class default
            error_msg = 'nested derived array element requires obj%comp(i) form'
        end select
    end subroutine derived_element_addr

    recursive subroutine nested_scalar_component_addr(arena, node, context, addr, &
            type_index, error_msg)
        ! Address of a nested scalar derived component x%c used as a base: the
        ! parent instance address offset by the component's start slot.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: addr
        integer, intent(out) :: type_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: base_addr
        integer :: base_type, comp_index, start

        type_index = 0
        call derived_instance_addr(arena, node%base_expr_index, context, &
                                   base_addr, base_type, error_msg)
        if (len_trim(error_msg) > 0) return
        comp_index = find_derived_component(context, base_type, node%component_name)
        if (comp_index <= 0) then
            ! A parent component shares the address of its extension.
            type_index = parent_component_type(context, base_type, &
                                               node%component_name)
            if (type_index > 0) then
                addr = base_addr
                call set_empty(error_msg)
                return
            end if
            error_msg = 'component is not declared for type '// &
                trim(context%derived_types(base_type)%name)//': '// &
                trim(node%component_name)
            return
        end if
        if (component_is_alloc_array(context, base_type, comp_index)) then
            error_msg = 'allocatable derived array component needs an element '// &
                'subscript: '//trim(node%component_name)
            return
        end if
        type_index = context%derived_types(base_type)%component_type_index(comp_index)
        if (type_index <= 0) then
            error_msg = 'component is not a derived type: '// &
                trim(node%component_name)
            return
        end if
        start = component_start_slot(context, base_type, comp_index)
        if (.not. emit_ptr_offset(context%session, base_addr, &
                int(start * 4, c_int64_t), addr, error_msg)) return
        call set_empty(error_msg)
    end subroutine nested_scalar_component_addr

    subroutine lower_derived_component_address(arena, node, context, &
                                               component_address, error_msg, &
                                               feature)
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: component_address
        character(len=*), intent(in) :: feature
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: component_index
        integer :: symbol_index
        integer :: type_index
        integer :: base_type
        type(lr_operand_desc_t) :: element_base, slot, element_ptr
        type(lr_operand_desc_t) :: descriptor, data_ptr, slot64, byte_offset

        if (access_chain_has_heap_hop(arena, node%base_expr_index, context)) then
            call derived_instance_addr(arena, node%base_expr_index, context, &
                                       element_ptr, base_type, error_msg)
            if (len_trim(error_msg) > 0) then
                call unsupported_feature_error(feature, node%line, node%column, &
                                               trim(error_msg), error_msg)
                return
            end if
            component_index = find_derived_component(context, base_type, &
                                                     node%component_name)
            if (component_index <= 0) then
                call unsupported_feature_error(feature, node%line, node%column, &
                    'component is not declared for type '// &
                    trim(context%derived_types(base_type)%name)//': '// &
                    trim(node%component_name), error_msg)
                return
            end if
            if (component_is_alloc_array(context, base_type, component_index) .and. &
                component_kind(context, base_type, component_index) == &
                    VALUE_CHARACTER) then
                error_msg = 'character allocatable array component access is not '// &
                            'supported'
                return
            end if
            if (.not. emit_ptr_offset(context%session, element_ptr, &
                    int(component_start_slot(context, base_type, component_index) &
                        * 4, c_int64_t), component_address, error_msg)) return
            call set_empty(error_msg)
            return
        end if

        call resolve_component_base(arena, node%base_expr_index, context, &
                                    symbol_index, type_index, element_base, &
                                    error_msg)
        if (len_trim(error_msg) > 0) then
            call unsupported_feature_error(feature, node%line, node%column, &
                                           trim(error_msg), error_msg)
            return
        end if

        component_index = find_derived_component(context, type_index, &
                                                 node%component_name)
        if (component_index <= 0) then
            call unsupported_feature_error(feature, node%line, node%column, &
                                           'component is not declared for type '// &
                                           trim(context%derived_types(type_index)%name)// &
                                           ': '//trim(node%component_name), &
                                           error_msg)
            return
        end if

        if (component_is_alloc_array(context, type_index, component_index) .and. &
            component_kind(context, type_index, component_index) == &
                VALUE_CHARACTER) then
            error_msg = 'character allocatable array component access is not '// &
                        'supported'
            return
        end if

        if (context%symbols(symbol_index)%is_allocatable .and. &
            context%symbols(symbol_index)%array_rank > 0) then
            descriptor = context%symbols(symbol_index)%allocatable_descriptor_address
            if (.not. emit_ptr_load(context%session, descriptor, data_ptr, &
                                    error_msg)) return
            if (.not. emit_liric_i32_to_i64(context%session, element_base, slot64, &
                                            error_msg)) return
            if (.not. emit_i64_binary(context%session, LR_OP_MUL, slot64, &
                    i64_immediate(context%session, 4_c_int64_t), byte_offset, &
                    error_msg)) return
            if (.not. emit_ptr_offset_dyn(context%session, data_ptr, byte_offset, &
                                          element_ptr, error_msg)) return
            if (.not. emit_ptr_offset(context%session, element_ptr, &
                    int(component_start_slot(context, type_index, component_index) * 4, &
                        c_int64_t), component_address, error_msg)) return
            call set_empty(error_msg)
            return
        end if

        if (.not. emit_i32_binary(context%session, LR_OP_ADD, element_base, &
                i32_immediate(context%session, &
                    int(component_start_slot(context, type_index, component_index), &
                        c_int64_t)), slot, error_msg)) return
        if (.not. emit_i32_array_element_addr(context%session,  &
            context%symbols(symbol_index)%array_size, &
            context%symbols(symbol_index)%element_address, slot, &
            component_address, error_msg)) then
            error_msg = 'component_gep: '//error_msg
            return
        end if
        call set_empty(error_msg)
    end subroutine lower_derived_component_address

    integer function derived_component_access_kind(arena, node, context) &
            result(kind)
        ! Scalar value kind of the component named by a component_access node.
        ! Falls back to VALUE_I32 when the base or component cannot be resolved
        ! (the i32 path then reports the real error). Does not emit IR, so it is
        ! safe to call before the address is materialised.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(in) :: context
        integer :: type_index, component_index

        kind = VALUE_I32
        type_index = component_base_type_index(arena, node%base_expr_index, context)
        if (type_index <= 0) return
        component_index = find_derived_component(context, type_index, &
                                                 node%component_name)
        if (component_index <= 0) return
        kind = component_kind(context, type_index, component_index)
    end function derived_component_access_kind

    integer function derived_component_char_length(context, type_index, &
            comp_index) result(n)
        ! Declared character(len=N) length of a component; 0 when comp_index
        ! is out of range or the component is not VALUE_CHARACTER.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        integer, intent(in) :: comp_index

        n = 0
        if (.not. allocated(context%derived_types(type_index)% &
                            component_char_length)) return
        if (comp_index < 1 .or. comp_index > &
            size(context%derived_types(type_index)%component_char_length)) return
        n = context%derived_types(type_index)%component_char_length(comp_index)
    end function derived_component_char_length

    subroutine char_component_operands(arena, node, context, data_ptr, length, &
                                       error_msg)
        ! (data pointer, i32 length) for a fixed-length character component
        ! access, mirroring char_length_operands for a plain character symbol.
        type(ast_arena_t), intent(in) :: arena
        type(component_access_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: data_ptr
        type(lr_operand_desc_t), intent(out) :: length
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: slot_addr
        integer :: type_index, comp_index, char_len

        type_index = component_base_type_index(arena, node%base_expr_index, context)
        comp_index = 0
        if (type_index > 0) comp_index = find_derived_component(context, &
            type_index, node%component_name)
        if (type_index <= 0 .or. comp_index <= 0) then
            error_msg = 'derived type character component expression is not '// &
                        'declared: '//trim(node%component_name)
            return
        end if
        if (component_is_alloc_array(context, type_index, comp_index)) then
            error_msg = 'character allocatable array component expression is '// &
                        'not supported'
            return
        end if
        if (component_is_alloc_char(context, type_index, comp_index)) then
            ! Deferred length: read the inline descriptor instead of a static
            ! width, so the operand pair follows the current allocation (#402).
            call lower_derived_component_address(arena, node, context, slot_addr, &
                error_msg, 'derived type character component expression')
            if (len_trim(error_msg) > 0) return
            call load_alloc_char_descriptor(context, slot_addr, data_ptr, length, &
                                            error_msg)
            return
        end if
        char_len = derived_component_char_length(context, type_index, comp_index)
        if (char_len <= 0) then
            error_msg = 'derived type character component expression has no '// &
                        'fixed length'
            return
        end if
        call lower_derived_component_address(arena, node, context, data_ptr, &
            error_msg, 'derived type character component expression')
        if (len_trim(error_msg) > 0) return
        length = i32_immediate(context%session, int(char_len, c_int64_t))
    end subroutine char_component_operands

    subroutine store_char_component_value(arena, value_index, addr, dest_len, &
                                          context, error_msg)
        ! Copy a scalar character expression into a fixed-length component's
        ! inline byte storage: blank-pad to dest_len, truncate on overflow, and
        ! NUL-terminate the reserved spare byte at addr+dest_len so the stored
        ! text also prints and concatenates like any other character operand.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lr_operand_desc_t), intent(in) :: addr
        integer, intent(in) :: dest_len
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: dest_len_i32, src_data, src_len, cmp
        type(lr_operand_desc_t) :: copy_len, copy_len64, offset

        dest_len_i32 = i32_immediate(context%session, int(dest_len, c_int64_t))
        call char_expr_operands(arena, value_index, context, src_data, src_len, &
                                error_msg)
        if (len_trim(error_msg) > 0) return
        call fill_spaces(context, addr, dest_len_i32, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_icmp(context%session, LR_CMP_SLE, src_len, &
                dest_len_i32, cmp, error_msg)) return
        call select_value(context, cmp, src_len, dest_len_i32, copy_len, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_i32_to_i64(context%session, copy_len, copy_len64, &
                error_msg)) return
        if (.not. emit_memcpy(context%session, addr, src_data, copy_len64, &
                error_msg)) return
        if (.not. emit_i64_binary(context%session, LR_OP_ADD, addr, &
                i64_immediate(context%session, int(dest_len, c_int64_t)), offset, &
                error_msg)) return
        if (.not. emit_i8_store(context%session, &
                i8_immediate(context%session, 0_c_int64_t), offset, &
                error_msg)) return
        call set_empty(error_msg)
    end subroutine store_char_component_value

    integer function parent_component_type(context, type_index, name) &
            result(ancestor)
        ! The parent component of an extended type is named after its parent
        ! type and covers the inherited components, which an extension lays
        ! out first, so every ancestor starts at the extension's own address.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: type_index
        character(len=*), intent(in) :: name
        integer :: t, guard

        ancestor = 0
        t = type_index
        do guard = 1, context%derived_type_count
            if (t <= 0 .or. t > context%derived_type_count) return
            if (len_trim(context%derived_types(t)%parent_name) == 0) return
            t = find_derived_type(context, trim(context%derived_types(t)%parent_name))
            if (t <= 0) return
            if (same_name(context%derived_types(t)%name, name)) then
                ancestor = t
                return
            end if
        end do
    end function parent_component_type

    recursive function component_base_type_index(arena, base_index, context) &
            result(type_index)
        ! Derived type index of a component-access base (a plain derived
        ! identifier, a derived-array element arr(i), or a nested derived
        ! component x%c) without emitting IR.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: base_index
        type(lowering_context_t), intent(in) :: context
        integer :: type_index
        integer :: symbol_index, outer_type, component_index
        character(len=:), allocatable :: id_name, err

        type_index = 0
        if (.not. node_exists(arena, base_index)) return
        symbol_index = 0
        if (is_identifier(arena, base_index)) then
            call get_identifier_name(arena, base_index, id_name, err)
            if (len_trim(err) > 0) return
            symbol_index = find_symbol_compat(context, id_name)
        else
            select type (base => arena%entries(base_index)%node)
            type is (call_or_subscript_node)
                if (base%base_expr_index > 0) then
                    ! Subscripted nested derived-array component obj%comp(i): the
                    ! element type equals the component's declared derived type.
                    type_index = component_base_type_index(arena, &
                                                           base%base_expr_index, &
                                                           context)
                    return
                end if
                if (allocated(base%name)) symbol_index = find_symbol_compat(context, base%name)
            type is (component_access_node)
                outer_type = component_base_type_index(arena, &
                                                       base%base_expr_index, context)
                if (outer_type <= 0) return
                component_index = find_derived_component(context, outer_type, &
                                                         base%component_name)
                if (component_index <= 0) then
                    type_index = parent_component_type(context, outer_type, &
                                                       base%component_name)
                    return
                end if
                type_index = context%derived_types(outer_type)% &
                             component_type_index(component_index)
                return
            end select
        end if
        if (symbol_index <= 0) return
        if (.not. context%symbols(symbol_index)%is_derived) return
        type_index = context%symbols(symbol_index)%derived_type_index
    end function component_base_type_index

    subroutine emit_typed_component_store(context, comp_kind, value, addr, &
                                          error_msg)
        ! Store a component value through its address using the load/store width
        ! that matches the component kind.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(in) :: value
        type(lr_operand_desc_t), intent(in) :: addr
        character(len=:), allocatable, intent(out) :: error_msg
        logical :: ok

        if (comp_kind == VALUE_CHARACTER) then
            error_msg = 'character component access is not supported by direct '// &
                        'LIRIC session'
            return
        end if
        select case (comp_kind)
        case (VALUE_I64)
            ok = emit_i64_store(context%session, value, addr, error_msg)
        case (VALUE_F64)
            ok = emit_liric_f64_store(context%session, value, addr, error_msg)
        case (VALUE_F32)
            ok = emit_liric_f32_store(context%session, value, addr, error_msg)
        case (VALUE_C_PTR)
            ok = emit_ptr_store(context%session, value, addr, error_msg)
        case default
            ok = emit_i32_store(context%session, value, addr, error_msg)
        end select
        if (.not. ok) error_msg = 'component_store: '//error_msg
    end subroutine emit_typed_component_store

    subroutine emit_typed_component_load(context, comp_kind, addr, value, &
                                         error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: comp_kind
        type(lr_operand_desc_t), intent(in) :: addr
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        logical :: ok

        if (comp_kind == VALUE_CHARACTER) then
            error_msg = 'character component access is not supported by direct '// &
                        'LIRIC session'
            return
        end if
        select case (comp_kind)
        case (VALUE_I64)
            ok = emit_i64_load(context%session, addr, value, error_msg)
        case (VALUE_F64)
            ok = emit_liric_f64_load(context%session, addr, value, error_msg)
        case (VALUE_F32)
            ok = emit_liric_f32_load(context%session, addr, value, error_msg)
        case (VALUE_C_PTR)
            ok = emit_ptr_load(context%session, addr, value, error_msg)
        case default
            ok = emit_i32_load(context%session, addr, value, error_msg)
        end select
        if (.not. ok) error_msg = 'component_load: '//error_msg
    end subroutine emit_typed_component_load


end submodule derived_type_ops
