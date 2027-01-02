! Values, addresses and calls of a Fortran program as operations. Every procedure here leaves what it is named after on the stack.
!
! A text is its address and its length. An array is an address: of the first element, or of its box, see fortran_layout.
!
! An expression with arrays is a function of the indices. prepare calculates once what does not depend on them: the boxes of arrays,
! the results of functions and single values. Then the same procedures as for single values write one element in a loop.
module fortran_values
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: spelling, token, tokens, k_name, k_hollerith
  use names, only: enter_text
  use a2_lines, only: is_library
  use processor, only: has_free_sums
  use fortran_layout, only: first_element, is_fixed_result, object_number, box_number, part_number, existing_bytes
  use fortran_layout, only: is_same_everywhere, name_of_type, is_elsewhere, name_adapter
  use messages, only: has_wide_functions, runs_on_fma, runs_on_arm64, has_one_thread
  use messages, only: makes_objects, lacks_real_10, has_free_terms, has_free_products, has_free_quotients, &
                      has_exact_functions
  use messages, only: reject, is_linked, is_extended, checks_bounds, checks_pointers, keeps_shapes, has_unsigned_zeros, &
                      rule_shapes, rule_bounds, rule_pointers
  use run_time_checks, only: is_checked_for, open_report, add_report, add_designator, add_marked_number, close_report, &
                             stop_with_report, &
                             stop_with_numbers, stop_without_numbers, add_name
  use directive_constructs, only: d_parallel
  use symbols, only: t_procedure, scopes
  use fortran_layout, only: storage, group, variable_bytes, without_final
  use rule_numbers, only: r_directive_construct, r_internal_subprogram_part, r_use_stmt
  use rule_numbers, only: r_lower_cobound, r_upper_cobound, r_type_spec, r_declaration_type_spec, r_derived_type_spec, &
                          r_type_param_spec, r_type_param_value
  use tree, only: node, nodes, e_name, e_literal, e_unary, e_binary, e_member, e_empty, e_parentheses, e_element, &
                  e_part, e_substring, e_call, e_intrinsic, e_constructor, e_typed, e_implied_do, e_complex, e_choice, &
                  e_section, e_named, e_structure, e_images, e_alternate, e_passed_value, new_node
  use expressions, only: op_power, op_multiply, op_divide, op_add, op_subtract, op_equal, op_less, op_less_equal, &
                         op_greater, op_greater_equal, op_and, op_or, op_equivalent, op_not_equal
  use symbols, only: l_assumed, l_deferred, get_type, &
                     is_unsigned, symbol, types, scope, entry, unit_scope, b_integer, b_logical, b_character, b_real, b_complex, &
                     b_derived, b_any, b_nothing, b_procedure, s_constant, s_variable, s_component, s_generic, &
                     s_binding, s_module, s_intrinsic, s_function, s_unknown, a_assumed_size, a_explicit, a_deferred, a_assumed, &
                         intent_in, intent_out
  use intrinsics, only: intrinsic, argument, c_elemental, c_reduction, i_iand, i_ior, i_ieor, i_ishft, i_mod, i_modulo, i_min, &
                        i_max, i_abs, i_int, i_ichar, i_achar, i_index, i_len, i_len_trim, i_size, i_allocated, &
                        i_shape, i_lcobound, i_ucobound, i_coshape, i_this_image, i_no_images, i_image_index, i_lbound, &
                            i_ubound, i_matmul, i_maxloc, i_minloc, i_findloc, i_transfer, i_bessel, &
                        i_dot_product, i_present, i_associated, i_not, i_shiftl, i_shiftr, i_shifta, i_char, i_iachar, &
                        i_ibset, i_ibclr, i_btest, i_merge, i_logical, i_trim, i_real, i_reduce, i_sum, i_product, i_maxval, &
                        i_minval, i_count, i_any, i_all, i_new_line, i_rank, i_c_sizeof, i_storage, i_huge, i_repeat
  use intrinsics, only: i_pack, i_unpack, i_cshift, i_eoshift, i_reshape, i_spread, i_transpose
  use constant_values, only: is_control, find_value, next_character
  use array_sizes, only: find_bounds_of, part, count_dimension, count_elements
  use references, only: first_binding, types_fit, next_choice, find_replacement
  use symbols, only: is_procedure_kind, s_type, symbols_used
  use references, only: interface_of, find_component, dummy_number, n_kind, n_len, n_re, n_im, is_procedure_value, &
                        is_extension
  use expression_types, only: list_components, is_component_of, list_parameters
  use ir, only: t_i8
  use ir, only: t_none, t_i16, t_i32, t_i64, t_u8, t_u32, t_u64, t_f32, t_f64, t_f16, t_x10, t_x16, t_i128, t_u128, t_u16, &
               type_bytes, type_is_real, &
               o_constant, &
               o_address, &
                o_procedure_address, o_local, o_parameter, o_load, o_store, o_add, o_subtract, o_multiply, o_divide, &
                o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right, o_negate, o_equal, o_not_equal, o_less, &
                o_less_equal, o_greater, o_greater_equal, o_convert, o_call, o_call_address, o_if, o_else, o_end, &
                o_block, o_loop, o_copy_memory, o_clear_memory, o_square_root, o_mark, o_take, o_release, o_fence, o_object, &
                o_nest, o_any_order, o_pure, o_candidate, o_one_rounding, o_rounded, o_distant, o_leading_zeros, o_duplicate, &
                o_variable, o_shared, o_smaller, o_larger, o_spares, o_changes
  use loops_on_threads, only: find_shared_loop
  use ir_writer, only: vector_name, wide_name, code, add, add_plain, add_number, reserve_local, load_local, set_local, &
                       latest_variable, drop_variable, change_local, &
                       open_block, close_block, branch, depth, make_room, open_counted_loop, close_counted_loop
  use assembly_calls, only: note_call
  use c_calls, only: note_pointer, find_wide_form, find_fast_form, is_fused_operation
  use c_calls, only: find_shape, note_shape, add_shape, name_shape, note_twin, find_twin
  use fortran_layout, only: c_name, lower_is_one
  use fortran_layout, only: takes_addresses, is_text, unsigned_of, signed_of, storage, bytes_of, ir_type, is_value_type, is_wide, &
               is_box, is_short_box, box_bytes, cobound_place, &
               dimension_place, &
                            write_literal, write_long_pattern, is_long_pattern, is_text_pattern, is_kind_list, find_specific, &
                            write_message, constant_text, write_letter_set, &
                                find_procedure, needs_adapter, &
                                is_null, name_of_text, is_internal, &
                                passing_of, &
                            find_plain_real, find_real, find_complex, find_wide_complex, widen, &
                            result_form, is_length_given, parameter_count, d_address, d_length, d_version, d_rank, &
                            d_lower, d_extent, &
                            d_stride, object, h_none, h_data, h_local, h_value, h_parameter, h_indirect, f_none, &
                            f_value, f_address, f_box, f_text, f_raw, f_raw_text, f_closure, closure_bytes, &
                            has_allocatable, has_assigned_part, has_pointer_part, &
                            needs_free, has_final, final_of, has_start, needs_start_code
  use rule_numbers, only: r_do_construct
  implicit none
  private
  public :: divide_by_step
  public :: check_lengths, check_argument_length, check_extent, check_shapes
  public :: object_address, write_new_object, start_object, has_vector, is_behind_vector
  public :: write_symbol_length, write_first_copy, writes_first_values, find_regions, set_link, has_region, write_frame_place
  public :: find_modes, open_modes, close_modes, open_kept, keeps_order, n_exchange_if, n_exchange_long_if, has_free_sum
  public :: write_table_place, is_hollerith
  public :: may_be_missing, gives_pointer_array, may_be_empty, write_own_box, n_lock, n_unlock, alternate_place
  public :: n_rank_or_star
  public :: ends_later, is_temporary, mark_shared_variables
  public :: take_for_caller
  public :: open_bounds, write_bound, uses_temporary, n_count, n_narrow, run_ends, ends_place, r_assign_new, r_free_array, &
               r_free_own, &
               table_free_array, free_array, &
               call_final_of
  public :: open_values, statement_record, open_statement, close_statement, close_inside, begin_unit, this_unit, link_place
  public :: write_value, write_as, write_condition, write_address, write_text, write_text_address, write_character, write_length, &
            fix_text, is_one_character, write_home, write_box, write_box_address, widen_box, narrow_box, &
            copy_outer_box, short_box_of, write_reference, write_call_of, write_closure, &
            write_box_element, write_presence, write_element_bytes, write_table, open_field, &
            write_dynamic_table, write_extension_test
  public :: store_text, store_own_text, store_value, store_start, store_allocatable, store_pointer, store_new_components, &
               free_box, &
               make_constant_box, &
            write_box_count, copy_class, copy_class_object, prepare_source, save_changed_object, write_assignment, &
            assign_masked, set_mask
  public :: add_box_end, n_element, store_temporary, temporary_is_own, end_parts_later, &
            store_scalar_box, open_address, open_value, take_box, load_box_field, &
               add_offset, copy_local, &
               clear, fail_if, take, convert, &
               store_kind_of_box
  public :: prepare, prepare_all, open_loop, close_loop, forget, is_prepared, set_prepared, prepared_count, &
            p_address, p_value, p_text, p_box, p_vectors, index_place, &
            nest_record, open_nest, open_extents, open_loops, close_nest, open_implied_loop, close_implied_loop, is_designator, &
            constant_length, local_length, is_constant
  public :: is_packed, store_packed, pack_closure, write_component_address
  public :: save_subscripts, add_request, type_request, request, requests, r_table, r_copy, r_free, r_template, r_adapter, &
    r_entry, r_free_parts, &
            r_free_quietly, r_free_array_quietly, &
               r_start, r_assign, &
               request_type, &
               count_bindings, family_number, &
            find_binding, table_parent, table_copy, table_free, table_template, table_start, table_bytes
  public :: interface_or, fill_slots, first_argument, fill_intrinsic_slots, intrinsic_name, is_named, is_library_box, &
             find_library, &
            write_library_call, write_result_call, &
            add_library_name
  public :: n_fill, n_form_team, n_change_team, n_end_team, n_team_status, n_number_status, write_derived
  public :: n_construct_allocator, n_end_allocator, note_placed
  public :: open_placement, take_placed, n_place_box, check_source, expect_taken, needs_no_gaps, n_gather, n_scatter, n_close_up
  public :: is_scattered, store_scattered
  public :: open_array, write_array_start, write_size
  public :: open_box_field
  public :: scale_length, character_type, call_comparison, n_assign, n_fail, n_allocate, n_free, n_stop, n_start, n_memory, &
               n_new_memory, n_finish, n_end_text, n_make_result, n_announce_text, n_announce_number, n_pause_text, &
               n_pause_number, n_thread_memory

  ! Procedures of fortrt, of library/memory.a2 and of program_start.a2
  integer :: n_pack_closure                          ! a procedure as a component has it
  integer :: n_give_back                             ! the elements of a section that belong to several objects
  integer :: n_end_later, n_count_ends, n_object_to_end, n_procedure_to_end, n_drop_ends
  integer :: n_fill_highest, n_assign_wide, n_compare_wide, n_trimmed_wide, n_widen, n_narrow_text
  integer :: n_floor, n_ceiling, n_nint
  integer :: n_fill, n_get_team, n_form_team, n_change_team, n_end_team, n_team_status, n_number_status
  integer :: n_assign, n_compare, n_find, n_trimmed, n_fail, n_allocate, n_free, n_read_byte, n_write_byte, &
             n_write_error_byte, n_stop, n_start, n_memory, n_take, n_mark, n_release, n_system, n_gather, n_scatter, &
                 n_close_up, n_narrow, n_element, n_for_c, &
             n_is_same, n_keep_text, n_refit, n_make, n_new_memory, n_make_result, n_finish, n_end_text, n_announce_text, &
             n_announce_number, &
             n_pause_text, n_pause_number, &
             n_count, n_bound, n_bounds
  integer :: w_public_system_call, w_take_aligned, n_allocate_aligned, n_placed_memory, n_place_box
  integer :: n_construct_allocator, n_end_allocator, n_keep_place
  integer :: placed(100), placed_count = 0           ! variables that a directive allocate has given other memory
  integer :: w_get_byte, w_put_byte, w_put_error_byte, w_take_memory, w_give_memory, w_copy_memory, w_system_call, w_box, w_dim
  integer :: w_c_funptr, n_rank_or_star
  integer :: w_get_environment, n_get_environment, w_get_arguments, n_get_arguments
  integer :: w_thread_memory, w_lock, w_unlock, n_thread_memory, n_lock, n_unlock
  integer :: w_start_thread, w_exchange_if, w_add_to, n_start_thread, n_exchange_if, n_exchange_long_if, n_add_to
  integer :: w_get_state, w_set_state, n_get_state, n_set_state, n_c_address

  integer :: this_unit                               ! scope of the procedure that is written
  logical :: writes_first_values = .false.           ! of data before the program begins
  integer :: n_own_copy, n_first_copy
  integer, allocatable :: outer_unit(:)              ! by scope of an internal procedure or region: the unit around it
  integer(int64), allocatable :: unit_link(:)        ! and where the address of its local memory stands, -1: nowhere
  logical, allocatable :: has_region(:)
  logical :: has_modes = .false.                     ! some procedure uses flags or modes of real arithmetic
  logical :: restores_modes = .false.
  logical :: keeps_order = .false.                   ! this one does, so its arithmetic stays where it stands
  integer(int64) :: first_modes                      ! place of what they were when it began
  integer(int64) :: kept_place                       ! of a variable for the results. A call has got its address
  integer(int64) :: object_address = 0               ! place of the address of the object whose components get their first values
  integer, allocatable :: unit_begin(:), unit_written(:)       ! procedures as written: operations before it, its scope
  integer :: written_units = 0
  integer, allocatable :: shared_first(:), shared_next(:)      ! by scope: a list of places that procedures inside use
  integer(int64), allocatable :: shared_place(:)
  integer :: shared_places = 0
  integer(int64) :: link_place                       ! of the address of the local memory of the procedure around it

  ! What was calculated before the present operation: at a place in the local memory
  integer, parameter :: p_value = 1                  ! the value
  integer, parameter :: p_address = 2                ! its address
  integer, parameter :: p_text = 3                   ! address and length of a text
  integer, parameter :: p_box = 4                    ! the address of the box of an array
  integer, parameter :: p_vectors = 5                ! see prepare_vectors
  integer, allocatable :: prepared_kind(:)           ! for each node
  integer(int64), allocatable :: prepared_place(:)
  integer, allocatable :: prepared(:)                ! nodes in the order of their preparation
  integer :: prepared_count
  logical :: is_masked                               ! an assignment in where
  integer(int64) :: mask_place = -1
  integer(int64), public :: needed_mask = -1         ! of the address of the box of its mask, and the same for the next
  ! temporary array, which gets only the elements that are needed. -1: none
  integer :: moved_node                              ! an array whose elements are read once: what their components have goes along
  integer :: gathered_node = 0                       ! the elemental call whose results get their end together
  logical :: temporary_is_own                        ! what the components of the last temporary array have belongs to nobody else
  logical :: needs_same_lengths                      ! of the texts in an array constructor without a type
  integer(int64) :: index_place                      ! of the indices of the present loops, from 0
  logical :: has_free_sum = .false.                  ! the next s = s + x may add its terms in any order
  integer :: growing_sum = 0, growing_name           ! the operation that adds to s in s = s + x*y, and s. See keep_rounding

  type :: statement_record
    integer :: start                                 ! last operation in front of it
    integer :: prepared
    logical :: uses_temporary                        ! what is around it
    logical :: takes_elsewhere
    integer(int64) :: ends_place
    integer(int64) :: mark_place                     ! of the memory that it can give back, not used by the statements inside
    integer :: mark_variable
  end type statement_record
  logical :: uses_temporary
  logical :: takes_elsewhere                         ! a procedure that is called takes such memory, not only this one
  integer(int64) :: ends_place                       ! number of values to end that are older than the statement, -1: it has none

  type :: nest_record
    integer :: rank
    integer(int64) :: index, extent                  ! places of the first of each
    integer(int64) :: outer_index
  end type nest_record

  type :: sum_record                                 ! sum, maxloc and the like
    integer :: r, type                               ! which one, type of acc
    integer :: array, other, mask, back              ! arguments, 0: none. other of reduce: its identity
    integer :: call, element                         ! reduce: the call with acc and the element, the element
    integer :: rank, depth                           ! depth: block around the loops
    logical :: is_quick                              ! right in most cases, which a look at acc tells
    logical :: is_complex, is_location, is_text      ! is_text: acc and x are address and length. is_complex: or of a derived type
    integer(int64) :: acc, x, y, z, position         ! places: the result so far, one element, its indices from 1
  end type sum_record
  integer(int64), parameter :: least_norm = 2449958197289549824_int64       ! 2**(-479), the square is far above the tiny numbers
  integer(int64), parameter :: most_norm = 6908521828386340864_int64        ! 2**511, the square is no infinity
  integer, parameter :: u_and = -1, u_or = -2, u_xor = -3, u_norm = -4       ! those without a number of their own

  ! The table of a type: bytes, table of the type that it extends, procedures that copy and free, initial value. Its procedures follow
  integer, parameter :: table_parent = 8, table_copy = 16, table_free = 24, table_template = 32, table_start = 40
  integer, parameter :: table_free_array = 48        ! has a box as its argument
  integer, parameter :: table_family = 56, table_bytes = 64                 ! the same number for all kinds of a type, 0: it has none

  ! call s(*10, *20): a number of the caller, whose address stands for each label. return 2 sets it to 2
  integer(int64) :: alternate_place

  ! Arrays that were packed for a call and have to be copied back behind it
  integer, parameter :: pack_limit = 300
  integer :: packs
  integer(int64) :: pack_box(pack_limit), pack_address(pack_limit)
  integer(int64) :: pack_chosen(pack_limit)          ! place of the number of the variable in (c ? x : y), 0: none
  integer :: pack_number(pack_limit)                 ! which one of them it is
  integer :: pack_of(pack_limit)                     ! node of an array that can be absent, 0: another one, -1: a procedure pointer,
  ! -2: a box for a short one

  ! Procedures and data for a type, written at the end
  integer, parameter :: short_place = 24, short_before = 32   ! in the box for a short one: where it stands, its address before
  integer, parameter :: r_table = 1, r_copy = 2, r_free = 3, r_template = 4, r_adapter = 5, r_entry = 12
  integer, parameter :: r_free_parts = 6             ! as r_free, without the final procedure of the type itself
  integer, parameter :: r_start = 7                  ! the first values that are no data
  integer, parameter :: r_assign = 8                 ! an assignment with those that the types of components have
  integer, parameter :: r_free_array = 9             ! all elements of an array or a single object. Parameter: a box
  integer, parameter :: r_assign_new = 11            ! as r_assign, for an object that has nothing yet
  integer, parameter :: r_free_own = 10              ! as r_free_parts, without what it has from the type that it extends
  integer, parameter :: r_free_quietly = 13, r_free_array_quietly = 14      ! as r_free and r_free_array, nothing is finalized
  type :: type_request
    integer :: kind, subject, name                   ! subject: a type, for an adapter a procedure
  end type type_request
  integer, parameter :: request_limit = 5000
  type(type_request) :: request(request_limit)
  integer :: requests

  ! The names for one type each, in front of that for all types
  integer, parameter :: old_count = 102
  integer :: old_name(old_count), generic_name(old_count), last_name, last_generic

contains

  subroutine open_values()                           ! before the tokens are read
    last_name = 0
    call enter_old_names()
    call enter_text(spelling, 'ffc_rt_strings.assign', n_assign)
    call enter_text(spelling, 'ffc_rt_strings.compare', n_compare)
    call enter_text(spelling, 'ffc_rt_strings.find', n_find)
    call enter_text(spelling, 'ffc_rt_strings.fill_highest', n_fill_highest)
    call enter_text(spelling, 'ffc_rt_wide_texts.assign_wide', n_assign_wide)
    call enter_text(spelling, 'ffc_rt_wide_texts.compare_wide', n_compare_wide)
    call enter_text(spelling, 'ffc_rt_wide_texts.trimmed_wide', n_trimmed_wide)
    call enter_text(spelling, 'ffc_rt_wide_texts.widen', n_widen)
    call enter_text(spelling, 'ffc_rt_wide_texts.narrow', n_narrow_text)
    call enter_text(spelling, 'ffc_rt_strings.trimmed', n_trimmed)
    call enter_text(spelling, 'ffc_rt_stop.fail', n_fail)
    call enter_text(spelling, 'ffc_rt_temporaries.take', n_take)
    call enter_text(spelling, 'floor_r8', n_floor)
    call enter_text(spelling, 'ceiling_r8', n_ceiling)
    call enter_text(spelling, 'nint_r8', n_nint)
    call enter_text(spelling, 'ffc_rt_temporaries.mark', n_mark)
    call enter_text(spelling, 'ffc_rt_temporaries.release', n_release)
    call enter_text(spelling, 'ffc_rt_temporaries.end_later', n_end_later)
    call enter_text(spelling, 'ffc_rt_temporaries.give_back', n_give_back)
    call enter_text(spelling, 'ffc_rt_temporaries.count_ends', n_count_ends)
    call enter_text(spelling, 'ffc_rt_temporaries.object_to_end', n_object_to_end)
    call enter_text(spelling, 'ffc_rt_temporaries.procedure_to_end', n_procedure_to_end)
    call enter_text(spelling, 'ffc_rt_temporaries.drop_ends', n_drop_ends)
    call enter_text(spelling, 'allocate_memory', n_allocate)
    call enter_text(spelling, 'allocate_aligned', n_allocate_aligned)
    call enter_text(spelling, 'ffc_rt_take_aligned', w_take_aligned)
    call enter_text(spelling, 'ffc_rt_omp_lib.placed_memory', n_placed_memory)
    call enter_text(spelling, 'ffc_rt_omp_lib.place_box', n_place_box)
    call enter_text(spelling, 'ffc_rt_omp_lib.keep_place', n_keep_place)
    call enter_text(spelling, 'ffc_rt_omp_lib.construct_allocator', n_construct_allocator)
    call enter_text(spelling, 'ffc_rt_omp_lib.end_construct_allocator', n_end_allocator)
    call enter_text(spelling, 'free_memory', n_free)
    call enter_text(spelling, 'read_byte', n_read_byte)
    call enter_text(spelling, 'write_byte', n_write_byte)
    call enter_text(spelling, 'write_error_byte', n_write_error_byte)
    call enter_text(spelling, 'stop_program', n_stop)
    call enter_text(spelling, 'linux', n_system)
    call enter_text(spelling, 'get_float_state', n_get_state)
    call enter_text(spelling, 'get_environment', n_get_environment)
    call enter_text(spelling, 'get_arguments', n_get_arguments)
    call enter_text(spelling, 'ffc_rt_get_arguments', w_get_arguments)
    call enter_text(spelling, 'ffc_rt_get_environment', w_get_environment)
    call enter_text(spelling, 'c_address', n_c_address)
    call enter_text(spelling, 'set_float_state', n_set_state)
    call enter_text(spelling, 'ffc_rt_get_float_state', w_get_state)
    call enter_text(spelling, 'ffc_rt_set_float_state', w_set_state)
    call enter_text(spelling, 'start', n_start)
    call enter_text(spelling, 'ffc_memory', n_memory)
    call enter_text(spelling, 'vector_state', vector_name)
    call enter_text(spelling, 'get_byte', w_get_byte)
    call enter_text(spelling, 'put_byte', w_put_byte)
    call enter_text(spelling, 'put_error_byte', w_put_error_byte)
    call enter_text(spelling, 'ffc_rt_take_memory', w_take_memory)
    call enter_text(spelling, 'ffc_rt_thread_memory', w_thread_memory)
    call enter_text(spelling, 'ffc_rt_lock_library', w_lock)
    call enter_text(spelling, 'ffc_rt_unlock_library', w_unlock)
    call enter_text(spelling, 'thread_memory', n_thread_memory)
    call enter_text(spelling, 'ffc_rt_start_thread', w_start_thread)
    call enter_text(spelling, 'ffc_rt_exchange_if', w_exchange_if)
    call enter_text(spelling, 'ffc_rt_add_to', w_add_to)
    call enter_text(spelling, 'start_thread', n_start_thread)
    call enter_text(spelling, 'exchange_if', n_exchange_if)
    call enter_text(spelling, 'exchange_long_if', n_exchange_long_if)
    call enter_text(spelling, 'add_to', n_add_to)
    call enter_text(spelling, 'lock_library', n_lock)
    call enter_text(spelling, 'unlock_library', n_unlock)
    call enter_text(spelling, 'ffc_rt_give_memory', w_give_memory)
    call enter_text(spelling, 'ffc_rt_copy_memory', w_copy_memory)
    call enter_text(spelling, 'ffc_rt_system_call', w_system_call)
    ! The packaged compiler renames its own runtime, but callers use the public spelling.
    call enter_text(spelling, 'fortrt_system_call', w_public_system_call)
    call enter_text(spelling, 'ffc_rt_box', w_box)
    call enter_text(spelling, 'c_funptr', w_c_funptr)
    call enter_text(spelling, 'dim', w_dim)
    call enter_text(spelling, 'ffc_rt_threads.own_copy', n_own_copy)
    call enter_text(spelling, 'ffc_rt_threads.first_copy', n_first_copy)
    call enter_text(spelling, 'ffc_rt_boxes.gather', n_gather)
    call enter_text(spelling, 'ffc_rt_boxes.scatter', n_scatter)
    call enter_text(spelling, 'ffc_rt_boxes.close_up', n_close_up)
    call enter_text(spelling, 'ffc_rt_boxes.narrow', n_narrow)
    call enter_text(spelling, 'ffc_rt_boxes.for_c', n_for_c)
    call enter_text(spelling, 'ffc_rt_boxes.rank_or_star', n_rank_or_star)
    call enter_text(spelling, 'ffc_rt_boxes.element_of', n_element)
    call enter_text(spelling, 'ffc_rt_boxes.packed_closure', n_pack_closure)
    call enter_text(spelling, 'ffc_rt_boxes.fill_elements', n_fill)
    call enter_text(spelling, 'ffc_rt_images.ffc_rt_get_team', n_get_team)
    call enter_text(spelling, 'ffc_rt_images.ffc_rt_form_team', n_form_team)
    call enter_text(spelling, 'ffc_rt_images.ffc_rt_change_team', n_change_team)
    call enter_text(spelling, 'ffc_rt_images.ffc_rt_end_team', n_end_team)
    call enter_text(spelling, 'ffc_rt_images.ffc_rt_team_status', n_team_status)
    call enter_text(spelling, 'ffc_rt_images.ffc_rt_number_status', n_number_status)
    call enter_text(spelling, 'ffc_rt_boxes.is_same', n_is_same)
    call enter_text(spelling, 'ffc_rt_boxes.keep_text', n_keep_text)
    call enter_text(spelling, 'ffc_rt_boxes.refit', n_refit)
    call enter_text(spelling, 'ffc_rt_boxes.make', n_make)
    call enter_text(spelling, 'ffc_rt_boxes.new_memory', n_new_memory)
    call enter_text(spelling, 'ffc_rt_boxes.count_elements', n_count)
    call enter_text(spelling, 'ffc_rt_boxes.bound', n_bound)
    call enter_text(spelling, 'ffc_rt_boxes.bounds', n_bounds)
    call enter_text(spelling, 'ffc_rt_boxes.make_result', n_make_result)
    call enter_text(spelling, 'ffc_rt_transfer.finish_program', n_finish)
    call enter_text(spelling, 'ffc_rt_stop.end_text', n_end_text)
    call enter_text(spelling, 'ffc_rt_stop.announce_text', n_announce_text)
    call enter_text(spelling, 'ffc_rt_stop.announce_number', n_announce_number)
    call enter_text(spelling, 'ffc_rt_gnu.pause_text', n_pause_text)
    call enter_text(spelling, 'ffc_rt_gnu.pause_number', n_pause_number)
    call enter_text(spelling, 'ffc_rt_wide.operate', wide_name(1))
    call enter_text(spelling, 'ffc_rt_wide.compare', wide_name(2))
    call enter_text(spelling, 'ffc_rt_wide.change_sign', wide_name(3))
    call enter_text(spelling, 'ffc_rt_wide.root', wide_name(4))
    call enter_text(spelling, 'ffc_rt_wide.from_real', wide_name(5))
    call enter_text(spelling, 'ffc_rt_wide.to_real', wide_name(6))
    call enter_text(spelling, 'ffc_rt_wide.from_integer', wide_name(7))
    call enter_text(spelling, 'ffc_rt_wide.to_integer', wide_name(8))
    call enter_text(spelling, 'ffc_rt_wide.change_kind', wide_name(9))
    call enter_text(spelling, 'ffc_rt_wide.operate_long', wide_name(10))
    call enter_text(spelling, 'ffc_rt_wide.negate_long', wide_name(11))
    call enter_text(spelling, 'ffc_rt_wide.shift_long', wide_name(12))
    call enter_text(spelling, 'ffc_rt_wide.compare_long', wide_name(13))
    call enter_text(spelling, 'ffc_rt_wide.long_from_real', wide_name(14))
    call enter_text(spelling, 'ffc_rt_wide.long_to_real', wide_name(15))
    call enter_text(spelling, 'ffc_rt_wide.long_from_wide', wide_name(16))
    call enter_text(spelling, 'ffc_rt_wide.long_to_wide', wide_name(17))
    call enter_text(spelling, 'ffc_rt_wide.long_from_integer', wide_name(18))
    call enter_text(spelling, 'ffc_rt_wide.half_bits', wide_name(19))
    call enter_text(spelling, 'ffc_rt_wide.half_number', wide_name(20))
    call enter_text(spelling, 'ffc_rt_wide.rounded_to_half', wide_name(21))
    call enter_text(spelling, 'ffc_rt_wide.half_of_double', wide_name(22))
    call enter_text(spelling, 'ffc_rt_wide.add_r16', wide_name(23))
    call enter_text(spelling, 'ffc_rt_wide.multiply_r16', wide_name(24))
    call enter_text(spelling, 'ffc_rt_wide.divide_r16', wide_name(25))
    requests = 0
  end subroutine open_values

  subroutine begin_unit(place)                       ! of a procedure with this scope
    integer, intent(in) :: place
    integer :: i
    this_unit = place
    keeps_order = .false.
    call note_unit(place)
    link_place = -1
    if (place > 0) then
      outer_unit(place) = 0
      unit_link(place) = -1
    end if
    uses_temporary = .false.
    takes_elsewhere = .false.
    ends_place = -1
    index_place = 0
    is_masked = .false.
    needs_same_lengths = .false.
    packs = 0
    if (allocated(prepared)) return
    allocate (prepared(nodes), prepared_kind(nodes), prepared_place(nodes))
    prepared_count = 0
    moved_node = 0
    do i = 1, nodes
      prepared_kind(i) = 0
    end do
  end subroutine begin_unit

  ! ------ Statements. What they calculate on the way is in local memory, or in memory that is given back at their end

  subroutine open_statement(s)
    type(statement_record), intent(out) :: s
    s%start = code%count
    s%prepared = prepared_count
    s%uses_temporary = uses_temporary
    s%takes_elsewhere = takes_elsewhere
    s%ends_place = ends_place
    call reserve_local(8_int64, 8, s%mark_place)
    s%mark_variable = latest_variable()
    uses_temporary = .false.
    takes_elsewhere = .false.
    ends_place = -1
  end subroutine open_statement

  subroutine close_statement(s)
    type(statement_record), intent(in) :: s
    call forget(s%prepared)
    if (ends_place >= 0) then
      call make_room(s%start, 3)
      call set_operation(s%start + 1, o_local, t_none, 0, ends_place)
      call set_operation(s%start + 2, o_call, t_i64, n_count_ends, 0_int64)
      call set_operation(s%start + 3, o_store, t_i64, 0, 0_int64)
      call run_ends(ends_place)
    end if
    if (uses_temporary) then
      call make_room(s%start, 3)
      call set_operation(s%start + 1, o_local, t_none, 0, s%mark_place)
      if (takes_elsewhere) call set_operation(s%start + 2, o_mark, t_none, n_mark, 0_int64)
      if (.not. takes_elsewhere) call set_operation(s%start + 2, o_mark, t_none, n_mark, 1_int64)
      call set_operation(s%start + 3, o_store, t_i64, 0, 0_int64)
      call load_local(s%mark_place, t_i64)
      call add(o_release, t_none, n_release, 0_int64)
    else
      call drop_variable(s%mark_variable)
    end if
    uses_temporary = s%uses_temporary
    takes_elsewhere = s%takes_elsewhere
    ends_place = s%ends_place
  end subroutine close_statement

  ! Values of a function in the first statement of a construct end behind the construct. The caller has another statement
  ! around all of it
  subroutine close_inside(s)
    type(statement_record), intent(in) :: s
    integer(int64) :: place
    place = ends_place
    if (place < 0) then
      call close_statement(s)
      return
    end if
    call forget(s%prepared)
    uses_temporary = .true.
    takes_elsewhere = .true.
    if (s%ends_place >= 0) ends_place = s%ends_place
  end subroutine close_inside

  subroutine run_ends(place)                         ! of the results since there were as many as this, the last one first
    integer(int64), intent(in) :: place
    integer(int64) :: rest, number
    call open_address(rest)
    call add(o_call, t_i64, n_count_ends, 0_int64)
    call load_local(place, t_i64)
    call add_plain(o_subtract, t_i64)
    call add_plain(o_store, t_i64)
    call reserve_local(8_int64, 8, number)
    call add(o_local, t_none, 0, number)
    call add(o_call, t_i64, n_count_ends, 0_int64)
    call add_plain(o_store, t_i64)
    call open_counted_loop(rest)
    call load_local(number, t_i64)
    call add(o_call, t_i64, n_object_to_end, 1_int64)
    call convert(t_i64, t_u64)
    call load_local(number, t_i64)
    call add(o_call, t_i64, n_procedure_to_end, 1_int64)
    call convert(t_i64, t_u64)
    call add(o_call_address, t_none, 0, 1_int64)
    call change_local(number, t_i64, o_add, -1_int64)
    call close_counted_loop(rest)
    call load_local(place, t_i64)
    call add(o_call, t_none, n_drop_ends, 1_int64)
  end subroutine run_ends

  subroutine end_result_later(type, rank, form, result, is_element)          ! what the call wrote gets its final procedure behind the statement
    integer, intent(in) :: type, rank, form
    integer(int64), intent(in) :: result
    logical, intent(in) :: is_element                ! of an array, to which only an elemental procedure applies
    integer(int64) :: object, procedure, bytes
    integer :: name, single
    logical :: is_whole_value
    if (ends_place < 0) call reserve_local(8_int64, 8, ends_place)
    bytes = bytes_of(type)
    if (form == f_box) bytes = box_bytes(rank, .true.)
    if (types(type)%is_class) then                   ! no value has no type
      call load_local(result, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
      call open_address(procedure)
      call load_local(result + dimension_place(rank + 1, 0), t_u64)
      call load_box_field(table_free_array, t_u64)
      call add_plain(o_store, t_u64)
      call load_local(procedure, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
    else
      if (form == f_box) call request_type(r_free_array, type, name)
      single = 0
      if (is_element) single = final_of(type, 0)
      is_whole_value = .true.
      if (single > 0) is_whole_value = symbol(single)%is_elemental
      if (form /= f_box .and. is_whole_value) call request_type(r_free, type, name)
      if (form /= f_box .and. .not. is_whole_value) call request_type(r_free_parts, type, name)
      call open_address(procedure)
      call add(o_procedure_address, t_none, name, 0_int64)
      call add_plain(o_store, t_u64)
    end if
    call open_address(object)
    call add(o_constant, t_u64, 0, bytes)
    call take()
    call add_plain(o_store, t_u64)
    call load_local(object, t_u64)
    call add(o_local, t_none, 0, result)
    call add(o_constant, t_u64, 0, bytes)
    call add_plain(o_copy_memory, t_none)
    call load_local(procedure, t_i64)
    call load_local(object, t_i64)
    call add(o_call, t_none, n_end_later, 2_int64)
    if (types(type)%is_class) then
      call close_block()
      call close_block()
    end if
  end subroutine end_result_later

  recursive subroutine write_kept_copy(a)            ! the address of a copy of (x), whose components are freed behind the statement
    integer, intent(in) :: a
    integer(int64) :: object, copy
    integer :: type, name
    type = node(a)%type
    if (ends_place < 0) call reserve_local(8_int64, 8, ends_place)
    call reserve_local(bytes_of(type), 8, copy)
    call store_own_copy(a, type, copy)
    call open_address(object)
    call add(o_constant, t_u64, 0, bytes_of(type))
    call take()
    call add_plain(o_store, t_u64)
    call load_local(object, t_u64)
    call add(o_local, t_none, 0, copy)
    call add(o_constant, t_u64, 0, bytes_of(type))
    call add_plain(o_copy_memory, t_none)
    call request_type(r_free_parts, type, name)
    call add(o_procedure_address, t_none, name, 0_int64)
    call convert(t_u64, t_i64)
    call load_local(object, t_i64)
    call add(o_call, t_none, n_end_later, 2_int64)
    call load_local(object, t_u64)
  end subroutine write_kept_copy

  subroutine set_operation(at, operation, type, a, n)
    integer, intent(in) :: at, operation, type, a
    integer(int64), intent(in) :: n
    code%op(at)%code = operation
    code%op(at)%type = type
    code%op(at)%a = a
    code%op(at)%n = n
  end subroutine set_operation

  subroutine take()                                  ! the number of bytes on the stack becomes the address of new memory
    call add(o_take, t_none, n_take, 0_int64)
    call convert(t_i64, t_u64)
    uses_temporary = .true.
  end subroutine take

  subroutine expect_taken()                          ! by a procedure that is called
    uses_temporary = .true.
    takes_elsewhere = .true.
  end subroutine expect_taken

  ! For the array that the function p gives. If its size is known, the function gets only the address of the elements
  subroutine give_memory(p, box)
    integer, intent(in) :: p
    integer(int64), intent(in) :: box
    integer(int64) :: lower, extent, bytes
    integer :: r, k
    if (.not. is_fixed_result(p)) then
      call expect_taken()
      return
    end if
    r = symbol(p)%result
    call open_field(box, d_address)
    call add(o_constant, t_u64, 0, symbol(r)%elements*bytes_of(symbol(r)%type))
    call take()
    call add_plain(o_store, t_u64)
    bytes = bytes_of(symbol(r)%type)
    call store_field(box, d_length, bytes)
    call store_kind_of_box(box, symbol(r)%rank, (symbol(r)%type))
    do k = 1, symbol(r)%rank                         ! the first index of a value is 1
      call find_bounds_of(r, k, lower, extent)
      call store_field(box, dimension_place(k, d_lower), 1_int64)
      call store_field(box, dimension_place(k, d_extent), extent)
      call store_field(box, dimension_place(k, d_stride), bytes)
      bytes = bytes*extent
    end do
  end subroutine give_memory

  ! A function without a known interface can have a result of character(*)
  recursive subroutine give_length(p, closure, box)
    integer, intent(in) :: p
    integer(int64), intent(in) :: closure, box
    if (types(symbol(p)%type)%base /= b_character) return
    call add(o_local, t_none, 0, box + d_length)
    if (types(symbol(p)%type)%length < 0 .and. symbol(p)%length == 0) then
      if (closure < 0) call reject(symbol(p)%token, 'length not supported here')
      call load_local(closure, t_u64)                ! behind the procedure that is an argument
      call load_box_field(int(closure_bytes), t_i64)
    else
      call write_external_length(p)
    end if
    call add_plain(o_store, t_i64)
  end subroutine give_length

  recursive subroutine write_external_length(p)      ! i64, from the declaration of a function, not below 0
    integer, intent(in) :: p
    integer(int64) :: place
    if (types(symbol(p)%type)%length >= 0) then
      call add(o_constant, t_i64, 0, bytes_of(symbol(p)%type))
      return
    end if
    call open_address(place)
    call write_as(symbol(p)%length, t_i64)
    call scale_length(symbol(p)%type, t_i64)
    call add_plain(o_store, t_i64)
    call load_local(place, t_i64)
    call load_local(place, t_i64)
    call add_number(o_greater, t_i64, 0_int64)
    call convert(t_i32, t_i64)
    call add_plain(o_multiply, t_i64)
  end subroutine write_external_length

  subroutine pass_result(p, form, place)             ! the last argument of a call: memory for the result
    integer, intent(in) :: p, form
    integer(int64), intent(in) :: place
    if (form == f_box .and. is_fixed_result(p)) then
      call load_local(place, t_u64)
    else
      call add(o_local, t_none, 0, place)
    end if
  end subroutine pass_result

  function is_rounding(s) result(answer)             ! a function of the library that is written here
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%name == n_floor .or. symbol(s)%name == n_ceiling .or. symbol(s)%name == n_nint
  end function is_rounding

  subroutine write_rounding(name, number)            ! of a real number with 64 bits in local memory, to an integer with 64 bits
    integer, intent(in) :: name
    integer(int64), intent(in) :: number
    integer(int64) :: whole, rest
    call reserve_local(8_int64, 8, whole)
    call add(o_local, t_none, 0, whole)
    call load_local(number, t_f64)
    call convert(t_f64, t_i64)
    call add_plain(o_store, t_i64)
    if (name == n_nint) then
      call reserve_local(8_int64, 8, rest)
      call add(o_local, t_none, 0, rest)
    end if
    if (name /= n_nint) call load_local(whole, t_i64)
    call load_local(number, t_f64)
    call load_local(whole, t_i64)
    call convert(t_i64, t_f64)
    if (name == n_floor) then                        ! toward zero was too much for a negative number
      call add_plain(o_less, t_f64)
      call convert(t_i32, t_i64)
      call add_plain(o_subtract, t_i64)
    else if (name == n_ceiling) then
      call add_plain(o_greater, t_f64)
      call convert(t_i32, t_i64)
      call add_plain(o_add, t_i64)
    else                                             ! the difference is exact
      call add_plain(o_subtract, t_f64)
      call add_plain(o_store, t_f64)
      call load_local(whole, t_i64)
      call load_local(rest, t_f64)
      call add(o_constant, t_f64, 0, 4602678819172646912_int64)            ! 0.5
      call add_plain(o_greater_equal, t_f64)
      call convert(t_i32, t_i64)
      call add_plain(o_add, t_i64)
      call load_local(rest, t_f64)
      call add(o_constant, t_f64, 0, -4620693217682128896_int64)           ! -0.5
      call add_plain(o_less_equal, t_f64)
      call convert(t_i32, t_i64)
      call add_plain(o_subtract, t_i64)
    end if
  end subroutine write_rounding

  subroutine take_for_caller()                       ! the same for a result, which the caller still reads
    call add(o_call, t_i64, n_take, 1_int64)
    call convert(t_i64, t_u64)
    uses_temporary = .true.
    takes_elsewhere = .true.
  end subroutine take_for_caller

  subroutine make_room_for(n)                        ! a node that came after the others
    integer, intent(in) :: n
    integer, allocatable :: kinds(:), numbers(:)
    integer(int64), allocatable :: places(:)
    integer :: i
    allocate (kinds(2*n), numbers(2*n), places(2*n))
    do i = 1, 2*n
      kinds(i) = 0
    end do
    do i = 1, size(prepared_kind)
      kinds(i) = prepared_kind(i)
      numbers(i) = prepared(i)
      places(i) = prepared_place(i)
    end do
    call move_alloc(kinds, prepared_kind)
    call move_alloc(numbers, prepared)
    call move_alloc(places, prepared_place)
  end subroutine make_room_for

  subroutine set_prepared(n, kind, place)
    integer, intent(in) :: n, kind
    integer(int64), intent(in) :: place
    if (n > size(prepared_kind)) call make_room_for(n)
    if (prepared_kind(n) == 0) then
      prepared_count = prepared_count + 1
      prepared(prepared_count) = n
    end if
    prepared_kind(n) = kind
    prepared_place(n) = place
  end subroutine set_prepared

  subroutine forget(count)                           ! all but the first ones
    integer, intent(in) :: count
    do while (prepared_count > count)
      prepared_kind(prepared(prepared_count)) = 0
      prepared_count = prepared_count - 1
    end do
  end subroutine forget

  function is_prepared(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (n <= size(prepared_kind)) answer = prepared_kind(n) /= 0
  end function is_prepared

  recursive function can_fail(n) result(answer)      ! divides by an integer that can be 0. In where perhaps no element needs it
    integer, intent(in) :: n
    logical :: answer
    integer :: child
    answer = .false.
    if (node(n)%kind /= e_binary .and. node(n)%kind /= e_unary .and. node(n)%kind /= e_parentheses) return
    if (node(n)%kind == e_binary .and. node(n)%symbol == op_divide) answer = types(node(n)%type)%base == b_integer
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      answer = can_fail(child)
      child = node(child)%next
    end do
  end function can_fail

  recursive subroutine save_value(n)                 ! a single value, unless it costs nothing to write it twice
    integer, intent(in) :: n
    integer(int64) :: place
    if (is_prepared(n)) return
    if (node(n)%kind == e_literal .or. is_constant(n)) return
    if (is_masked .and. can_fail(n)) return
    if (is_value_type(node(n)%type)) then
      call open_value(place, ir_type(node(n)%type))
      call write_value(n)
      call add_plain(o_store, ir_type(node(n)%type))
      call set_prepared(n, p_value, place)
    else if (types(node(n)%type)%base == b_character) then
      call reserve_local(32_int64, 8, place)
      call store_text(n, place)
      call set_prepared(n, p_text, place)
    else if (types(node(n)%type)%base == b_complex) then
      call reserve_local(bytes_of(node(n)%type), 8, place)
      call write_complex(n, ir_type(node(n)%type), place)
      call set_prepared(n, p_value, place)
    else if (types(node(n)%type)%is_class .and. .not. is_designator(n)) then
      call open_address(place)
      call write_box(n, .true.)
      call add_plain(o_store, t_u64)
      call set_prepared(n, p_box, place)
    else
      call open_address(place)
      call write_derived(n)
      call add_plain(o_store, t_u64)
      call set_prepared(n, p_address, place)
    end if
  end subroutine save_value

  recursive subroutine store_text(n, place)          ! address and length
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    call fix_text(n)
    call add(o_local, t_none, 0, place)
    call write_text_address(n)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, place + 8)
    call write_length(n)
    call add_plain(o_store, t_i32)
  end subroutine store_text

  recursive subroutine store_own_text(n, place)      ! with new memory, so that a change of its variables does not matter
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    integer(int64) :: copy
    call store_text(n, place)
    call open_address(copy)
    call load_local(place + 8, t_i32)
    call convert(t_i32, t_u64)
    call take()
    call add_plain(o_store, t_u64)
    call load_local(copy, t_u64)
    call load_local(place, t_u64)
    call load_local(place + 8, t_i32)
    call convert(t_i32, t_u64)
    call add_plain(o_copy_memory, t_none)
    call copy_local(place, copy, t_u64)
  end subroutine store_own_text

  function result_bytes(n) result(bytes)             ! of the local memory that write_call needs for the result
    integer, intent(in) :: n
    integer(int64) :: bytes
    integer :: form
    form = result_form(interface_or(node(n)%symbol))
    bytes = 16
    if (form == f_box) bytes = box_bytes(node(n)%rank, .true.)
    if (form == f_address) then
      if (is_procedure_value(n)) bytes = closure_bytes
      if (.not. is_procedure_value(n)) bytes = bytes_of(node(n)%type)
    end if
  end function result_bytes

  subroutine open_value(place, type)                 ! the same for a value of this type of the output
    integer(int64), intent(out) :: place
    integer, intent(in) :: type
    call reserve_local(int(max(type_bytes(type), 8), int64), 8, place)
    call add(o_local, t_none, 0, place)
  end subroutine open_value

  subroutine open_address(place)                     ! a local variable for the address that the caller writes and stores
    integer(int64), intent(out) :: place
    call reserve_local(8_int64, 8, place)
    call add(o_local, t_none, 0, place)
  end subroutine open_address

  subroutine fail_if(message)                        ! if the value on the stack is 1
    character(len=*), intent(in) :: message
    integer :: name
    call write_message(message, name)
    call open_block(o_if)
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_i32, 0, int(len(message), int64))
    call add(o_call, t_none, n_fail, 2_int64)
    call close_block()
  end subroutine fail_if

  ! ------ Integer, logical and real values

  recursive subroutine write_as(n, type)             ! as a value of this type of the output
    integer, intent(in) :: n, type
    integer(int64) :: value, place
    integer :: name, own
    logical :: is_known
    if (types(node(n)%type)%base == b_integer .and. .not. type_is_real(type)) then
      call find_value(n, value, is_known)
      if (is_known .and. value < 0 .and. type_bytes(type) == 16) is_known = .not. is_unsigned(node(n)%type)
      if (is_known) then
        call add(o_constant, type, 0, value)
        return
      end if
    end if
    if (types(node(n)%type)%base == b_complex) then  ! its real part
      call reserve_local(32_int64, 8, place)
      call write_complex(n, type, place)
      call load_local(place, type)
      return
    end if
    if (is_long_pattern(n) .and. type_bytes(type) == 16) then
      call write_long_pattern(n, name)
      call add(o_address, t_none, name, 0_int64)
      call add_plain(o_load, type)
      return
    end if
    if (.not. is_value_type(node(n)%type)) call reject(node(n)%token, 'type not supported here')
    if (type == t_f64 .and. ir_type(node(n)%type) == t_f32) then
      call find_real_number(n, 4, value, is_known)
      if (is_known) then
        call widen(value, place)
        call add(o_constant, t_f64, 0, place)
        return
      end if
    end if
    own = ir_type(node(n)%type)
    if (keeps_order .and. own /= type .and. (own == t_f32 .or. own == t_f64 .or. type == t_f32 .or. type == t_f64)) then
      call add(o_local, t_none, 0, kept_place)
      call write_value(n)
      call convert(own, type)
      call keep_value(type)
      return
    end if
    call write_value(n)
    call convert(own, type)
  end subroutine write_as

  subroutine find_real_number(n, kind, bits, is_known)         ! of 0.5, -0.5 and the name of a constant
    integer, intent(in) :: n, kind
    integer(int64), intent(out) :: bits
    logical, intent(out) :: is_known
    bits = 0
    is_known = .false.
    if (node(n)%rank /= 0 .or. is_prepared(n)) return
    if (types(node(n)%type)%base /= b_real .or. types(node(n)%type)%kind /= kind) return
    if (is_text_pattern(n)) return
    call find_plain_real(n, is_known)
    if (is_known) call find_real(n, kind, bits)
  end subroutine find_real_number

  subroutine convert(from, to)
    integer, intent(in) :: from, to
    if (from /= to) call add(o_convert, to, from, 0_int64)
  end subroutine convert

  recursive subroutine write_condition(n)            ! i32
    integer, intent(in) :: n
    call write_as(n, t_i32)
  end subroutine write_condition

  recursive subroutine write_value(n)
    integer, intent(in) :: n
    integer :: type
    logical :: is_kept
    is_kept = .false.
    type = ir_type(node(n)%type)
    if (keeps_order) then
      is_kept = type == t_f32 .or. type == t_f64
      if (node(n)%kind == e_binary) then             ! a comparison can signal, too
        if (types(node(node(n)%child)%type)%base == b_real) is_kept = type_bytes(type) <= 8
      end if
    end if
    if (is_kept) call add(o_local, t_none, 0, kept_place)
    call write_plain_value(n)
    if (is_kept) call keep_value(type)
  end subroutine write_value

  recursive subroutine write_plain_value(n)
    integer, intent(in) :: n
    integer(int64) :: value
    logical :: is_known
    integer :: type, name
    type = ir_type(node(n)%type)
    if (is_prepared(n)) then
      call write_address(n)
      call add_plain(o_load, type)
      return
    end if
    if (type == t_f32 .or. type == t_f64) then
      call find_real_number(n, type_bytes(type), value, is_known)
      if (is_known) then
        call add(o_constant, type, 0, value)
        return
      end if
    else if (node(n)%rank == 0 .and. .not. type_is_real(type)) then
      call find_value(n, value, is_known)
      if (is_known) then
        call add(o_constant, type, 0, value)
        return
      end if
    else if (types(node(n)%type)%base == b_real .and. (node(n)%kind == e_binary .or. node(n)%kind == e_intrinsic)) then
      call find_plain_real(n, is_known)
      if (is_known) then                             ! with 80 or 128 bits
        call write_literal(n, name)
        call add(o_address, t_none, name, 0_int64)
        call add_plain(o_load, type)
        return
      end if
    end if
    select case (node(n)%kind)
    case (e_literal)
      if (.not. type_is_real(type) .and. .not. is_wide(node(n)%type) .and. .not. is_text_pattern(n)) &
        call reject(node(n)%token, 'constant not supported here')
      call write_literal(n, name)
      call add(o_address, t_none, name, 0_int64)
      call add_plain(o_load, type)
    case (e_name, e_member, e_element, e_images)
      if (node(n)%kind == e_member .and. node(n)%symbol == 0) then
        call write_part_of_value(n, type)
      else
        call write_address(n)
        call add_plain(o_load, type)
      end if
    case (e_parentheses, e_passed_value)
      call write_value(node(n)%child)
      if (node(n)%kind == e_parentheses .and. is_linked .and. .not. has_free_products) call add_plain(o_rounded, t_none)
    case (e_unary)
      call write_value(node(n)%child)
      if (types(node(n)%type)%base == b_logical) then
        call add_number(o_xor, type, 1_int64)
      else if (node(n)%symbol == op_subtract) then
        call add_plain(o_negate, type)
      end if
    case (e_binary)
      call write_binary(n, type)
    case (e_call)
      if (is_wide(node(n)%type)) then
        call reserve_local(result_bytes(n), 8, value)
        call write_call(n, value)
        call add(o_local, t_none, 0, value)
        if (result_form(interface_or(node(n)%symbol)) == f_box) then     ! of an allocatable or pointer
          call add_plain(o_load, t_u64)
        end if
      else
        call write_call(n, -1_int64)
      end if
    case (e_intrinsic)
      call write_intrinsic(n, type)
    case (e_choice)
      call write_choice(node(n)%child, type)
    case default
      call reject(node(n)%token, 'not supported here')
    end select
  end subroutine write_plain_value

  recursive subroutine write_choice(condition, type) ! (a ? b : c)
    integer, intent(in) :: condition, type
    integer :: value
    value = node(condition)%next
    call write_condition(condition)
    call add_plain(o_if, type)
    call write_as(value, type)
    call add_plain(o_else, t_none)
    if (node(node(value)%next)%next > 0) then
      call write_choice(node(value)%next, type)
    else
      call write_as(node(value)%next, type)
    end if
    call add_plain(o_end, t_none)
  end subroutine write_choice

  recursive subroutine write_part_of_value(n, type)  ! a%kind, text%len, z%re, z%im
    integer, intent(in) :: n, type
    integer :: a, name
    integer(int64) :: place
    a = node(n)%child
    name = token(node(node(a)%next)%token)%value
    if (name == n_kind) then
      call add(o_constant, type, 0, int(types(node(a)%type)%kind, int64))
    else if (name == n_len) then
      call write_character_count(a)
      call convert(t_i32, type)
    else
      call reserve_local(32_int64, 8, place)
      call write_complex(a, type, place)
      if (name == n_im) place = place + type_bytes(type)
      call load_local(place, type)
    end if
  end subroutine write_part_of_value

  function is_constant(n) result(answer)             ! the name of one with a known value
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind == e_name) answer = symbol(node(n)%symbol)%kind == s_constant .and. symbol(node(n)%symbol)%is_known
  end function is_constant

  recursive subroutine write_binary(n, type)
    integer, intent(in) :: n, type
    integer :: a, b, wide
    logical :: is_sum
    a = node(n)%child
    b = node(a)%next
    select case (node(n)%symbol)
    case (op_and, op_or)                             ! the second one only if it matters
      call write_condition(a)
      call add_plain(o_if, type)
      if (node(n)%symbol == op_or) then
        call add(o_constant, type, 0, 1_int64)
        call add_plain(o_else, t_none)
      end if
      call write_as(b, type)
      if (node(n)%symbol == op_and) then
        call add_plain(o_else, t_none)
        call add(o_constant, type, 0, 0_int64)
      end if
      call add_plain(o_end, t_none)
    case (op_add, op_subtract, op_multiply, op_divide)
      is_sum = n == growing_sum
      if (is_sum) growing_sum = a                    ! s + x*y - z: its first operand is such a sum again
      if (is_sum) then
        if (is_same_name(growing_name, b)) growing_sum = 0                 ! x*y + s
      end if
      call write_as(a, type)
      if (is_sum .and. is_product(a)) call keep_rounding(type)
      call write_as(b, type)
      if (is_sum .and. is_product(b)) call keep_rounding(type)
      if ((has_free_terms .or. is_sum .and. has_free_sum) .and. (type == t_f32 .or. type == t_f64)) then
        if (node(n)%symbol == op_add .or. node(n)%symbol == op_subtract) call add_plain(o_any_order, t_none)
      end if
      if (node(n)%symbol == op_add) call add_plain(o_add, type)
      if (node(n)%symbol == op_subtract) call add_plain(o_subtract, type)
      if (node(n)%symbol == op_multiply) call add_plain(o_multiply, type)
      if (node(n)%symbol == op_divide) call add_plain(o_divide, type)
    case (op_power)
      call write_power(n, a, b, type)
    case default
      if (types(node(a)%type)%base == b_character) then
        call write_comparison_of_texts(a, b, comparison(node(n)%symbol))
      else if (types(node(a)%type)%base == b_complex .or. types(node(b)%type)%base == b_complex) then
        call write_comparison_of_complex(a, b, node(n)%symbol)
      else
        wide = wider(node(a)%type, node(b)%type)
        call write_as(a, wide)
        call write_as(b, wide)
        call add_plain(comparison(node(n)%symbol), wide)
      end if
      call convert(t_i32, type)
    end select
  end subroutine write_binary

  function is_product(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == e_binary
    if (answer) answer = node(n)%symbol == op_multiply
  end function is_product

  ! The product on the stack is a term of s = s + x*y. A sum waits for its last value, and a sum of its own takes three cycles where
  ! one with the product takes four, on most processors. Sums in any order have several parts, which wait for each other less
  subroutine keep_rounding(type)
    integer, intent(in) :: type
    if (has_free_sum) return
    if (is_linked .and. .not. has_free_terms .and. (type == t_f32 .or. type == t_f64)) call add_plain(o_rounded, t_none)
  end subroutine keep_rounding

  ! The sum b in s = b, if its first operand or its last one is s. 0: it is none
  function growing_sum_of(a, b) result(n)
    integer, intent(in) :: a, b
    integer :: n, x
    n = 0
    if (node(a)%kind /= e_name) return
    x = b
    do while (node(x)%kind == e_binary)
      if (node(x)%symbol /= op_add .and. node(x)%symbol /= op_subtract) return
      if (node(x)%symbol == op_add .and. x == b) then
        if (is_same_name(a, (node(node(x)%child)%next))) n = b
      end if
      x = node(x)%child
    end do
    if (x /= b .and. is_same_name(a, x)) n = b
  end function growing_sum_of

  function is_same_name(a, b) result(answer)
    integer, intent(in) :: a, b
    logical :: answer
    answer = node(b)%kind == e_name
    if (answer) answer = node(a)%symbol == node(b)%symbol
  end function is_same_name

  function wider(a, b) result(type)                  ! the type of the output in which two numbers are compared
    integer, intent(in) :: a, b
    integer :: type
    logical :: is_real
    integer :: kind
    is_real = types(a)%base == b_real .or. types(b)%base == b_real .or. types(a)%base == b_complex .or. types(b)%base == b_complex
    if (.not. is_real) then
      type = ir_type(a)
      if (type_bytes(ir_type(b)) > type_bytes(type)) type = ir_type(b)
      return
    end if
    kind = 2
    if (types(a)%base /= b_integer) kind = types(a)%kind
    if (types(b)%base /= b_integer) kind = max(kind, types(b)%kind)
    type = t_f32
    if (kind == 2) type = t_f16
    if (kind == 8) type = t_f64
    if (kind == 10) type = t_x10
    if (kind == 16) type = t_x16
  end function wider

  function comparison(op) result(operation)
    integer, intent(in) :: op
    integer :: operation
    select case (op)
    case (op_equal, op_equivalent)
      operation = o_equal
    case (op_less)
      operation = o_less
    case (op_less_equal)
      operation = o_less_equal
    case (op_greater)
      operation = o_greater
    case (op_greater_equal)
      operation = o_greater_equal
    case default
      operation = o_not_equal
    end select
  end function comparison

  recursive subroutine write_comparison_of_texts(a, b, operation)
    integer, intent(in) :: a, b, operation
    if (is_one_character(a) .and. is_one_character(b)) then
      call write_character(a)
      call write_character(b)
      call add_plain(operation, character_type(a))
    else
      call write_text(b)
      call write_text(a)
      call call_comparison(a)
      call add_number(operation, t_i32, 0_int64)
    end if
  end subroutine write_comparison_of_texts

  recursive subroutine write_comparison_of_complex(a, b, op)
    integer, intent(in) :: a, b, op
    integer(int64) :: x, y, step
    integer :: type
    type = wider(node(a)%type, node(b)%type)
    step = type_bytes(type)
    call reserve_local(32_int64, 8, x)
    call reserve_local(32_int64, 8, y)
    call write_complex(a, type, x)
    call write_complex(b, type, y)
    call load_local(x, type)
    call load_local(y, type)
    call add_plain(o_equal, type)
    call load_local(x + step, type)
    call load_local(y + step, type)
    call add_plain(o_equal, type)
    call add_plain(o_and, t_i32)
    if (op == op_not_equal) call add_number(o_xor, t_i32, 1_int64)
  end subroutine write_comparison_of_complex

  ! a**b with a real or integer result. Small constant powers are products, in a linked program larger ones too, with the
  ! rounding of gfortran
  recursive subroutine write_power(n, a, b, type)
    integer, intent(in) :: n, a, b, type
    integer(int64) :: value, place, square, largest
    integer :: s, name
    logical :: is_known, has_factor
    integer :: slot(2)
    if (type == t_f16) then
      call write_power(n, a, b, t_f32)
      call convert(t_f32, type)
      return
    end if
    if (types(node(n)%type)%base == b_real) then
      call find_plain_real(n, is_known)
      if (is_known) then
        call write_literal(n, name)
        call add(o_address, t_none, name, 0_int64)
        call add_plain(o_load, ir_type(node(n)%type))
        call convert(ir_type(node(n)%type), type)
        return
      end if
      if (type == t_f32 .and. types(node(b)%type)%base == b_integer) then
        call find_plain_real(a, is_known)
        if (is_known) call find_value(b, value, is_known)
        if (is_known) then                           ! of two constants: rounded only once
          call write_power(n, a, b, t_f64)
          call convert(t_f64, t_f32)
          return
        end if
      end if
    end if
    is_known = .false.
    if (types(node(b)%type)%base == b_integer) call find_value(b, value, is_known)
    largest = 3
    if (is_linked) largest = 64
    if (is_known .and. value >= 1 .and. value <= largest) then
      call open_value(place, type)                   ! of a, a**2, a**4 and so on
      call write_as(a, type)
      call add_plain(o_store, type)
      has_factor = .false.
      do while (value > 0)
        if (mod(value, 2_int64) == 1) then
          call load_local(place, type)
          if (has_factor) call add_plain(o_multiply, type)
          has_factor = .true.
        end if
        value = value/2
        if (value > 0) then
          call open_value(square, type)              ! another place: a wide factor stands on the stack as its address
          call load_local(place, type)
          call load_local(place, type)
          call add_plain(o_multiply, type)
          call add_plain(o_store, type)
          place = square
        end if
      end do
      return
    end if
    call enter_text(spelling, 'power', name)
    if (types(node(b)%type)%base == b_integer) then
      if (type == t_f32) call find_procedure(name, '_r4_i8', s)
      if (type == t_f64) call find_procedure(name, '_r8_i8', s)
      if (type == t_x10 .or. type == t_x16) call find_procedure(name, '_r16_i8', s)
      if (type == t_i128) call find_procedure(name, '_i16_i8', s)
      if (type == t_u128) call find_procedure(name, '_u16_u16', s)
      if (.not. type_is_real(type) .and. type_bytes(type) < 16) call find_procedure(name, '_i8_i8', s)
      if (type > t_i64 .and. type <= t_u64) then
        call find_procedure(name, '_u8_u8', s)
        if (types(node(b)%type)%kind == 16) call find_procedure(name, '_u8_u16', s)
      end if
    else
      if (type == t_f32) call find_procedure(name, '_r4_r4', s)
      if (type == t_f64) call find_procedure(name, '_r8_r8', s)
      if (type == t_x10 .or. type == t_x16) call find_procedure(name, '_r16_r16', s)
    end if
    if (s == 0) call reject(node(n)%token, 'power not supported here')
    slot(1) = a
    slot(2) = b
    call write_library_value(s, slot, 2, type)
  end subroutine write_power

  recursive subroutine write_library_value(s, slot, count, type)           ! as a value of this type of the output
    integer, intent(in) :: s, count, type
    integer, intent(in) :: slot(:)
    integer(int64) :: place
    if (is_wide(symbol(s)%type)) then
      call reserve_local(16_int64, 8, place)
      call write_library_call(s, slot, count, place)
      call add(o_local, t_none, 0, place)
    else
      call write_library_call(s, slot, count, -1_int64)
    end if
    call convert(ir_type(symbol(s)%type), type)
  end subroutine write_library_value

  ! ------ Complex numbers: the two parts in local memory

  ! Any number as a complex one with parts of this type of the output
  recursive subroutine write_complex(n, type, place)
    integer, intent(in) :: n, type
    integer(int64), intent(in) :: place
    integer(int64) :: address, x, step
    integer :: a, own, name
    logical :: is_known
    step = type_bytes(type)
    if (types(node(n)%type)%base /= b_complex) then
      call add(o_local, t_none, 0, place)
      call write_as(n, type)
      call add_plain(o_store, type)
      call set_local(place + step, type, 0_int64)
      return
    end if
    own = ir_type(node(n)%type)
    a = node(n)%child
    if (is_prepared(n) .or. is_designator(n) .or. gives_pointer(n)) then
      call open_address(address)
      if (gives_pointer(n)) call write_pointed_address(n)
      if (.not. gives_pointer(n)) call write_address(n)
      call add_plain(o_store, t_u64)
      call copy_part(place, type, address, 0_int64, own)
      call copy_part(place + step, type, address, type_bytes(own) + 0_int64, own)
      return
    end if
    if (own /= type .and. node(n)%kind /= e_complex .and. node(n)%kind /= e_literal) then
      call reserve_local(32_int64, 8, x)             ! calculated with its own precision
      call write_complex(n, own, x)
      call convert_part(place, type, x, own)
      call convert_part(place + step, type, x + type_bytes(own), own)
      return
    end if
    select case (node(n)%kind)
    case (e_complex)
      call add(o_local, t_none, 0, place)
      call write_as(a, type)
      call add_plain(o_store, type)
      call add(o_local, t_none, 0, place + step)
      call write_as(node(a)%next, type)
      call add_plain(o_store, type)
    case (e_literal)                                 ! the bytes of a text
      call write_literal(n, name)
      call open_address(address)
      call add(o_address, t_none, name, 0_int64)
      call add_plain(o_store, t_u64)
      call copy_part(place, type, address, 0_int64, own)
      call copy_part(place + step, type, address, type_bytes(own) + 0_int64, own)
    case (e_parentheses)
      call write_complex(a, type, place)
    case (e_unary)
      call write_complex(a, type, place)
      if (node(n)%symbol == op_subtract) call negate_parts(place, type)
    case (e_binary)
      is_known = .false.
      if (node(n)%symbol == op_power) call store_known_power(n, place, is_known)
      if (.not. is_known) call write_complex_binary(n, a, type, place)
    case (e_choice)
      call write_chosen_complex(a, type, place)
    case (e_call)
      call write_call(n, place)
    case (e_intrinsic)
      if (step == 4 .or. step == 8) then             ! the same as in an initial value
        call find_complex(n, int(step), x, address, is_known)
        if (is_known) then
          call set_local(place, type, x)
          call set_local(place + step, type, address)
          return
        end if
      end if
      call write_complex_intrinsic(n, own, place)
    case default
      call reject(node(n)%token, 'complex number not supported here')
    end select
  end subroutine write_complex

  subroutine store_known_power(n, place, is_known)   ! the same as in an initial value, with all its digits
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    logical, intent(out) :: is_known
    integer(int64) :: word(4)
    integer :: kind, i
    kind = types(node(n)%type)%kind
    is_known = .false.
    if (kind == 4 .or. kind == 8) then
      call find_complex(n, kind, word(1), word(2), is_known)
      if (.not. is_known) return
      call set_local(place, ir_type(node(n)%type), word(1))
      call set_local(place + kind, ir_type(node(n)%type), word(2))
    else if (kind == 16) then
      call find_wide_complex(n, word, is_known)
      if (.not. is_known) return
      do i = 1, 4
        call set_local(place + 8*(i - 1), t_u64, word(i))
      end do
    end if
  end subroutine store_known_power

  subroutine copy_part(place, type, address, offset, own)        ! from behind an address in local memory
    integer(int64), intent(in) :: place, address, offset
    integer, intent(in) :: type, own
    call add(o_local, t_none, 0, place)
    call load_local(address, t_u64)
    call add_offset(offset)
    call add_plain(o_load, own)
    call convert(own, type)
    call add_plain(o_store, type)
  end subroutine copy_part

  subroutine convert_part(to, type, from, own)
    integer(int64), intent(in) :: to, from
    integer, intent(in) :: type, own
    call add(o_local, t_none, 0, to)
    call load_local(from, own)
    call convert(own, type)
    call add_plain(o_store, type)
  end subroutine convert_part

  subroutine negate_parts(place, type)
    integer(int64), intent(in) :: place
    integer, intent(in) :: type
    integer :: i
    do i = 0, 1
      call add(o_local, t_none, 0, place + i*type_bytes(type))
      call load_local(place + i*type_bytes(type), type)
      call add_plain(o_negate, type)
      call add_plain(o_store, type)
    end do
  end subroutine negate_parts

  recursive subroutine write_complex_binary(n, a, type, place)
    integer, intent(in) :: n, a, type
    integer(int64), intent(in) :: place
    integer(int64) :: x, y, z, unit, step, power
    integer :: b, operation, i, s, name
    logical :: is_known
    integer :: slot(2)
    b = node(a)%next
    step = type_bytes(type)
    if (node(n)%symbol == op_divide .and. types(node(b)%type)%base /= b_complex) then
      call write_quotient(a, b, type, place)         ! z*r becomes z*(r, 0): the sign of a zero is that of the full product
      return
    end if
    if (node(n)%symbol == op_divide .and. step <= 8) then
      if (only_part(b) > 0) then
        call write_mixed_quotient(a, b, type, place)
        return
      end if
    end if
    select case (node(n)%symbol)
    case (op_add, op_subtract, op_multiply)
      call reserve_local(32_int64, 8, x)
      call reserve_local(32_int64, 8, y)
      call write_complex(a, type, x)
      call write_complex(b, type, y)
      if (only_part(a) + only_part(b) > 0) then
        call write_mixed(node(n)%symbol, place, x, y, only_part(a), only_part(b), type)
        return
      end if
      if (node(n)%symbol == op_multiply) then
        if (split_cost(b) < split_cost(a)) then
          call write_product(place, y, x, type)
        else
          call write_product(place, x, y, type)
        end if
        return
      end if
      operation = o_add
      if (node(n)%symbol == op_subtract) operation = o_subtract
      do i = 0, 1
        call add(o_local, t_none, 0, place + i*step)
        call load_local(x + i*step, type)
        call load_local(y + i*step, type)
        call add_plain(operation, type)
        call add_plain(o_store, type)
      end do
    case (op_divide, op_power)
      is_known = .false.
      if (node(n)%symbol == op_power .and. types(node(b)%type)%base == b_integer) call find_value(b, power, is_known)
      if (is_known .and. power == 1) then
        call write_complex(a, type, place)
        return
      end if
      if (is_known .and. power >= 2 .and. power <= 4) then
        call reserve_local(32_int64, 8, x)
        call reserve_local(32_int64, 8, y)
        call write_complex(a, type, x)
        if (power == 2) then
          call write_product(place, x, x, type)
          return
        end if
        call reserve_local(32_int64, 8, unit)        ! a factor of one as in the library: it decides about the sign of a zero
        call reserve_local(32_int64, 8, z)
        do i = 0, 1
          call add(o_local, t_none, 0, unit + i*step)
          call add(o_constant, t_i32, 0, int(1 - i, int64))
          call convert(t_i32, type)
          call add_plain(o_store, type)
        end do
        call write_product(y, x, x, type)
        if (power == 3) then
          call write_product(z, unit, x, type)
          call write_product(place, z, y, type)
        else
          call write_product(z, y, y, type)
          call write_product(place, unit, z, type)
        end if
        return
      end if
      if (node(n)%symbol == op_divide .and. has_free_quotients .and. step <= 8) then
        call write_free_quotient(a, b, type, place)
        return
      end if
      if (node(n)%symbol == op_divide) then
        call enter_text(spelling, 'quotient', name)
        if (step <= 4) call find_procedure(name, '_c4', s)
        if (step == 8) call find_procedure(name, '_c8', s)
        if (step == 16) call find_procedure(name, '_c16', s)
      else
        call enter_text(spelling, 'power', name)
        if (step < 16) then
          if (types(node(b)%type)%base == b_integer .and. step <= 4) call find_procedure(name, '_c4_i8', s)
          if (types(node(b)%type)%base == b_integer .and. step == 8) call find_procedure(name, '_c8_i8', s)
          if (types(node(b)%type)%base /= b_integer .and. step <= 4) call find_procedure(name, '_c4_c4', s)
          if (types(node(b)%type)%base /= b_integer .and. step == 8) call find_procedure(name, '_c8_c8', s)
        else
          if (types(node(b)%type)%base == b_integer) call find_procedure(name, '_c16_i8', s)
          if (types(node(b)%type)%base /= b_integer) call find_procedure(name, '_c16_c16', s)
        end if
      end if
      if (s == 0) call reject(node(n)%token, 'operator not supported here')
      slot(1) = a
      slot(2) = b
      call write_library_complex(s, slot, 2, type, place)
    case default
      call reject(node(n)%token, 'operator not supported here')
    end select
  end subroutine write_complex_binary

  recursive subroutine write_free_quotient(a, b, type, place)          ! a*conjg(b)/abs(b)**2, whose square can overflow
    integer, intent(in) :: a, b, type
    integer(int64), intent(in) :: place
    integer(int64) :: x, y, size_of_b
    integer :: step, i
    step = type_bytes(type)
    call reserve_local(32_int64, 8, x)
    call reserve_local(32_int64, 8, y)
    call reserve_local(8_int64, 8, size_of_b)
    call write_complex(a, type, x)
    call write_complex(b, type, y)
    call write_products(size_of_b, y, y, y + step, y + step, o_add, type)
    call write_products(place, x, y, x + step, y + step, o_add, type)
    call write_products(place + step, x + step, y, x, y + step, o_subtract, type)
    do i = 0, 1
      call add(o_local, t_none, 0, place + i*step)
      call load_local(place + i*step, type)
      call load_local(size_of_b, type)
      call add_plain(o_divide, type)
      call add_plain(o_store, type)
    end do
  end subroutine write_free_quotient

  recursive subroutine write_quotient(z, r, type, place)         ! z/r with a real number r: both parts of z alone
    integer, intent(in) :: z, r, type
    integer(int64), intent(in) :: place
    integer(int64) :: x, y, part
    integer :: i
    call reserve_local(32_int64, 8, x)
    call reserve_local(16_int64, 8, y)
    call write_complex(z, type, x)
    call store_as(r, type, y)
    do i = 0, 1
      part = i*type_bytes(type)
      call add(o_local, t_none, 0, place + part)
      call load_local(x + part, type)
      call load_local(y, type)
      call add_plain(o_divide, type)
      call add_plain(o_store, type)
    end do
  end subroutine write_quotient

  ! (x, y)/(r, 0) is (x/r, y/r), (x, y)/(0, r) is (y/r, -x/r), with zeros as in write_mixed
  recursive subroutine write_mixed_quotient(a, b, type, place)
    integer, intent(in) :: a, b, type
    integer(int64), intent(in) :: place
    integer(int64) :: x, y, step
    integer :: part, i, from
    part = only_part(b)
    step = type_bytes(type)
    call reserve_local(32_int64, 8, x)
    call reserve_local(32_int64, 8, y)
    call write_complex(a, type, x)
    call write_complex(b, type, y)
    do i = 0, 1
      from = i
      if (part == 2) from = 1 - i
      call add(o_local, t_none, 0, place + i*step)
      if (part == 2 .and. i == 1) call write_zero(type)
      call load_local(x + from*step, type)
      call load_local(y + (part - 1)*step, type)
      call add_plain(o_divide, type)
      if (part == 2 .and. i == 1) call add_plain(o_subtract, type)
      if (.not. has_free_terms .and. part == 2 .and. i == 0) then
        call write_zero(type)
        call add_plain(o_add, type)
      end if
      call add_plain(o_store, type)
    end do
  end subroutine write_mixed_quotient

  ! 1: a number has only a real part, such as r in z*r, 2: only an imaginary one, such as (0, 1)*r, 0: both. The other part is an
  ! exact zero, and no operation needs it. With exact functions, all products of the parts are calculated, as other compilers do
  recursive function only_part(n) result(part)
    integer, intent(in) :: n
    integer :: part, other, kind
    integer :: slot(12)
    integer(int64) :: x, y
    logical :: is_known
    part = 0
    if (has_exact_functions) return
    if (types(node(n)%type)%base /= b_complex) then
      part = 1
      return
    end if
    select case (node(n)%kind)
    case (e_parentheses, e_unary)
      part = only_part(node(n)%child)
    case (e_binary)
      part = only_part(node(n)%child)
      if (part == 0) return
      other = only_part(node(node(n)%child)%next)
      select case (node(n)%symbol)
      case (op_add, op_subtract)
        if (other /= part) part = 0
      case (op_multiply)
        if (other == 0) part = 0
        if (other == 2) part = 3 - part
      case (op_divide)
        if (types(node(node(node(n)%child)%next)%type)%base == b_complex) part = 0
      case default
        part = 0
      end select
    case (e_intrinsic)
      if (.not. is_named(n, 'cmplx') .or. node(n)%rank > 0) return
      call fill_intrinsic_slots(n, slot)
      if (slot(2) == 0) then
        part = only_part(slot(1))
      else if (is_exact_zero(slot(2))) then
        part = 1
      else if (is_exact_zero(slot(1))) then
        part = 2
      end if
    case (e_complex, e_name)
      kind = types(node(n)%type)%kind
      if (node(n)%kind == e_name .and. .not. is_constant(n)) return
      if (node(n)%rank > 0 .or. kind /= 4 .and. kind /= 8) return
      call find_complex(n, kind, x, y, is_known)
      if (.not. is_known .or. (x == 0 .and. y == 0)) return     ! a quotient by zero is not a number, with both parts
      if (y == 0) part = 1
      if (x == 0) part = 2
    end select
  end function only_part

  function is_exact_zero(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer(int64) :: bits
    call find_plain_real(n, answer)
    if (answer) call find_real(n, 8, bits)
    if (answer) answer = bits == 0
  end function is_exact_zero

  ! x + y, x - y or x*y, where one of them or both have only one part. 0 - a instead of -a and 0 + a instead of a, because the
  ! exact zero decides the sign of a zero. a - 0 is a
  subroutine write_mixed(symbol, place, x, y, part_of_x, part_of_y, type)
    integer, intent(in) :: symbol, part_of_x, part_of_y, type
    integer(int64), intent(in) :: place, x, y
    integer(int64) :: step
    logical :: has_x(2), has_y(2)    ! real and imaginary part
    integer :: i, k
    step = type_bytes(type)
    do i = 0, 1
      has_x(i + 1) = part_of_x /= 2 - i
      has_y(i + 1) = part_of_y /= 2 - i
    end do
    do i = 0, 1
      call add(o_local, t_none, 0, place + i*step)
      if (symbol == op_multiply) then                ! one of the two products at most
        k = 2
        if (has_x(1) .and. has_y(i + 1)) k = 0
        if (has_x(2) .and. has_y(2 - i)) k = 1
        if (k == 2 .or. k == 1 .and. i == 0) call write_zero(type)
        if (k < 2) then
          call load_local(x + k*step, type)
          call load_local(y + abs(i - k)*step, type)
          call add_plain(o_multiply, type)
        end if
        if (k == 1 .and. i == 0) call add_plain(o_subtract, type)
      else
        if (.not. has_x(i + 1) .and. (symbol == op_subtract .or. .not. has_y(i + 1))) call write_zero(type)
        if (has_x(i + 1)) call load_local(x + i*step, type)
        if (has_y(i + 1)) call load_local(y + i*step, type)
        if (has_y(i + 1) .and. symbol == op_subtract) call add_plain(o_subtract, type)
        if (symbol == op_add .and. (has_x(i + 1) .neqv. has_y(i + 1)) .and. .not. has_free_terms) then
          call write_zero(type)
          call add_plain(o_add, type)
        end if
        if (has_y(i + 1) .and. symbol == op_add .and. has_x(i + 1)) call add_plain(o_add, type)
      end if
      call add_plain(o_store, type)
    end do
  end subroutine write_mixed

  subroutine write_zero(type)
    integer, intent(in) :: type
    call add(o_constant, t_i32, 0, 0_int64)
    call convert(t_i32, type)
  end subroutine write_zero

  ! In a product of complex numbers, each part of one of them stands in all lanes, and the other one stays as it is. For a number
  ! without an index these lanes stay the same in a loop, and from memory they come as fast as both parts
  recursive function split_cost(n) result(cost)
    integer, intent(in) :: n
    integer :: cost
    cost = 3
    if (node(n)%kind == e_element .or. node(n)%kind == e_member .or. node(n)%kind == e_name) cost = 2
    if (node(n)%kind == e_literal .or. node(n)%kind == e_name .and. node(n)%rank == 0) cost = 0
    if (node(n)%kind == e_parentheses) cost = split_cost(node(n)%child)
    if (node(n)%kind /= e_intrinsic) return
    if (is_named(n, 'conjg')) cost = min(1, split_cost(node(n)%child))
  end function split_cost

  subroutine write_product(place, x, y, type)        ! place is neither x nor y
    integer(int64), intent(in) :: place, x, y
    integer, intent(in) :: type
    integer(int64) :: step
    step = type_bytes(type)
    call write_products(place, x, y, x + step, y + step, o_subtract, type)
    call write_products(place + step, x, y + step, x + step, y, o_add, type)
  end subroutine write_product

  ! a*b + c*d or a*b - c*d. Only one product can share the rounding of the sum. Here it is always the same one, as the instructions
  ! of the processor want it, so that the result does not depend on how the optimiser groups them: for complex numbers the products of
  ! a stand together, and so do those of c
  subroutine write_products(place, a, b, c, d, operation, type)
    integer(int64), intent(in) :: place, a, b, c, d
    integer, intent(in) :: operation, type
    call add(o_local, t_none, 0, place)
    call load_local(a, type)
    call load_local(b, type)
    call add_plain(o_multiply, type)
    if (runs_on_arm64) call keep_rounding(type)
    call load_local(c, type)
    call load_local(d, type)
    call add_plain(o_multiply, type)
    if (.not. runs_on_arm64) call keep_rounding(type)
    call add_plain(operation, type)
    call add_plain(o_store, type)
  end subroutine write_products

  recursive subroutine write_complex_intrinsic(n, type, place)   ! type: that of the result
    integer, intent(in) :: n, type
    integer(int64), intent(in) :: place
    integer :: a, b, kind, s
    integer :: slot(12)
    logical :: is_done
    call fill_intrinsic_slots(n, slot)
    a = slot(1)
    if (is_named(n, 'conjg')) then
      call write_complex(a, type, place)
      call add(o_local, t_none, 0, place + type_bytes(type))
      call load_local(place + type_bytes(type), type)
      call add_plain(o_negate, type)
      call add_plain(o_store, type)
    else if (is_named(n, 'cmplx')) then
      b = slot(2)
      call write_complex(a, type, place)
      if (b > 0) then
        call add(o_local, t_none, 0, place + type_bytes(type))
        call write_as(b, type)
        call add_plain(o_store, type)
      end if
    else
      call write_reduction_or_nothing(n, slot, place, is_done)
      if (is_done) return
      if (intrinsic(node(n)%symbol)%rule == i_transfer) then
        call write_transfer(n, slot, place)
        return
      end if
      if (intrinsic(node(n)%symbol)%rule == i_merge) then
        call write_condition(slot(3))
        call open_block(o_if)
        call write_complex(a, type, place)
        call add_plain(o_else, t_none)
        call write_complex(slot(2), type, place)
        call close_block()
        return
      end if
      kind = types(node(n)%type)%kind
      call find_library(n, a, s)
      if (types(symbol(s)%type)%kind == kind) then
        call write_library_call(s, slot, intrinsic(node(n)%symbol)%count, place)
      else
        call write_library_complex(s, slot, intrinsic(node(n)%symbol)%count, type, place)
      end if
    end if
  end subroutine write_complex_intrinsic

  recursive subroutine write_library_complex(s, slot, count, type, place)
    integer, intent(in) :: s, slot(:), count, type
    integer(int64), intent(in) :: place
    integer(int64) :: x
    integer :: own
    call reserve_local(32_int64, 8, x)
    call write_library_call(s, slot, count, x)
    own = ir_type(symbol(s)%type)
    call convert_part(place, type, x, own)
    call convert_part(place + type_bytes(type), type, x + type_bytes(own), own)
  end subroutine write_library_complex


  ! ------ Addresses

  subroutine write_frame_place(unit, place)          ! in the local memory of this procedure or of one around it
    integer, intent(in) :: unit
    integer(int64), intent(in) :: place
    integer :: at
    if (unit == this_unit) then
      call add(o_local, t_none, 0, place)
      return
    end if
    call share_place(unit, place)
    call load_local(link_place, t_u64)
    at = outer_unit(this_unit)
    do while (at > 0 .and. at /= unit)
      if (unit_link(at) < 0) exit
      call share_place(at, (unit_link(at)))
      call add_offset(unit_link(at))
      call note_object(4*(2*symbols_used + at) + 3, 8_int64)
      call add_plain(o_load, t_u64)
      at = outer_unit(at)
    end do
    call add_offset(place)
  end subroutine write_frame_place

  ! Which local variables procedures inside use. All others are only reached by their own procedure, whatever it calls
  subroutine note_unit(unit)                         ! its operations follow
    integer, intent(in) :: unit
    integer, allocatable :: larger(:)
    integer :: i
    if (.not. allocated(unit_begin)) allocate (unit_begin(1000), unit_written(1000))
    if (written_units == size(unit_begin)) then
      allocate (larger(2*written_units))
      do i = 1, written_units
        larger(i) = unit_begin(i)
      end do
      call move_alloc(larger, unit_begin)
      allocate (larger(2*written_units))
      do i = 1, written_units
        larger(i) = unit_written(i)
      end do
      call move_alloc(larger, unit_written)
    end if
    written_units = written_units + 1
    unit_begin(written_units) = code%count
    unit_written(written_units) = unit
  end subroutine note_unit

  subroutine share_place(unit, place)
    integer, intent(in) :: unit
    integer(int64), intent(in) :: place
    integer, allocatable :: more_next(:)
    integer(int64), allocatable :: more_places(:)
    integer :: i
    if (.not. allocated(shared_first)) then
      allocate (shared_first(scopes + 1), shared_next(1000), shared_place(1000))
      do i = 1, size(shared_first)
        shared_first(i) = 0
      end do
    end if
    i = shared_first(unit)
    do while (i > 0)
      if (shared_place(i) == place) return
      i = shared_next(i)
    end do
    if (shared_places == size(shared_place)) then
      allocate (more_next(2*shared_places), more_places(2*shared_places))
      do i = 1, shared_places
        more_next(i) = shared_next(i)
        more_places(i) = shared_place(i)
      end do
      call move_alloc(more_next, shared_next)
      call move_alloc(more_places, shared_place)
    end if
    shared_places = shared_places + 1
    shared_place(shared_places) = place
    shared_next(shared_places) = shared_first(unit)
    shared_first(unit) = shared_places
  end subroutine share_place

  subroutine mark_shared_variables()                 ! when all procedures are written
    integer :: k, i, last, s, unit
    if (.not. allocated(shared_first)) return
    last = code%count
    do k = written_units, 1, -1                      ! operations that were taken back can lie behind the next beginning
      unit = unit_written(k)
      if (unit > 0) then
        if (shared_first(unit) > 0) then
          do i = unit_begin(k) + 1, last
            if (code%op(i)%code /= o_variable) cycle
            s = shared_first(unit)
            do while (s > 0)
              if (shared_place(s) >= code%op(i)%n .and. shared_place(s) < code%op(i)%n + code%op(i)%a) then
                code%op(i)%code = o_shared
                exit
              end if
              s = shared_next(s)
            end do
          end do
        end if
      end if
      last = min(last, unit_begin(k))
    end do
  end subroutine mark_shared_variables

  subroutine find_regions()                          ! procedures with a parallel construct, which becomes a procedure within them
    integer :: i, control
    allocate (has_region(scopes + 1), outer_unit(scopes + 1), unit_link(scopes + 1))
    do i = 1, scopes + 1
      has_region(i) = .false.
      outer_unit(i) = 0
      unit_link(i) = -1
    end do
    do i = 1, nodes
      if (node(i)%kind == r_do_construct) then
        call find_shared_loop((node(i)%child), control)
        if (control > 0) has_region(unit_scope(symbol(node(node(control)%child)%symbol)%scope)) = .true.
      end if
      if (node(i)%kind /= r_directive_construct .or. node(i)%type /= d_parallel) cycle
      if (node(i)%symbol > 0) has_region(unit_scope((node(i)%symbol))) = .true.
    end do
  end subroutine find_regions

  ! ------ Flags and modes of real arithmetic (17.3, 17.4)

  subroutine find_modes()                            ! before the first procedure
    integer :: i
    do i = 1, nodes
      if (.not. has_modes) has_modes = uses_mode(i)
    end do
  end subroutine find_modes

  function uses_mode(n) result(answer)               ! a call of ieee_set_flag, ieee_get_rounding_mode and the like
    integer, intent(in) :: n
    logical :: answer
    integer :: name
    answer = .false.
    if (node(n)%kind /= e_intrinsic .or. node(n)%child == 0) return
    if (token(node(node(n)%child)%token)%kind /= k_name) return
    name = intrinsic_name(n)
    answer = begins_with(name, 'ieee_get_')
    if (.not. answer) answer = begins_with(name, 'ieee_set_')
  end function uses_mode

  function begins_with(name, text) result(answer)
    integer, intent(in) :: name
    character(len=*), intent(in) :: text
    logical :: answer
    integer :: first, i
    answer = name > 0
    if (.not. answer) return
    first = spelling%first(name)
    answer = spelling%first(name + 1) - first >= len(text)
    do i = 1, len(text)
      if (answer) answer = spelling%text%c(first + i - 1) == text(i:i)
    end do
  end function begins_with

  !> As with gfortran, only a procedure with a USE of its own begins with quiet flags and restores the modes
  recursive function has_own_use(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer :: child, i
    answer = .false.
    if (node(n)%kind == r_use_stmt) then             ! use, intrinsic :: ieee_arithmetic
      do i = node(n)%token + 1, min(node(n)%token + 5, tokens)
        if (token(i)%kind == k_name .and. .not. answer) answer = begins_with(token(i)%value, 'ieee_')
      end do
      return
    end if
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      if (node(child)%kind /= r_internal_subprogram_part) &
        answer = has_own_use(child)
      child = node(child)%next
    end do
  end function has_own_use

  recursive function contains_mode(n) result(answer) ! not in its internal procedures
    integer, intent(in) :: n
    logical :: answer
    integer :: child
    answer = uses_mode(n)
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      if (node(child)%kind /= r_internal_subprogram_part) answer = contains_mode(child)
      child = node(child)%next
    end do
  end function contains_mode

  subroutine open_modes(n, is_program)               ! a procedure begins with quiet flags
    integer, intent(in) :: n
    logical, intent(in) :: is_program
    integer(int64) :: place
    keeps_order = has_modes
    if (keeps_order) keeps_order = contains_mode(n)
    call open_kept()
    restores_modes = keeps_order .and. .not. is_program
    if (restores_modes) restores_modes = has_own_use(n)
    if (.not. restores_modes) return
    call open_state(first_modes)
    call open_state(place)
    call add(o_local, t_none, 0, place)
    call load_local(first_modes, t_i64)
    call add_number(o_and, t_i64, -64_int64)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, place)
    call add(o_call, t_none, n_set_state, 1_int64)
  end subroutine open_modes

  subroutine open_state(place)                       ! the present one, the lowest 6 bits are the flags
    integer(int64), intent(out) :: place
    call reserve_local(8_int64, 8, place)
    call set_local(place, t_i64, 0_int64)
    call add(o_local, t_none, 0, place)
    call add(o_call, t_none, n_get_state, 1_int64)
  end subroutine open_state

  subroutine close_modes()                           ! the modes are as before, and no flag has become quiet
    integer(int64) :: place
    if (.not. restores_modes) return
    call open_state(place)
    call add(o_local, t_none, 0, place)
    call load_local(place, t_i64)
    call add_number(o_and, t_i64, 63_int64)
    call load_local(first_modes, t_i64)
    call add_plain(o_or, t_i64)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, place)
    call add(o_call, t_none, n_set_state, 1_int64)
  end subroutine close_modes

  subroutine open_kept()                             ! at the beginning of a procedure or of a region
    if (keeps_order) call open_state(kept_place)
  end subroutine open_kept

  ! The value on the stack is calculated between the calls around it. The address of the kept place stands below it
  subroutine keep_value(type)
    integer, intent(in) :: type
    call add_plain(o_store, type)
    call add_plain(o_fence, t_none)
    call load_local(kept_place, type)
  end subroutine keep_value

  subroutine set_link(outer)                         ! of the procedure that begins. outer: unit around it. link_place is set
    integer, intent(in) :: outer
    outer_unit(this_unit) = outer
    unit_link(this_unit) = link_place
    call add(o_nest, t_none, 0, int(nest_of(this_unit), int64))
  end subroutine set_link

  function nest_of(unit) result(nest)                ! the number of units around it
    integer, intent(in) :: unit
    integer :: nest, at
    nest = 0
    at = outer_unit(unit)
    do while (at > 0)
      nest = nest + 1
      at = outer_unit(at)
    end do
  end function nest_of

  recursive subroutine write_home(s)                           ! the address of the object, or of its box
    integer, intent(in) :: s
    if (symbol(s)%kind == s_component) then          ! a len parameter in the declaration of a component
      call load_local(object_address, t_u64)
      call add_offset(symbol(s)%place)
      return
    end if
    if (symbol(s)%address > 0) then
      call write_pointed_home(s)
      return
    end if
    if (symbol(s)%is_volatile) call add_plain(o_fence, t_none)       ! what an earlier load found can have changed
    select case (object(s)%home)
    case (h_data)
      if (symbol(s)%is_threadprivate .and. .not. writes_first_values) then
        call write_own_copy(s)
      else
        call add(o_address, t_none, int(object(s)%place), object(s)%offset)
      end if
    case (h_value)
      call add(o_parameter, t_none, 0, object(s)%place)
    case (h_parameter)
      call add(o_parameter, t_none, 0, object(s)%place)
      call add_plain(o_load, t_u64)
    case (h_local)
      call write_frame_place(object(s)%unit, object(s)%place)
      if (symbol(s)%is_target .or. symbol(s)%is_asynchronous .or. symbol(s)%is_volatile .or. symbol(s)%corank /= 0) &
        call share_place((object(s)%unit), (object(s)%place))        ! a procedure can keep this address
    case (h_indirect)
      call write_frame_place(object(s)%unit, object(s)%place)
      if (object(s)%unit /= this_unit .or. symbol(s)%argument > 0) &           ! it stays while this procedure runs
        call note_object(4*(symbols_used + s) + 3, 8_int64)
      call add_plain(o_load, t_u64)
    case default
      call reject(symbol(s)%token, 'variable not supported here')
    end select
    if (object(s)%home == h_value) return            ! nothing else has this value
    if (object(s)%is_box) call note_box(s)
    if (object(s)%is_box) return
    if (object(s)%is_alias .and. object(s)%selector > 0) then
      call note_object(object_of(object(s)%selector), 0_int64)
    else
      call note_object(object_number(s), existing_bytes(s))
    end if
  end subroutine write_home

  ! The address on the stack belongs to this object, or to the box of a variable, which is an object of its own
  subroutine note_object(number, bytes)
    integer, intent(in) :: number
    integer(int64), intent(in) :: bytes
    integer :: unit
    if (number == 0) return
    unit = unit_of_object(number/4)
    if (unit > 0 .and. unit /= this_unit) call add(o_nest, t_none, 0, int(nest_of(unit), int64))
    call add(o_object, t_none, int(bytes), int(number, int64))
  end subroutine note_object

  function unit_of_object(s) result(unit)            ! in whose local memory the variable or its address stands, 0: in no one's
    integer, intent(in) :: s                         ! above symbols_used: the address itself, which its own procedure still writes
    integer :: unit
    unit = 0
    if (s <= 0 .or. s > symbols_used) return
    if (object(s)%home == h_local .or. object(s)%home == h_indirect) unit = object(s)%unit
  end function unit_of_object

  function used_bytes(s) result(bytes)               ! of what the box points to, negative: once the program uses a part of it
    integer, intent(in) :: s
    integer(int64) :: bytes
    bytes = 0
    if (symbol(s)%rank /= 0 .or. symbol(s)%type == 0) return
    if (types(symbol(s)%type)%is_class .or. types(symbol(s)%type)%base /= b_derived) return
    bytes = -max(bytes_of(symbol(s)%type), 0_int64)
  end function used_bytes

  subroutine note_box(s)
    integer, intent(in) :: s
    call note_object(box_number(s), existing_bytes(s))
    if (box_number(s) == 0) call note_descriptor()
  end subroutine note_box

  subroutine note_descriptor()                       ! at the address on the stack: no store of a real number changes it
    call add(o_object, t_none, 0, 1_int64)
  end subroutine note_descriptor

  recursive function object_of(n) result(number)     ! that has the memory of this variable or part
    integer, intent(in) :: n
    integer :: number, s
    number = 0
    s = node(n)%symbol
    select case (node(n)%kind)
    case (e_name)
      if (is_constant(n) .or. is_procedure_value(n)) return
      number = object_number(s)
      if (object(s)%is_alias .and. object(s)%selector > 0) number = object_of(object(s)%selector)
    case (e_member)
      if (s == 0) then
        if (is_designator(n)) number = object_of(node(n)%child)
      else if (is_box(s)) then
        number = part_number(s, object_of(node(n)%child))
      else if (symbol(s)%kind == s_component .and. .not. is_sized_by_object(s)) then
        number = object_of(node(n)%child)
      end if
    case (e_element, e_part, e_substring, e_images)
      number = object_of(node(n)%child)
    end select
  end function object_of

  subroutine write_box_place(array, box)             ! box: place of the address of its box
    integer, intent(in) :: array
    integer(int64), intent(in) :: box
    integer(int64) :: bytes
    call load_local(box, t_u64)
    if (node(array)%kind == e_name) call note_box((node(array)%symbol))
    if (node(array)%kind /= e_member) return
    bytes = 0
    if (is_part_of_variable(node(array)%child)) bytes = variable_bytes(node(array)%symbol)
    call note_object(object_of(node(array)%child), bytes)
    call note_descriptor()
  end subroutine write_box_place

  recursive function is_part_of_variable(n) result(answer)     ! whose memory is there without any condition
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind == e_name) then
      if (object_number(node(n)%symbol) == 0) return
      answer = .not. object(node(n)%symbol)%is_box .and. existing_bytes(node(n)%symbol) > 0
    else if (node(n)%kind == e_member) then
      if (node(n)%symbol == 0) return
      if (is_box(node(n)%symbol) .or. is_sized_by_object(node(n)%symbol)) return
      answer = is_part_of_variable(node(n)%child)
    end if
  end function is_part_of_variable

  ! threadprivate: the data only have the first value, which each thread copies. Those that share memory are copied together
  subroutine write_own_copy(s)
    integer, intent(in) :: s
    call write_copy_of(s, n_own_copy)
  end subroutine write_own_copy

  subroutine write_first_copy(s)                     ! that of the first thread, for copyin
    integer, intent(in) :: s
    call write_copy_of(s, n_first_copy)
  end subroutine write_first_copy

  subroutine write_copy_of(s, procedure_name)
    integer, intent(in) :: s, procedure_name
    integer(int64) :: bytes
    if (has_one_thread) then
      call add(o_address, t_none, int(object(s)%place), object(s)%offset)
      return
    end if
    bytes = variable_bytes(s)
    if (storage(s)%group > 0) bytes = group(storage(s)%group)%behind - group(storage(s)%group)%first
    call add(o_constant, t_i64, 0, bytes)
    call add(o_address, t_none, int(object(s)%place), 0_int64)
    call add(o_call, t_i64, procedure_name, 2_int64)
    call convert(t_i64, t_u64)
    if (storage(s)%group > 0) call add_offset(object(s)%offset)
  end subroutine write_copy_of

  recursive subroutine write_pointed_home(s)         ! pointer (p, a): the address stands in p
    integer, intent(in) :: s
    integer :: p, name
    if (symbol(s)%is_procedure) then                 ! the bridge to what loc gave
      call write_frame_place(object(s)%unit, object(s)%place)
      if (is_linked) then
        p = interface_or(s)
        if (.not. is_procedure_kind(p)) p = 0
        call note_pointer(p, name)
        call add(o_procedure_address, t_none, name, 0_int64)
        call add_plain(o_store, t_u64)
        call write_frame_place(object(s)%unit, object(s)%place)
        call add_offset(8_int64)
      end if                                         ! otherwise the address is that of the procedure itself
      call write_home(symbol(s)%address)
      call add_plain(o_load, t_u64)
      call add_plain(o_store, t_u64)
      call write_frame_place(object(s)%unit, object(s)%place)
    else if (object(s)%is_box) then
      call write_frame_place(object(s)%unit, object(s)%place)
      call write_home(symbol(s)%address)
      call add_plain(o_load, t_u64)
      call add_plain(o_store, t_u64)
      call write_frame_place(object(s)%unit, object(s)%place)
    else
      call write_home(symbol(s)%address)
      call add_plain(o_load, t_u64)
    end if
  end subroutine write_pointed_home

  recursive subroutine write_component_address(n)    ! of what stands at the component: the object, or its box
    integer, intent(in) :: n
    call write_address(node(n)%child)
    call add_offset(symbol(node(n)%symbol)%place)
    if (is_box(node(n)%symbol)) call note_descriptor()
  end subroutine write_component_address

  recursive subroutine write_box_address(n)          ! of a name or component that is a box
    integer, intent(in) :: n
    if (node(n)%kind == e_name) then
      call write_home(node(n)%symbol)
    else if (node(n)%kind == e_member) then
      call write_component_address(n)
    else if (node(n)%kind == e_images .or. node(n)%kind == e_parentheses) then
      call write_box_address(node(n)%child)
    else
      call reject(node(n)%token, 'not supported here')
    end if
  end subroutine write_box_address

  ! Of a variable, constant or part of one. In a loop over elements that of the present element. A value gets a place
  recursive subroutine write_address(n)
    integer, intent(in) :: n
    integer :: name
    if (is_prepared(n)) then
      select case (prepared_kind(n))
      case (p_value)
        call add(o_local, t_none, 0, prepared_place(n))
      case (p_address, p_text)
        call load_local(prepared_place(n), t_u64)
      case default
        call write_present_element(n)
      end select
      return
    end if
    select case (node(n)%kind)
    case (e_name)
      if (is_constant(n) .or. is_procedure_value(n)) then
        call write_reference(n)
        return
      end if
      call write_home(node(n)%symbol)
      if (object(node(n)%symbol)%is_box) then
        call load_box_field(d_address, t_u64)
        call note_object(object_of(n), used_bytes(node(n)%symbol))
      end if
    case (e_member)
      if (node(n)%symbol == 0) then
        name = token(node(node(node(n)%child)%next)%token)%value
        if ((name /= n_re .and. name /= n_im) .or. .not. is_designator(node(n)%child)) then
          call write_reference(n)
          return
        end if
        call write_address(node(n)%child)
        if (name == n_im) call add_offset(bytes_of(node(n)%type))
        return
      end if
      call write_component_address(n)
      if (is_box(node(n)%symbol)) then
        call load_box_field(d_address, t_u64)
        call note_object(object_of(n), used_bytes(node(n)%symbol))
      end if
    case (e_element)
      call write_element(node(n)%child, node(node(n)%child)%next)
    case (e_substring)
      call write_text_address(n)
    case (e_images)
      call write_address(node(n)%child)
    case default
      call write_reference(n)
    end select
  end subroutine write_address

  subroutine add_offset(bytes)                       ! to an address
    integer(int64), intent(in) :: bytes
    if (bytes /= 0) call add_number(o_add, t_u64, bytes)
  end subroutine add_offset

  subroutine load_box_field(field, type)             ! the address of the box stands on the stack
    integer, intent(in) :: field, type
    call note_descriptor()
    call add_offset(int(field, int64))
    call add_plain(o_load, type)
  end subroutine load_box_field

  function is_designator(n) result(answer)           ! something with an address of its own
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    select case (node(n)%kind)
    case (e_name)
      answer = .not. is_constant(n) .and. .not. is_procedure_value(n)
      if (symbol(node(n)%symbol)%kind == s_constant .and. symbol(node(n)%symbol)%token == 0) &
        answer = is_kind_list((node(n)%symbol))
    case (e_member)
      answer = node(n)%symbol > 0
      if (.not. answer) answer = is_part_address(n)
    case (e_element, e_part, e_images)
      answer = .true.
    case (e_substring)
      answer = node(node(n)%child)%kind /= e_literal
    end select
  end function is_designator

  function is_part_address(n) result(answer)         ! z%re of a variable
    integer, intent(in) :: n
    logical :: answer
    integer :: name
    name = token(node(node(node(n)%child)%next)%token)%value
    answer = name == n_re .or. name == n_im
    if (answer) answer = node(node(n)%child)%kind == e_name .or. node(node(n)%child)%kind == e_element .or. &
                         node(node(n)%child)%kind == e_part .or. node(node(n)%child)%kind == e_member
  end function is_part_address

  function known_distance(s) result(bytes)           ! of the elements in the first dimension of an array without gaps, -1: not known
    integer, intent(in) :: s
    integer(int64) :: bytes
    bytes = -1
    if (.not. symbol(s)%is_allocatable .and. .not. symbol(s)%is_contiguous .and. symbol(s)%shape /= a_explicit) return
    if (symbol(s)%is_pointer .and. .not. symbol(s)%is_contiguous) return
    if (types(symbol(s)%type)%is_class) return
    bytes = bytes_of(symbol(s)%type)
  end function known_distance

  ! ------ Arrays: bounds and distances of the elements

  ! A field of dimension k. box: place of the address of its box, if the array has one
  subroutine write_array_field(array, box, k, field)
    integer, intent(in) :: array, k, field
    integer(int64), intent(in) :: box
    integer(int64) :: lower, extent, bytes
    integer :: i, s
    s = node(array)%symbol
    extent = -1
    if (box < 0) then
      call find_bounds_of(s, k, lower, extent)
    else if (node(array)%kind == e_name .and. symbol(s)%shape == a_explicit) then
      call find_bounds_of(s, k, lower, extent)       ! a(3, n) has a box, but this dimension is known
    end if
    if (box < 0 .or. extent >= 0 .and. (field == d_lower .or. field == d_extent)) then
      if (field == d_lower) then
        call add(o_constant, t_i64, 0, lower)
      else if (field == d_extent) then
        call add(o_constant, t_i64, 0, extent)
      else
        bytes = bytes_of(symbol(s)%type)
        do i = 1, k - 1
          call find_bounds_of(s, i, lower, extent)
          bytes = bytes*extent
        end do
        call add(o_constant, t_i64, 0, bytes)
      end if
    else if (field == d_lower .and. has_own_bounds(array)) then
      if (object(s)%lower < 0) then                  ! lower_is_one, too
        call add(o_constant, t_i64, 0, 1_int64)
      else
        call write_frame_place(object(s)%unit, object(s)%lower + 8*(k - 1))
        call add_plain(o_load, t_i64)
      end if
    else if (field == d_stride .and. k == 1 .and. known_distance(s) >= 0) then
      call add(o_constant, t_i64, 0, known_distance(s))
    else
      call write_box_place(array, box)
      call load_box_field(dimension_place(k, field), t_i64)
      if (field == d_stride .and. k > 1) call add_plain(o_distant, t_none)
    end if
  end subroutine write_array_field

  function has_own_bounds(array) result(answer)      ! an assumed-shape array has the first indices of its declaration
    integer, intent(in) :: array
    logical :: answer
    integer :: s
    answer = .false.
    if (node(array)%kind /= e_name) return
    s = node(array)%symbol
    answer = symbol(s)%argument > 0 .and. symbol(s)%shape == a_assumed .and. .not. symbol(s)%is_allocatable .and. &
             .not. symbol(s)%is_pointer
    if (object(s)%lower == lower_is_one) answer = .true.
  end function has_own_bounds

  recursive subroutine open_array(array, box)        ! box: place of the address of its box, -1 if it has none
    integer, intent(in) :: array
    integer(int64), intent(out) :: box
    box = -1
    if (.not. has_box(array)) return
    call open_address(box)
    call write_box_address(array)
    call add_plain(o_store, t_u64)
  end subroutine open_array

  function has_box(array) result(answer)
    integer, intent(in) :: array
    logical :: answer
    integer :: a
    a = array
    do while (node(a)%kind == e_images .or. node(a)%kind == e_parentheses)
      a = node(a)%child
    end do
    answer = .false.
    if (node(a)%kind == e_name) answer = object(node(a)%symbol)%is_box .and. .not. is_short_box(node(a)%symbol)
    if (node(a)%kind == e_member .and. node(a)%symbol > 0) answer = is_box(node(a)%symbol) .and. .not. is_short_box(node(a)%symbol)
  end function has_box

  recursive subroutine write_array_start(array, box) ! the address of the first element
    integer, intent(in) :: array
    integer(int64), intent(in) :: box
    if (box >= 0) then
      call write_box_place(array, box)
      call load_box_field(d_address, t_u64)
      call note_object(object_of(array), 0_int64)
    else if (node(array)%kind == e_name) then
      call write_home(node(array)%symbol)
    else
      call write_component_address(array)
    end if
  end subroutine write_array_start

  recursive subroutine write_element(array, first)   ! its address, for indices that are single numbers
    integer, intent(in) :: array, first
    integer(int64) :: box
    call open_array(array, box)
    call write_array_start(array, box)
    call add_indices(array, box, first)
  end subroutine write_element

  recursive subroutine add_indices(array, box, first)            ! to the address of the first element
    integer, intent(in) :: array, first
    integer(int64), intent(in) :: box
    integer(int64) :: value, lower, extent, bytes, fixed, place
    integer :: i, k
    logical :: is_known
    fixed = 0
    bytes = bytes_of(node(array)%type)
    i = first
    k = 0
    do while (i > 0)
      k = k + 1
      call find_value(i, value, is_known)
      place = -1
      if (checks_bounds) call check_index(array, box, k, i, place)
      if (box < 0) then
        call find_bounds_of(node(array)%symbol, k, lower, extent)
        if (is_known) then
          fixed = fixed + (value - lower)*bytes
        else
          fixed = fixed - lower*bytes
          call write_index(i, place)
          if (bytes /= 1) call add_number(o_multiply, t_i64, bytes)
          call convert(t_i64, t_u64)
          call add_plain(o_add, t_u64)
        end if
        bytes = bytes*extent
      else
        call write_index(i, place)
        call write_array_field(array, box, k, d_lower)
        call add_plain(o_subtract, t_i64)
        call write_array_field(array, box, k, d_stride)
        call add_plain(o_multiply, t_i64)
        call convert(t_i64, t_u64)
        call add_plain(o_add, t_u64)
      end if
      i = node(i)%next
    end do
    call add_offset(fixed)
  end subroutine add_indices

  recursive subroutine write_index(i, place)         ! i64. place: where it stands, -1: nowhere
    integer, intent(in) :: i
    integer(int64), intent(in) :: place
    if (place >= 0) call load_local(place, t_i64)
    if (place < 0) call write_as(i, t_i64)
  end subroutine write_index

  ! ------ Checks of the running program

  ! place: where the index then stands, -1 if it needs no check
  recursive subroutine check_index(array, box, k, i, place)
    integer, intent(in) :: array, k, i
    integer(int64), intent(in) :: box
    integer(int64), intent(out) :: place
    integer(int64) :: value, lower, extent
    logical :: is_known
    place = -1
    if (.not. is_checked_for(node(i)%token, rule_bounds)) return
    if (box < 0) then
      call find_value(i, value, is_known)
      call find_bounds_of(node(array)%symbol, k, lower, extent)
      if (is_known .and. value >= lower .and. value < lower + extent) return
    end if
    call open_address(place)
    call write_as(i, t_i64)
    call add_plain(o_store, t_i64)
    call check_saved_index(array, box, k, place, node(i)%token)
  end subroutine check_index

  recursive subroutine check_saved_index(array, box, k, place, t)
    integer, intent(in) :: array, k, t
    integer(int64), intent(in) :: box, place
    integer :: s
    logical :: has_end
    s = node(array)%symbol
    has_end = .not. (symbol(s)%shape == a_assumed_size .and. k == symbol(s)%rank)
    call load_local(place, t_i64)
    call write_array_field(array, box, k, d_lower)
    if (has_end) then                                ! one comparison for both ends
      call add_plain(o_subtract, t_i64)
      call convert(t_i64, t_u64)
      call write_array_field(array, box, k, d_extent)
      call convert(t_i64, t_u64)
      call add_plain(o_greater_equal, t_u64)
    else
      call add_plain(o_less, t_i64)
    end if
    call open_block(o_if)
    call open_report(t)
    call add_report('Index ''')
    call add_marked_number(1)
    call add_report(''' of dimension ')
    call add_report(achar(48 + mod(k, 10)))
    call add_report(' of array ''')
    call add_designator(array)
    call add_report(''' ')
    call add_marked_number(4)
    call close_report()
    if (has_end) call write_last_index(array, box, k)
    if (.not. has_end) call add(o_constant, t_i64, 0, 0_int64)
    call write_array_field(array, box, k, d_lower)
    call load_local(place, t_i64)
    call stop_with_report()
    call close_block()
  end subroutine check_saved_index

  ! first : last : step, if it is not empty. A part that is not given needs no check
  recursive subroutine check_range(array, from, k, section, first, extent, step)
    integer, intent(in) :: array, k, section
    integer(int64), intent(in) :: from, first, extent, step
    integer(int64) :: last
    if (.not. is_checked_for(node(array)%token, rule_bounds)) return
    call load_local(extent, t_i64)
    call add_number(o_greater, t_i64, 0_int64)
    call open_block(o_if)
    if (node(part(section, 1))%kind /= e_empty) call check_saved_index(array, from, k, first, node(array)%token)
    if (node(part(section, 2))%kind /= e_empty) then
      call open_address(last)
      call load_local(extent, t_i64)
      call add_number(o_subtract, t_i64, 1_int64)
      call load_local(step, t_i64)
      call add_plain(o_multiply, t_i64)
      call load_local(first, t_i64)
      call add_plain(o_add, t_i64)
      call add_plain(o_store, t_i64)
      call check_saved_index(array, from, k, last, node(array)%token)
    end if
    call close_block()
  end subroutine check_range

  recursive subroutine check_substring(n)
    integer, intent(in) :: n
    integer(int64) :: place(3), value, last_value
    integer :: i, bound, text
    logical :: is_known, is_last_known
    if (.not. is_checked_for(node(n)%token, rule_bounds)) return
    text = node(n)%child
    call find_value(part(node(text)%next, 1), value, is_known)
    if (node(part(node(text)%next, 1))%kind == e_empty) then
      value = 1
      is_known = .true.
    end if
    call find_value(part(node(text)%next, 2), last_value, is_last_known)
    if (node(part(node(text)%next, 2))%kind == e_empty) then
      if (is_known .and. value >= 1) return
    else if (is_known .and. is_last_known) then
      if (value > last_value .or. (value >= 1 .and. last_value <= types(node(text)%type)%length)) return
    end if
    do i = 1, 3
      call open_address(place(i))
      bound = 0
      if (i < 3) bound = part(node(text)%next, i)
      if (bound > 0) then
        if (node(bound)%kind == e_empty) bound = 0
      end if
      if (bound > 0) call write_as(bound, t_i64)
      if (bound == 0 .and. i == 1) call add(o_constant, t_i64, 0, 1_int64)
      if (bound == 0 .and. i > 1) call write_character_count(text)
      if (bound == 0 .and. i > 1) call convert(t_i32, t_i64)
      call add_plain(o_store, t_i64)
    end do
    call load_local(place(1), t_i64)
    call load_local(place(2), t_i64)
    call add_plain(o_less_equal, t_i64)
    call open_block(o_if)
    call load_local(place(1), t_i64)
    call add_number(o_less, t_i64, 1_int64)
    call open_block(o_if)
    call open_report(node(n)%token)
    call add_report('Substring out of bounds: lower bound (')
    call add_marked_number(1)
    call add_report(') of ''')
    call add_designator(text)
    call add_report(''' is less than one')
    call stop_with_numbers(place(1), place(3))
    call close_block()
    call load_local(place(2), t_i64)
    call load_local(place(3), t_i64)
    call add_plain(o_greater, t_i64)
    call open_block(o_if)
    call open_report(node(n)%token)
    call add_report('Substring out of bounds: upper bound (')
    call add_marked_number(1)
    call add_report(') of ''')
    call add_designator(text)
    call add_report(''' exceeds string length (')
    call add_marked_number(2)
    call add_report(')')
    call stop_with_numbers(place(2), place(3))
    call close_block()
    call close_block()
  end subroutine check_substring

  recursive subroutine check_arguments(n, slot)      ! of an intrinsic function whose result is an array
    integer, intent(in) :: n
    integer, intent(in) :: slot(:)
    integer(int64) :: dim
    integer :: k, number
    logical :: is_known
    if (.not. is_checked_for(node(n)%token, rule_bounds)) return
    number = intrinsic(node(n)%symbol)%rule
    select case (number)
    case (i_matmul)
      call check_extent(slot(2), 1, slot(1), node(slot(1))%rank, 'argument B', n)
    case (i_pack)
      do k = 1, node(slot(1))%rank
        call check_extent(slot(2), k, slot(1), k, 'MASK argument', n)
      end do
    case (i_unpack)
      do k = 1, node(slot(2))%rank
        call check_extent(slot(3), k, slot(2), k, 'FIELD', n)
      end do
    case (i_cshift, i_eoshift)
      dim = 1
      is_known = .true.
      k = slot(3)
      if (number == i_eoshift) k = slot(4)
      if (k > 0) call find_value(k, dim, is_known)
      if (.not. is_known) return
      do k = 1, node(slot(1))%rank - 1
        if (k < dim) call check_extent(slot(2), k, slot(1), k, 'SHIFT argument', n)
        if (k >= dim) call check_extent(slot(2), k, slot(1), k + 1, 'SHIFT argument', n)
        if (number /= i_eoshift .or. slot(3) == 0) cycle
        if (k < dim) call check_extent(slot(3), k, slot(1), k, 'BOUNDARY argument', n)
        if (k >= dim) call check_extent(slot(3), k, slot(1), k + 1, 'BOUNDARY argument', n)
      end do
    end select
  end subroutine check_arguments

  recursive subroutine check_extent(a, i, b, k, argument, n)     ! dimension i of a has to be as long as dimension k of b
    integer, intent(in) :: a, i, b, k, n
    character(len=*), intent(in) :: argument
    integer(int64) :: found, wanted
    integer :: c, word
    if (a == 0) return
    if (node(a)%rank == 0) return
    if (may_be_missing(a)) return
    call prepare(a)
    call prepare(b)
    call open_address(found)
    call write_extent(a, i)
    call add_plain(o_store, t_i64)
    call open_address(wanted)
    call write_extent(b, k)
    call add_plain(o_store, t_i64)
    call load_local(found, t_i64)
    call load_local(wanted, t_i64)
    call add_plain(o_not_equal, t_i64)
    call open_block(o_if)
    call open_report(node(n)%token)
    call add_report('Incorrect extent in ')
    call add_report(argument)
    if (argument == 'argument B') call add_report(' in ')
    if (argument /= 'argument B') call add_report(' of ')
    word = token(node(node(n)%child)%token)%value
    do c = spelling%first(word), spelling%first(word + 1) - 1
      call add_report(achar(ichar(spelling%text%c(c)) - 32))
    end do
    call add_report(' intrinsic in dimension ')
    call add_report(achar(48 + mod(i, 10)))
    call add_report(': is ')
    call add_marked_number(1)
    call add_report(', should be ')
    call add_marked_number(2)
    call stop_with_numbers(found, wanted)
    call close_block()
  end subroutine check_extent

  ! The length that a text argument has got: long enough, or the same if it is an array with a box or a pointer
  recursive subroutine check_argument_length(s, given, wanted)
    integer, intent(in) :: s
    integer(int64), intent(in) :: given, wanted      ! places, i64
    logical :: is_exact
    is_exact = symbol(s)%shape == a_assumed .or. symbol(s)%is_pointer .or. symbol(s)%is_allocatable
    call load_local(given, t_i64)
    call load_local(wanted, t_i64)
    if (is_exact) call add_plain(o_not_equal, t_i64)
    if (.not. is_exact) call add_plain(o_less, t_i64)
    call open_block(o_if)
    call open_report(symbol(s)%token)
    call add_report('Actual string length ')
    if (is_exact) call add_report('does not match the declared one')
    if (.not. is_exact) call add_report('is shorter than the declared one')
    call add_report(' for dummy argument ''')
    call add_name(symbol(s)%name)
    call add_report(''' (')
    call add_marked_number(1)
    call add_report('/')
    call add_marked_number(2)
    call add_report(')')
    call stop_with_numbers(given, wanted)
    call close_block()
  end subroutine check_argument_length

  recursive subroutine check_item_length(a, length)  ! of a text in an array constructor
    integer, intent(in) :: a
    integer(int64), intent(in) :: length
    integer(int64) :: first, this
    if (node(a)%rank == 0) call fix_text(a)
    call open_address(this)
    call write_length(a)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    call open_address(first)
    call write_known_length(length)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    call check_lengths(first, this, node(a)%token, 'Different CHARACTER lengths (', ') in array constructor')
  end subroutine check_item_length

  recursive subroutine check_choice(a, b)            ! two texts of merge
    integer, intent(in) :: a, b
    integer(int64) :: first, second
    if (.not. is_checked_for(node(a)%token, rule_bounds)) return
    call open_address(first)
    call write_length(a)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    call open_address(second)
    call write_length(b)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    call check_lengths(first, second, node(a)%token, 'Unequal character lengths (', ') in MERGE intrinsic')
  end subroutine check_choice

  subroutine check_lengths(wanted, found, t, before, behind)     ! places of two i64
    integer(int64), intent(in) :: wanted, found
    integer, intent(in) :: t
    character(len=*), intent(in) :: before, behind
    call load_local(wanted, t_i64)
    call load_local(found, t_i64)
    call add_plain(o_not_equal, t_i64)
    call open_block(o_if)
    call open_report(t)
    call add_report(before)
    call add_marked_number(1)
    call add_report('/')
    call add_marked_number(2)
    call add_report(behind)
    call stop_with_numbers(wanted, found)
    call close_block()
  end subroutine check_lengths

  recursive subroutine check_actual(a)               ! a pointer or an allocatable object for an argument that needs its value
    integer, intent(in) :: a
    call write_argument_presence(a, 0)
    call add_number(o_equal, t_i32, 0_int64)
    call open_block(o_if)
    call open_report(node(a)%token)
    if (is_procedure_value(a)) then
      call add_report('Proc-pointer actual argument ''')
    else if (symbol(node(a)%symbol)%is_pointer) then
      call add_report('Pointer actual argument ''')
    else
      call add_report('Allocatable actual argument ''')
    end if
    call add_designator(a)
    if (symbol(node(a)%symbol)%is_allocatable) call add_report(''' is not allocated')
    if (.not. symbol(node(a)%symbol)%is_allocatable) call add_report(''' is not associated')
    call stop_without_numbers()
    call close_block()
  end subroutine check_actual

  recursive subroutine check_target_array(a)
    integer, intent(in) :: a
    if (.not. symbol(node(a)%symbol)%is_allocatable) return
    call write_memory_presence(a)
    call add_number(o_equal, t_i32, 0_int64)
    call open_block(o_if)
    call open_report(node(a)%token)
    call add_report('Assignment of scalar to unallocated array')
    call stop_without_numbers()
    call close_block()
  end subroutine check_target_array

  ! ALLOCATE (a(n), source = b): b has the shape and the length of a. Places of the extents and of the bytes of an element
  recursive subroutine check_source(a, b, extents, length)
    integer, intent(in) :: a, b
    integer(int64), intent(in) :: extents, length
    integer(int64) :: found, wanted
    integer :: k
    if (.not. is_checked_for(node(a)%token, rule_bounds)) return
    call open_address(found)
    if (node(b)%rank > 0 .and. node(b)%rank == node(a)%rank) then
      do k = 1, node(a)%rank
        call add(o_local, t_none, 0, found)
        call write_extent(b, k)
        call add_plain(o_store, t_i64)
        call load_local(extents + 8*(k - 1), t_i64)
        call load_local(found, t_i64)
        call add_plain(o_not_equal, t_i64)
        call open_block(o_if)
        call open_report(node(a)%token)
        call add_report('Array bound mismatch for dimension ')
        if (k > 9) call add_report('1')
        call add_report(achar(ichar('0') + mod(k, 10)))
        call add_report(' of array ''')
        call add_designator(a)
        call add_report(''' (')
        call add_marked_number(1)
        call add_report('/')
        call add_marked_number(2)
        call add_report(')')
        call stop_with_numbers(extents + 8*(k - 1), found)
        call close_block()
      end do
    end if
    if (types(node(a)%type)%base /= b_character .or. types(node(b)%type)%base /= b_character) return
    if (types(node(a)%type)%length < 0 .and. symbol(node(a)%symbol)%length == 0) return      ! the one of b
    call open_address(wanted)
    call load_local(length, t_i64)
    call add(o_constant, t_i64, 0, int(types(node(a)%type)%kind, int64))
    call add_plain(o_divide, t_i64)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, found)
    call write_length(b)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    call check_lengths(wanted, found, node(a)%token, 'Unequal character lengths (', &
                       ') in ALLOCATE with SOURCE= or MOLD=')
  end subroutine check_source

  ! All arrays in the prepared value n have the shape of the loops over the elements of the variable a, 0: of n itself
  recursive subroutine check_shapes(n, a, nest)
    integer, intent(in) :: n, a
    type(nest_record), intent(in) :: nest
    integer :: child, k
    integer(int64) :: extent
    if (n == 0) return
    if (node(n)%rank /= nest%rank) return
    if (.not. is_checked_for(node(n)%token, rule_bounds)) return
    if (.not. is_prepared(n)) then
      child = node(n)%child
      if (node(n)%kind == e_intrinsic .or. node(n)%kind == e_call) child = node(child)%next
      do while (child > 0)
        if (node(child)%kind == e_named) call check_shapes(node(child)%child, a, nest)
        if (node(child)%kind /= e_named) call check_shapes(child, a, nest)
        child = node(child)%next
      end do
      return
    end if
    if (may_be_missing(n)) then
      call write_argument_presence(n, 0)
      call open_block(o_if)
    end if
    do k = 1, nest%rank
      call open_address(extent)
      call write_extent(n, k)
      call add_plain(o_store, t_i64)
      call load_local(extent, t_i64)
      call load_local(nest%extent + 8*(k - 1), t_i64)
      call add_plain(o_not_equal, t_i64)
      call open_block(o_if)
      call open_report(node(n)%token)
      call add_report('Array bound mismatch for dimension ')
      call add_report(achar(48 + mod(k, 10)))
      call add_report(' of array ''')
      if (a > 0) call add_designator(a)
      if (a == 0) call add_designator(n)
      call add_report(''' (')
      call add_marked_number(1)
      call add_report('/')
      call add_marked_number(2)
      call add_report(')')
      call stop_with_numbers(nest%extent + 8*(k - 1), extent)
      call close_block()
    end do
    if (may_be_missing(n)) call close_block()
  end subroutine check_shapes

  ! ------ Boxes

  recursive subroutine write_element_bytes(n)            ! i64
    integer, intent(in) :: n
    integer(int64) :: bytes
    integer :: s
    bytes = bytes_of(node(n)%type)
    if (types(node(n)%type)%base == b_character) then
      if (bytes >= 0) then
        call add(o_constant, t_i64, 0, bytes)
      else
        call write_length(n)
        call convert(t_i32, t_i64)
      end if
    else if (types(node(n)%type)%is_class .or. types(node(n)%type)%base == b_any) then
      s = 0
      if (has_box(n)) s = 1
      if (s == 0) call write_source_box(n)
      if (s == 1) call write_box_address(n)
      call load_box_field(d_length, t_i64)
    else
      call add(o_constant, t_i64, 0, bytes)
    end if
  end subroutine write_element_bytes

  recursive subroutine write_source_box(n)           ! the box from which an element or part of a class array comes
    integer, intent(in) :: n
    integer(int64) :: box
    if (is_prepared(n)) then
      if (prepared_kind(n) == p_box) then
        call load_local(prepared_place(n), t_u64)
        return
      end if
    end if
    if (has_box(n)) then
      call write_box_address(n)
    else if (node(n)%kind == e_element .or. node(n)%kind == e_part .or. node(n)%kind == e_images .or. &
             node(n)%kind == e_parentheses) then
      call write_source_box(node(n)%child)
    else if (is_transfer(n) .and. node(n)%rank == 0) then
      call reserve_local(box_bytes(0, .true.), 8, box)
      call store_transferred_object(n, box)
      call add(o_local, t_none, 0, box)
    else if (node(n)%kind == e_intrinsic) then       ! the elements are those of the first argument
      call write_source_box(first_argument(n))
    else if (node(n)%kind == e_call .and. node(n)%rank >= 0) then
      call reserve_local(box_bytes(node(n)%rank, .true.), 8, box)
      call write_call(n, box)
      call add(o_local, t_none, 0, box)
    else
      call reject(node(n)%token, 'class not supported here')
    end if
  end subroutine write_source_box

  function is_transfer(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == e_intrinsic
    if (answer) answer = intrinsic(node(n)%symbol)%rule == i_transfer
  end function is_transfer

  recursive subroutine store_transferred_object(n, box)          ! transfer(a, m) has the type that m has when the program runs
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    integer(int64) :: address, count
    integer :: slot(12)
    call fill_intrinsic_slots(n, slot)
    call reserve_local(8_int64, 8, address)
    call reserve_local(8_int64, 8, count)
    call store_bytes_of(slot(1), address, count)
    call store_kind_of_box(box, 0, (node(n)%type))
    call open_field(box, d_length)
    call write_element_bytes(slot(2))
    call add_plain(o_store, t_i64)
    call open_field(box, dimension_place(1, 0))
    call write_table(slot(2))
    call add_plain(o_store, t_u64)
    call open_field(box, d_address)
    call load_local(box + d_length, t_i64)
    call take()
    call add_plain(o_store, t_u64)
    call copy_cut(box + d_address, box + d_length, address, count)
  end subroutine store_transferred_object

  subroutine find_binding(type, number, name)        ! of the procedure in the output, 0: deferred
    integer, intent(in) :: type, number
    integer, intent(out) :: name
    integer :: t, e, s
    name = 0
    t = type
    do while (t > 0)
      e = scope(symbol(t)%inner)%first
      do while (e > 0)
        s = entry(e)%symbol
        if (is_new_binding(t, s)) then
          if (binding_number(s) == number) then
            s = find_replacement(type, s)
            if (symbol(s)%is_deferred) return
            s = interface_of(s)
            if (s == 0) return
            name = int(symbol(s)%place)
            call note_call(s, 0)
            if (takes_addresses(s)) call request_entry(s, name)
            return
          end if
        end if
        e = entry(e)%next
      end do
      t = symbol(t)%parent
    end do
  end subroutine find_binding

  subroutine request_entry(s, name)                  ! those who call it through the table pass values
    integer, intent(in) :: s
    integer, intent(inout) :: name
    integer :: e, i
    e = scope(symbol(s)%inner)%first
    do i = 1, symbol(s)%arguments
      if (passing_of(entry(e)%symbol, .true.) /= passing_of(entry(e)%symbol, .false.)) then
        call name_of_text('.entry.', symbol(s)%name, s, name)
        call add_request(r_entry, s, name)
        return
      end if
      e = entry(e)%next
    end do
  end subroutine request_entry

  subroutine name_candidates(base, number, type, count)                ! what the entry can be for the types that this file knows
    integer, intent(in) :: base, number, type, count
    integer, parameter :: most = 4
    integer :: s, i, name, found, names(most)
    if (base <= 0 .or. is_library) return
    found = 0
    do s = 1, symbols_used
      if (symbol(s)%kind /= s_type .or. symbol(s)%is_abstract) cycle
      if (.not. is_extension(s, base)) cycle
      call find_binding(s, number, name)
      if (name == 0) cycle
      do i = 1, found
        if (names(i) == name) exit
      end do
      if (i <= found) cycle
      if (found == most) return                      ! too many comparisons
      found = found + 1
      names(found) = name
    end do
    do i = 1, found
      call add(o_candidate, type, names(i), int(count, int64))
    end do
  end subroutine name_candidates

  recursive subroutine write_table(n)                ! the address of the table of the type
    integer, intent(in) :: n
    integer :: name, rank, a
    if (.not. types(node(n)%type)%is_class) then
      a = node(n)%type
      if (is_hollerith(n)) call get_type(b_logical, 16, 0, 0, a)     ! 3habc is no text for select type, and has no other type
      call request_type(r_table, a, name)
      call add(o_address, t_none, name, 0_int64)
      return
    end if
    a = n
    do
      if (is_prepared(a)) then
        if (prepared_kind(a) == p_box) then
          call load_local(prepared_place(a), t_u64)
          call load_box_field(dimension_place(node(a)%rank + 1, 0), t_u64)
          return
        end if
      end if
      if (has_box(a)) exit
      select case (node(a)%kind)
      case (e_element, e_part, e_images, e_parentheses)
        a = node(a)%child
      case (e_intrinsic)
        if (is_transfer(a)) then
          a = part(a, 3)
          if (node(a)%kind == e_named) a = node(a)%child
        else
          a = first_argument(a)
        end if
        if (.not. types(node(a)%type)%is_class) then
          call write_table(a)
          return
        end if
      case (e_call)
        call write_source_box(a)
        call load_box_field(dimension_place(node(a)%rank + 1, 0), t_u64)
        return
      case default
        call reject(node(n)%token, 'class not supported here')
      end select
    end do
    rank = node(a)%rank
    if (node(a)%kind == e_name) rank = symbol(node(a)%symbol)%rank
    call write_box_address(a)
    if (rank < 0) then
      call write_box_address(a)
      call add_box_end()
      call add_plain(o_load, t_u64)
    else
      call load_box_field(dimension_place(rank + 1, 0), t_u64)
    end if
  end subroutine write_table

  subroutine add_box_end()                           ! to the address of a box below its address: the bytes for its rank, that it knows
    call load_box_field(d_rank, t_i8)
    call add_number(o_multiply, t_i32, int(box_bytes(1, .false.) - box_bytes(0, .false.), int64))
    call add_number(o_add, t_i32, int(box_bytes(0, .false.), int64))
    call convert(t_i32, t_u64)
    call add_plain(o_add, t_u64)
  end subroutine add_box_end

  ! Tables and procedures of a type have names that tell the type. They are written at the end
  recursive subroutine request_type(kind, type, name)
    integer, intent(in) :: kind, type
    integer, intent(out) :: name
    integer :: s, number
    if (without_final .and. (kind == r_free .or. kind == r_free_own)) then
      call request_type(r_free_quietly, type, name)
      return
    else if (without_final .and. kind == r_free_array) then
      call request_type(r_free_array_quietly, type, name)
      return
    end if
    s = types(type)%symbol
    if (s == 0) then                                 ! the name of a module for types of the language: base and kind
      s = 1
      number = 100*types(type)%base + types(type)%kind
      if (is_unsigned(type)) number = number + 50
    else
      number = s
    end if
    select case (kind)
    case (r_table)
      call name_helper('.table.', type, s, number, name)
    case (r_copy)
      call name_helper('.copy.', type, s, number, name)
    case (r_free)
      call name_helper('.free.', type, s, number, name)
    case (r_free_quietly)
      call name_helper('.freequietly.', type, s, number, name)
    case (r_free_array_quietly)
      call name_helper('.freearrayquietly.', type, s, number, name)
    case (r_free_parts)
      call name_helper('.freeparts.', type, s, number, name)
    case (r_free_array)
      call name_helper('.freearray.', type, s, number, name)
    case (r_free_own)
      call name_helper('.freeown.', type, s, number, name)
    case (r_start)
      call name_helper('.start.', type, s, number, name)
    case (r_assign_new)
      call name_helper('.assignnew.', type, s, number, name)
    case (r_assign)
      call name_helper('.assign.', type, s, number, name)
    case default
      call name_helper('.new.', type, s, number, name)
    end select
    call add_request(kind, type, name)
  end subroutine request_type

  subroutine name_helper(prefix, type, s, number, name)
    character(len=*), intent(in) :: prefix
    integer, intent(in) :: type, s, number
    integer, intent(out) :: name
    if (makes_objects) then
      if (is_same_everywhere(type)) then
        call name_of_type(prefix, type, number, name)
        return
      end if
    end if
    call name_of_text(prefix, symbol(s)%name, number, name)
  end subroutine name_helper

  subroutine add_request(kind, subject, name)
    integer, intent(in) :: kind, subject, name
    integer :: i
    do i = requests, 1, -1
      if (request(i)%name == name) return
    end do
    if (requests == request_limit) call reject(node(1)%token, 'too many types')
    requests = requests + 1
    request(requests)%kind = kind
    request(requests)%subject = subject
    request(requests)%name = name
  end subroutine add_request

  ! ------ New boxes in local memory

  subroutine open_field(box, field)                  ! the caller writes the value and stores it
    integer(int64), intent(in) :: box
    integer, intent(in) :: field
    call add(o_local, t_none, 0, box + field)
  end subroutine open_field

  subroutine store_field(box, field, value)          ! i64
    integer(int64), intent(in) :: box, value
    integer, intent(in) :: field
    call set_local(box + field, t_i64, value)
  end subroutine store_field

  subroutine store_kind_of_box(box, rank, t)         ! version, rank and the type for C, 0: not known
    integer(int64), intent(in) :: box
    integer, intent(in) :: rank, t
    call store_field(box, d_version, ishft(int(type_for_c(t), int64), 48) + ishft(int(rank, int64), 32) + 1)
  end subroutine store_kind_of_box

  ! place: of the address of a box. For a short one, which is only an address, that of a new box, with the old address behind it
  subroutine widen_box(s, place)
    integer, intent(in) :: s
    integer(int64), intent(inout) :: place
    integer(int64) :: box, new
    if (.not. is_short_box(s)) return
    call reserve_local(40_int64, 8, box)
    if (symbol(s)%is_optional) then
      call open_address(new)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_store, t_u64)
      call begin_present((symbol(s)%is_optional), place)
    end if
    call copy_local(box + short_place, place, t_u64)
    call add(o_local, t_none, 0, box)
    call load_local(place, t_u64)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    call copy_local(box + short_before, box, t_u64)
    call store_field(box, d_length, bytes_of(symbol(s)%type))
    call store_kind_of_box(box, 0, (symbol(s)%type))
    if (symbol(s)%is_optional) then
      call add(o_local, t_none, 0, new)
    else
      call open_address(new)
    end if
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    if (symbol(s)%is_optional) call close_block()
    place = new
  end subroutine widen_box

  subroutine begin_present(is_optional, place)       ! an absent argument has the address 0 and stays absent
    logical, intent(in) :: is_optional
    integer(int64), intent(in) :: place
    if (.not. is_optional) return
    call load_local(place, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
  end subroutine begin_present

  subroutine narrow_box(s, place)                    ! the component gets the address that the box now has
    integer, intent(in) :: s
    integer(int64), intent(in) :: place
    if (.not. is_short_box(s)) return
    call begin_present((symbol(s)%is_optional), place)
    call load_local(place, t_u64)
    call load_box_field(short_place, t_u64)
    call load_local(place, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    if (symbol(s)%is_optional) call close_block()
  end subroutine narrow_box

  subroutine narrow_changed_box(place)               ! the procedure can also have changed the component itself
    integer(int64), intent(in) :: place
    call begin_present(.true., place)
    call load_local(place, t_u64)
    call load_box_field(d_address, t_u64)
    call load_local(place, t_u64)
    call load_box_field(short_before, t_u64)
    call add_plain(o_not_equal, t_u64)
    call open_block(o_if)
    call load_local(place, t_u64)
    call load_box_field(short_place, t_u64)
    call load_local(place, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call close_block()
    call close_block()
  end subroutine narrow_changed_box

  ! The box at this place becomes a copy of that of the variable s
  subroutine copy_outer_box(s, place, bytes)
    integer, intent(in) :: s
    integer(int64), intent(in) :: place, bytes
    call add(o_local, t_none, 0, place)
    call write_home(s)
    if (is_short_box(s)) then
      call add_plain(o_load, t_u64)
      call add_plain(o_store, t_u64)
      call store_field(place, d_length, bytes_of(symbol(s)%type))
      call store_kind_of_box(place, 0, (symbol(s)%type))
    else
      call add(o_constant, t_u64, 0, bytes)
      call add_plain(o_copy_memory, t_none)
    end if
  end subroutine copy_outer_box

  function short_box_of(n) result(s)                 ! p or a%p that is only an address, 0: something else
    integer, intent(in) :: n
    integer :: s
    s = 0
    if (node(n)%kind == e_member .or. node(n)%kind == e_name) s = node(n)%symbol
    if (.not. is_short_box(s)) s = 0
  end function short_box_of

  recursive subroutine write_box(n, as_class)        ! the address of the box of any value. as_class: with the table of its type
    integer, intent(in) :: n
    logical, intent(in) :: as_class
    integer(int64) :: box
    logical :: has_table
    if (node(n)%kind == e_parentheses .and. node(n)%rank == 0) then      ! a function is called once
      if (node(inside(n))%kind == e_call .and. .not. is_prepared(n)) then
        call write_box(inside(n), as_class)
        return
      end if
    end if
    has_table = types(node(n)%type)%is_class .or. .not. as_class
    if (is_prepared(n) .and. has_table) then
      if (prepared_kind(n) == p_box) then
        call load_local(prepared_place(n), t_u64)
        return
      end if
    end if
    if (node(n)%kind == e_call .and. node(n)%rank == 0 .and. has_table .and. .not. is_prepared(n)) then
      if (result_form(interface_or(node(n)%symbol)) == f_box .and. types(node(n)%type)%base /= b_character) then
        call reserve_local(box_bytes(0, .true.), 8, box)
        call write_call(n, box)
        call add(o_local, t_none, 0, box)
        return
      end if
    end if
    if (has_box(n) .and. has_table .and. .not. is_prepared(n)) then
      if (.not. (has_own_box_rank(n))) then
        call write_box_address(n)
        return
      end if
    end if
    if (node(n)%rank < 0) then                       ! an array whose rank only its box knows
      call reserve_local(box_bytes(15, .true.), 8, box)
      call add(o_local, t_none, 0, box)
      call write_box_address(n)
      call add(o_constant, t_u64, 0, 0_int64)
      call write_box_address(n)
      call add_box_end()
      call add_plain(o_copy_memory, t_none)
      call add(o_local, t_none, 0, box)
      call add(o_local, t_none, 0, box)
      call add_box_end()
      call write_table(n)
      call add_plain(o_store, t_u64)
    else
      call reserve_local(box_bytes(node(n)%rank, .true.), 8, box)
      call write_new_box(n, box, as_class)
    end if
    call add(o_local, t_none, 0, box)
  end subroutine write_box

  function has_own_box_rank(n) result(answer)        ! a%b with an array a: the box of b is not that of all b
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind == e_member) answer = node(node(n)%child)%rank > 0
  end function has_own_box_rank

  recursive subroutine write_new_box(n, box, as_class)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    logical, intent(in) :: as_class
    if (node(n)%rank == 0) then
      call store_scalar_box(n, box, as_class)
      return
    else if (is_designator(n) .and. .not. has_vector(n)) then
      call fill_box(n, box)
    else
      call store_temporary(n, box)
      if (temporary_is_own) call end_parts_later(n, box)
    end if
    if (as_class .or. types(node(n)%type)%is_class) then
      call open_field(box, dimension_place(node(n)%rank + 1, 0))
      call write_table(n)
      call add_plain(o_store, t_u64)
    end if
  end subroutine write_new_box

  recursive subroutine store_scalar_box(n, box, as_class)        ! also of the present element of an array
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    logical, intent(in) :: as_class
    integer :: before
    if (is_transfer(n) .and. types(node(n)%type)%is_class) then
      call store_transferred_object(n, box)
      return
    end if
    before = prepared_count
    call fix_text(n)
    call open_field(box, d_address)
    call write_reference(n)
    call add_plain(o_store, t_u64)
    call open_field(box, d_length)
    call write_element_bytes(n)
    call add_plain(o_store, t_i64)
    call store_kind_of_box(box, 0, (node(n)%type))
    if (as_class .or. types(node(n)%type)%is_class) then
      call open_field(box, dimension_place(1, 0))
      call write_table(n)
      call add_plain(o_store, t_u64)
    end if
    call forget(before)
  end subroutine store_scalar_box

  function is_sized_by_object(s) result(answer)      ! a component whose size a len parameter gives. See is_automatic
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%kind == s_component .and. symbol(s)%is_optional
  end function is_sized_by_object

  function is_scattered(n) result(answer)            ! a%b(2) with an array a where each a has its own memory for b
    integer, intent(in) :: n
    logical :: answer
    integer :: a
    answer = .false.
    a = n
    do while (.not. answer .and. (node(a)%kind == e_part .or. node(a)%kind == e_member .or. node(a)%kind == e_substring .or. &
                                  node(a)%kind == e_element))
      if (node(a)%kind == e_member .and. node(a)%symbol > 0) then
        if (node(node(a)%child)%rank > 0) answer = is_sized_by_object(node(a)%symbol)
      end if
      a = node(a)%child
    end do
  end function is_scattered

  function is_behind_vector(n) result(answer)        ! a([3, 1, 2])%b: a component or element of what the vector gives
    integer, intent(in) :: n
    logical :: answer
    integer :: i
    answer = has_vector(n)
    if (node(n)%kind /= e_part) return
    i = node(node(n)%child)%next
    do while (i > 0)
      if (node(i)%kind /= e_section .and. node(i)%rank > 0) answer = .false.
      i = node(i)%next
    end do
  end function is_behind_vector

  recursive subroutine prepare_scattered(n)          ! the array of objects and the indices behind it
    integer, intent(in) :: n
    integer :: a
    a = n
    do while (is_scattered(a) .or. is_behind_vector(a))
      if (node(a)%kind == e_part) call prepare_all(node(node(a)%child)%next)
      if (node(a)%kind == e_element) call prepare_all(node(node(a)%child)%next)
      a = node(a)%child
    end do
    call prepare(a)
  end subroutine prepare_scattered

  function has_vector(n) result(answer)              ! a([3, 1, 2]) is no array with equal distances
    integer, intent(in) :: n
    logical :: answer
    integer :: i, a
    answer = is_scattered(n)
    a = n
    do while (.not. answer .and. (node(a)%kind == e_part .or. node(a)%kind == e_member .or. node(a)%kind == e_substring .or. &
                                  node(a)%kind == e_element))
      if (node(a)%kind == e_part) then
        i = node(node(a)%child)%next
        do while (i > 0)
          if (node(i)%kind /= e_section .and. node(i)%rank > 0) answer = .true.
          i = node(i)%next
        end do
      end if
      a = node(a)%child
    end do
  end function has_vector

  ! The box of a variable or part of one, whose elements have equal distances
  recursive subroutine fill_box(n, box)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    integer(int64) :: from
    integer :: k, a, first
    logical :: is_whole
    a = node(n)%child
    is_whole = node(n)%kind == e_name
    if (node(n)%kind == e_member) is_whole = node(a)%rank == 0
    if (is_whole .and. node(n)%symbol > 0) then
      call open_array(n, from)
      call open_field(box, d_address)
      call write_array_start(n, from)
      call add_plain(o_store, t_u64)
      call store_element_bytes(n, box)
      call store_kind_of_box(box, node(n)%rank, (node(n)%type))
      do k = 1, node(n)%rank
        call copy_dimension(n, from, k, box, k, .false.)
      end do
      return
    end if
    select case (node(n)%kind)
    case (e_images)
      call fill_box(a, box)
    case (e_member)                                  ! a component of each element
      call copy_box_of(a, box)
      do k = 1, node(n)%rank
        call store_field(box, dimension_place(k, d_lower), 1_int64)
      end do
      if (node(n)%symbol > 0) then
        call move_box(box, symbol(node(n)%symbol)%place)
      else if (token(node(node(a)%next)%token)%value == n_im) then
        call move_box(box, bytes_of(node(n)%type))
      end if
      call store_element_bytes(n, box)
    case (e_element)                                 ! a%b(1) with an array a
      call copy_box_of(node(a)%child, box)
      call move_box(box, symbol(node(a)%symbol)%place)
      call move_box_by_indices(a, box)
      call store_element_bytes(n, box)
    case (e_substring)
      first = part(node(a)%next, 1)
      call fill_box(a, box)
      if (node(first)%kind /= e_empty) then
        call open_field(box, d_address)
        call load_local(box + d_address, t_u64)
        call write_as(first, t_i64)
        call add_number(o_subtract, t_i64, 1_int64)
        call scale_length(node(n)%type, t_i64)
        call convert(t_i64, t_u64)
        call add_plain(o_add, t_u64)
        call add_plain(o_store, t_u64)
      end if
      call store_element_bytes(n, box)
    case (e_part)
      call fill_section(n, a, box)
    case default
      call reject(node(n)%token, 'array not supported here')
    end select
  end subroutine fill_box

  recursive subroutine store_element_bytes(n, box)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    call open_field(box, d_length)
    call write_element_bytes(n)
    call add_plain(o_store, t_i64)
  end subroutine store_element_bytes

  recursive subroutine copy_box_of(n, box)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    call add(o_local, t_none, 0, box)
    call write_box(n, .false.)
    call add(o_constant, t_u64, 0, box_bytes(node(n)%rank, .false.))
    call add_plain(o_copy_memory, t_none)
  end subroutine copy_box_of

  subroutine move_box(box, bytes)
    integer(int64), intent(in) :: box, bytes
    if (bytes /= 0) call change_local(box + d_address, t_u64, o_add, bytes)
  end subroutine move_box

  recursive subroutine move_box_by_indices(array, box)           ! of a component with constant bounds
    integer, intent(in) :: array
    integer(int64), intent(in) :: box
    call open_field(box, d_address)
    call load_local(box + d_address, t_u64)
    call add_indices(array, -1_int64, node(array)%next)
    call add_plain(o_store, t_u64)
  end subroutine move_box_by_indices

  subroutine copy_dimension(array, from, k, box, to, starts_at_one)
    integer, intent(in) :: array, k, to
    integer(int64), intent(in) :: from, box
    logical, intent(in) :: starts_at_one
    call open_field(box, dimension_place(to, d_lower))
    if (starts_at_one) call add(o_constant, t_i64, 0, 1_int64)
    if (.not. starts_at_one) call write_array_field(array, from, k, d_lower)
    call add_plain(o_store, t_i64)
    call open_field(box, dimension_place(to, d_extent))
    call write_array_field(array, from, k, d_extent)
    call add_plain(o_store, t_i64)
    call open_field(box, dimension_place(to, d_stride))
    call write_array_field(array, from, k, d_stride)
    call add_plain(o_store, t_i64)
  end subroutine copy_dimension

  recursive subroutine fill_section(n, array, box)   ! a(1:n:2, i, :)
    integer, intent(in) :: n, array
    integer(int64), intent(in) :: box
    integer(int64) :: from, first, index
    integer :: i, k, to
    call open_array(array, from)
    call open_field(box, d_address)
    call write_array_start(array, from)
    call add_plain(o_store, t_u64)
    call store_kind_of_box(box, node(n)%rank, (node(n)%type))
    to = 0
    k = 0
    i = node(array)%next
    do while (i > 0)
      k = k + 1
      if (node(i)%kind == e_section) then
        to = to + 1
        if (node(part(i, 1))%kind == e_empty .and. node(part(i, 2))%kind == e_empty .and. part(i, 3) == 0) then
          call copy_dimension(array, from, k, box, to, .true.)
          i = node(i)%next
          cycle
        end if
        call reserve_local(8_int64, 8, first)
        call store_range(array, from, k, i, first, box + dimension_place(to, d_extent), box + dimension_place(to, d_stride))
        if (checks_bounds) call check_range(array, from, k, i, first, box + dimension_place(to, d_extent), &
                                            box + dimension_place(to, d_stride))
        call store_field(box, dimension_place(to, d_lower), 1_int64)
        call open_field(box, dimension_place(to, d_stride))  ! the step becomes a distance
        call load_local(box + dimension_place(to, d_stride), t_i64)
        call write_array_field(array, from, k, d_stride)
        call add_plain(o_multiply, t_i64)
        call add_plain(o_store, t_i64)
      end if
      index = -1
      if (checks_bounds .and. node(i)%kind /= e_section) call check_index(array, from, k, i, index)
      call open_field(box, d_address)
      call load_local(box + d_address, t_u64)
      if (node(i)%kind == e_section) call load_local(first, t_i64)
      if (node(i)%kind /= e_section) call write_index(i, index)
      call write_array_field(array, from, k, d_lower)
      call add_plain(o_subtract, t_i64)
      call write_array_field(array, from, k, d_stride)
      call add_plain(o_multiply, t_i64)
      call convert(t_i64, t_u64)
      call add_plain(o_add, t_u64)
      call add_plain(o_store, t_u64)
      i = node(i)%next
    end do
    call store_element_bytes(n, box)
  end subroutine fill_section

  ! first : last : step of dimension k. All three places are in local memory: first index, number of elements, step
  recursive subroutine store_range(array, from, k, section, first, extent, step)
    integer, intent(in) :: array, k, section
    integer(int64), intent(in) :: from, first, extent, step
    integer(int64) :: value
    logical :: is_known
    integer :: a, b, c
    a = part(section, 1)
    b = part(section, 2)
    c = part(section, 3)
    value = 1
    is_known = .true.
    if (c > 0) then
      if (node(c)%kind == e_empty) c = 0
    end if
    if (c > 0) call find_value(c, value, is_known)
    call add(o_local, t_none, 0, step)
    if (is_known) call add(o_constant, t_i64, 0, value)
    if (.not. is_known) call write_as(c, t_i64)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, first)
    if (node(a)%kind /= e_empty) then
      call write_as(a, t_i64)
    else
      call write_array_field(array, from, k, d_lower)
    end if
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, extent)
    if (node(b)%kind /= e_empty) then
      call write_as(b, t_i64)
    else
      call write_last_index(array, from, k)
    end if
    call load_local(first, t_i64)
    call add_plain(o_subtract, t_i64)
    call load_local(step, t_i64)
    call add_plain(o_add, t_i64)
    call add_plain(o_store, t_i64)
    if (.not. is_known .or. value /= 1) call divide_by_step(extent, step)
    call load_local(extent, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call open_block(o_if)
    call set_local(extent, t_i64, 0_int64)
    call close_block()
  end subroutine store_range

  subroutine write_last_index(array, from, k)
    integer, intent(in) :: array, k
    integer(int64), intent(in) :: from
    call write_array_field(array, from, k, d_lower)
    call write_array_field(array, from, k, d_extent)
    call add_plain(o_add, t_i64)
    call add_number(o_subtract, t_i64, 1_int64)
  end subroutine write_last_index

  ! ------ Loops over elements

  ! Behind it write_value, write_address and the others give an element of n for the indices of the loops
  recursive subroutine prepare(n)
    integer, intent(in) :: n
    integer(int64) :: place, box
    if (is_prepared(n)) return
    if (node(n)%rank == 0) then
      call save_value(n)
      return
    end if
    if (is_designator(n)) then
      if (node(n)%kind == e_substring) then
        call prepare(node(n)%child)
        call save_bounds(n)
      else if (is_scattered(n) .or. is_behind_vector(n)) then
        call prepare_scattered(n)
      else if (has_vector(n)) then
        call prepare_vectors(n)
      else
        call open_address(place)
        call write_box(n, .false.)
        call add_plain(o_store, t_u64)
        call set_prepared(n, p_box, place)
      end if
      return
    end if
    select case (node(n)%kind)
    case (e_unary, e_binary, e_parentheses, e_complex)
      call prepare_all(node(n)%child)
      return
    case (e_intrinsic)
      if (intrinsic(node(n)%symbol)%class == c_elemental .or. is_one_order(n)) then
        call prepare_all(node(node(n)%child)%next)
        if (types(node(n)%type)%base == b_character .and. types(node(n)%type)%length < 0) call store_texts(n)
        return
      end if
    case (e_call)
      if (symbol(interface_or(node(n)%symbol))%is_elemental) then
        if (node(node(n)%child)%kind == e_member) call prepare(node(node(n)%child)%child)
        call prepare_all(node(node(n)%child)%next)
        if (types(node(n)%type)%base == b_character .and. types(node(n)%type)%length < 0) call store_texts(n)
        if (ends_as_array(n)) call store_objects(n)
        return
      end if
    end select
    call reserve_local(box_bytes(node(n)%rank, .true.), 8, box)
    call open_address(place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    select case (node(n)%kind)
    case (e_constructor)
      call write_constructor(n, box)
      if (n /= moved_node .and. has_own_memory(n)) call end_parts_later(n, box)
    case (e_call)
      call write_call(n, box)
    case (e_intrinsic)
      call write_array_intrinsic(n, box)
      if (has_allocatable(node(n)%type)) call own_elements(n, place, box, .true.)
      if (types(node(n)%type)%is_class) then         ! elements of the first argument
        call open_field(box, dimension_place(node(n)%rank + 1, 0))
        call write_table(first_argument(n))
        call add_plain(o_store, t_u64)
      end if
    case (e_name)                                    ! constant from the language
      call write_kinds(n, box)
    case (e_choice)
      call store_choice(node(n)%child, box)
    case default
      call reject(node(n)%token, 'array not supported here')
    end select
    call set_prepared(n, p_box, place)
  end subroutine prepare

  ! The library copies the bytes of elements. Their allocatable components need memory of their own, until the statement ends
  recursive subroutine own_elements(n, place, box, ends_here)
    integer, intent(in) :: n
    logical, intent(in) :: ends_here                 ! otherwise the procedure that gets the value ends it
    integer(int64), intent(in) :: place, box         ! place: of its address
    type(nest_record) :: nest
    integer(int64) :: old
    integer :: name
    call request_type(r_copy, node(n)%type, name)
    call reserve_local(bytes_of(node(n)%type), 8, old)
    call set_prepared(n, p_box, place)
    call open_nest(n, node(n)%rank, nest)
    call add(o_local, t_none, 0, old)
    call write_present_element(n)
    call add(o_constant, t_u64, 0, bytes_of(node(n)%type))
    call add_plain(o_copy_memory, t_none)
    call write_present_element(n)
    call add(o_local, t_none, 0, old)
    call add(o_call, t_none, name, 2_int64)
    call close_nest(nest)
    if (ends_here) call end_parts_later(n, box)
  end subroutine own_elements

  function has_own_memory(n) result(answer)          ! elements copied from n have components with memory of their own
    integer, intent(in) :: n
    logical :: answer
    answer = has_allocatable(node(n)%type) .and. .not. types(node(n)%type)%is_class
  end function has_own_memory

  subroutine end_parts_later(n, box)                 ! what the components of the array in this box have, behind the statement
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    if (.not. ends_later(node(n)%type)) call end_result_later(node(n)%type, node(n)%rank, f_box, box, .false.)
  end subroutine end_parts_later

  ! The array of texts that an elemental procedure gives: only its first value tells the length
  recursive subroutine store_texts(n)
    integer, intent(in) :: n
    type(nest_record) :: nest
    integer(int64) :: place, box, cursor
    integer :: before
    call reserve_local(box_bytes(node(n)%rank, .true.), 8, box)
    call set_local(box + d_address, t_u64, 0_int64)
    call set_local(box + d_length, t_i64, 0_int64)
    call open_extents(n, node(n)%rank, nest)
    call reserve_local(8_int64, 8, cursor)
    call open_loops(nest)
    before = prepared_count
    call fix_text(n)
    call load_local(box + d_address, t_u64)
    call add_number(o_equal, t_u64, 0_int64)
    call open_block(o_if)
    call open_field(box, d_length)
    call write_length(n)
    call convert(t_i32, t_i64)
    call add_plain(o_store, t_i64)
    call take_box(box, nest%rank, nest%extent)
    call copy_local(cursor, box + d_address, t_u64)
    call close_block()
    call load_local(cursor, t_u64)
    call write_text_address(n)
    call load_local(box + d_length, t_u64)
    call add_plain(o_copy_memory, t_none)
    call step_cursor(cursor, box)
    call forget(before)
    call close_nest(nest)
    call load_local(box + d_address, t_u64)
    call add_number(o_equal, t_u64, 0_int64)
    call open_block(o_if)
    call take_box(box, nest%rank, nest%extent)
    call close_block()
    call open_address(place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call set_prepared(n, p_box, place)
  end subroutine store_texts

  function ends_as_array(n) result(answer)           ! a final procedure is for the whole array that an elemental function gives
    integer, intent(in) :: n
    logical :: answer
    integer :: s
    answer = .false.
    if (types(node(n)%type)%base /= b_derived .or. types(node(n)%type)%is_class) return
    s = symbol(interface_or(node(n)%symbol))%result
    if (s > 0) then
      if (symbol(s)%is_pointer) return
    end if
    s = final_of(node(n)%type, node(n)%rank)
    if (s > 0) answer = .not. symbol(s)%is_elemental
  end function ends_as_array

  recursive subroutine store_objects(n)              ! all results of an elemental function, with their end behind the statement
    integer, intent(in) :: n
    type(nest_record) :: nest
    integer(int64) :: place, box, cursor
    integer :: outer
    call reserve_local(box_bytes(node(n)%rank, .true.), 8, box)
    call open_extents(n, node(n)%rank, nest)
    call open_field(box, d_length)
    call add(o_constant, t_i64, 0, bytes_of(node(n)%type))
    call add_plain(o_store, t_i64)
    call take_box(box, nest%rank, nest%extent)
    call open_address(cursor)
    call load_local(box + d_address, t_u64)
    call add_plain(o_store, t_u64)
    call open_loops(nest)
    outer = gathered_node
    gathered_node = n
    call load_local(cursor, t_u64)
    call write_derived(n)
    gathered_node = outer
    call add(o_constant, t_u64, 0, bytes_of(node(n)%type))
    call add_plain(o_copy_memory, t_none)
    call step_cursor(cursor, box)
    call close_nest(nest)
    call end_result_later(node(n)%type, node(n)%rank, f_box, box, .false.)
    call open_address(place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call set_prepared(n, p_box, place)
  end subroutine store_objects

  recursive subroutine prepare_all(first)
    integer, intent(in) :: first
    integer :: a
    a = first
    do while (a > 0)
      if (node(a)%kind == e_named) then
        if (node(node(a)%child)%kind /= e_empty) then
          if (.not. may_have_no_value(node(a)%child)) call prepare(node(a)%child)
        end if
      else if (node(a)%kind == e_empty .or. may_have_no_value(a)) then
        ! nothing to read
      else if (types(node(a)%type)%base /= b_procedure .and. .not. is_null(a)) then
        call prepare(a)
      end if
      a = node(a)%next
    end do
  end subroutine prepare_all

  recursive subroutine store_choice(condition, box)
    integer, intent(in) :: condition
    integer(int64), intent(in) :: box
    integer :: value
    value = node(condition)%next
    call write_condition(condition)
    call open_block(o_if)
    call copy_box_of(value, box)
    call add_plain(o_else, t_none)
    if (node(node(value)%next)%next > 0) then
      call store_choice(node(value)%next, box)
    else
      call copy_box_of(node(value)%next, box)
    end if
    call close_block()
  end subroutine store_choice

  ! a([3, 1, 2], 1:n). For each dimension with elements: their number, and for ranges the first index and the step. Then the address
  ! of the box of the array, if it has one
  recursive subroutine prepare_vectors(n)
    integer, intent(in) :: n
    integer(int64) :: place, from, outer
    integer :: i, k, to, array
    array = node(n)%child
    if (node(n)%kind /= e_part) call reject(node(n)%token, 'indices from an array not supported here')
    if (node(array)%kind /= e_name .and. node(array)%kind /= e_member) call reject(node(n)%token, 'not supported here')
    if (node(array)%kind == e_member) call save_value_of_object(node(array)%child)
    call reserve_local(24_int64*node(n)%rank + 8, 8, place)
    outer = index_place
    i = node(array)%next
    do while (i > 0)
      if (node(i)%kind /= e_section) call prepare(i)
      i = node(i)%next
    end do
    call open_array(array, from)
    if (from >= 0) then
      call add(o_local, t_none, 0, place + 24*node(n)%rank)
      call load_local(from, t_u64)
      call add_plain(o_store, t_u64)
    end if
    to = 0
    k = 0
    i = node(array)%next
    do while (i > 0)
      k = k + 1
      if (node(i)%kind == e_section) then
        call store_range(array, from, k, i, place + 24*to + 8, place + 24*to, place + 24*to + 16)
        if (checks_bounds) call check_range(array, from, k, i, place + 24*to + 8, place + 24*to, place + 24*to + 16)
        to = to + 1
      else if (node(i)%rank > 0) then
        call add(o_local, t_none, 0, place + 24*to)
        call write_extent(i, 1)
        call add_plain(o_store, t_i64)
        to = to + 1
      end if
      i = node(i)%next
    end do
    index_place = outer
    call set_prepared(n, p_vectors, place)
  end subroutine prepare_vectors

  recursive subroutine save_value_of_object(n)       ! its address, since it can contain function calls
    integer, intent(in) :: n
    integer(int64) :: place
    if (is_prepared(n)) return
    call open_address(place)
    call write_address(n)
    call add_plain(o_store, t_u64)
    call set_prepared(n, p_address, place)
  end subroutine save_value_of_object

  recursive subroutine write_vector_element(n)       ! the address of a(v(i), first + j*step)
    integer, intent(in) :: n
    integer(int64) :: place, from, outer, index
    integer :: i, k, to, array
    array = node(n)%child
    place = prepared_place(n)
    from = -1
    if (has_box(array)) from = place + 24*node(n)%rank
    call write_array_start(array, from)
    to = 0
    k = 0
    i = node(array)%next
    do while (i > 0)
      k = k + 1
      if (node(i)%kind == e_section) then
        call load_local(index_place + 8*to, t_i64)
        call load_local(place + 24*to + 16, t_i64)
        call add_plain(o_multiply, t_i64)
        call load_local(place + 24*to + 8, t_i64)
        call add_plain(o_add, t_i64)
        to = to + 1
      else if (node(i)%rank > 0) then
        outer = index_place
        index_place = index_place + 8*to
        index = -1
        if (checks_bounds) call check_index(array, from, k, i, index)
        call write_index(i, index)
        index_place = outer
        to = to + 1
      else
        index = -1
        if (checks_bounds) call check_index(array, from, k, i, index)
        call write_index(i, index)
      end if
      call write_array_field(array, from, k, d_lower)
      call add_plain(o_subtract, t_i64)
      call write_array_field(array, from, k, d_stride)
      call add_plain(o_multiply, t_i64)
      call convert(t_i64, t_u64)
      call add_plain(o_add, t_u64)
      i = node(i)%next
    end do
  end subroutine write_vector_element

  recursive subroutine write_present_element(n)      ! the address of the element for the present indices
    integer, intent(in) :: n
    integer(int64) :: distance
    if (prepared_kind(n) == p_vectors) then
      call write_vector_element(n)
      return
    end if
    distance = -1
    if (node(n)%kind == e_name .or. node(n)%kind == e_member) then
      if (node(n)%symbol > 0) then
        if (symbol(node(n)%symbol)%rank == node(n)%rank) distance = known_distance(node(n)%symbol)
      end if
    end if
    call write_elements_of_box(prepared_place(n), node(n)%rank, distance)
    call note_object(object_of_elements(n), 0_int64)
  end subroutine write_present_element

  ! Each temporary array is an object of its own, so that a loop can read variables and write it in any order
  function object_of_elements(n) result(number)      ! 0: not known
    integer, intent(in) :: n
    integer :: number
    integer, parameter :: above_all_symbols = 100000000
    number = 0
    if (is_designator(n)) then
      number = object_of(n)
    else if (viewed_by(n) > 0) then
      if (is_designator(viewed_by(n))) number = object_of(viewed_by(n))
    else if (is_new_array(n)) then
      number = 4*(above_all_symbols + n)
    end if
  end function object_of_elements

  function is_new_array(n) result(answer)            ! its elements are always calculated into new memory
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == e_unary .or. node(n)%kind == e_binary .or. node(n)%kind == e_constructor
    if (node(n)%kind /= e_intrinsic) return
    answer = intrinsic(node(n)%symbol)%class == c_elemental .or. intrinsic(node(n)%symbol)%rule == i_matmul
  end function is_new_array

  subroutine write_box_element(place, rank)          ! the same for a box whose address is at this place
    integer(int64), intent(in) :: place
    integer, intent(in) :: rank
    call write_elements_of_box(place, rank, -1_int64)
  end subroutine write_box_element

  subroutine write_elements_of_box(place, rank, distance)      ! distance: in the first dimension, -1: not known
    integer(int64), intent(in) :: place, distance
    integer, intent(in) :: rank
    integer :: k
    call load_local(place, t_u64)
    call load_box_field(d_address, t_u64)
    do k = 1, rank
      call load_local(index_place + 8*(k - 1), t_i64)
      if (k == 1 .and. distance >= 0) then
        call add(o_constant, t_i64, 0, distance)
      else
        call load_local(place, t_u64)
        call load_box_field(dimension_place(k, d_stride), t_i64)
      end if
      call add_plain(o_multiply, t_i64)
      call convert(t_i64, t_u64)
      call add_plain(o_add, t_u64)
    end do
  end subroutine write_elements_of_box

  recursive subroutine write_extent(n, k)            ! i64, of a prepared array
    integer, intent(in) :: n, k
    integer :: a, value, shaped
    integer(int64) :: known, count
    if (is_prepared(n)) then
      if (prepared_kind(n) == p_box) then
        call count_dimension(n, k, count)            ! with a fixed number, short loops can be written out
        if (count >= 0) then
          call add(o_constant, t_i64, 0, count)
          return
        end if
        call load_local(prepared_place(n), t_u64)
        call load_box_field(dimension_place(k, d_extent), t_i64)
        return
      else if (prepared_kind(n) == p_vectors) then
        call load_local(prepared_place(n) + 24*(k - 1), t_i64)
        return
      end if
    end if
    a = node(n)%child
    if (node(n)%kind == e_call .or. node(n)%kind == e_intrinsic) then
      if (node(a)%kind == e_member) a = node(a)%child
      if (node(a)%rank == 0 .or. node(n)%kind == e_intrinsic .or. is_procedure_value(a)) a = node(node(n)%child)%next
    end if
    shaped = 0
    known = -1
    do while (a > 0)
      value = a
      if (node(a)%kind == e_named) value = node(a)%child
      if (node(value)%rank > 0) then
        if (shaped == 0) shaped = value
        if (may_be_missing(shaped) .or. may_be_empty(shaped, 0)) shaped = value
        if (known < 0 .and. .not. may_be_missing(value) .and. .not. may_be_empty(value, 0)) then
          call count_dimension(value, k, count)      ! a known extent before others, as gfortran
          if (count >= 0) shaped = value
          known = count
        end if
      end if
      a = node(a)%next
    end do
    if (shaped == 0) call reject(node(n)%token, 'size of this array not supported')
    call write_extent(shaped, k)
  end subroutine write_extent

  recursive subroutine open_nest(n, rank, nest)      ! loops over all elements of a prepared array, the first dimension innermost
    integer, intent(in) :: n, rank
    type(nest_record), intent(out) :: nest
    call open_extents(n, rank, nest)
    call open_loops(nest)
  end subroutine open_nest

  recursive subroutine open_extents(n, rank, nest)
    integer, intent(in) :: n, rank
    type(nest_record), intent(out) :: nest
    integer :: k
    nest%rank = rank
    nest%outer_index = index_place
    call reserve_local(8_int64*max(rank, 1), 8, nest%extent)
    call reserve_local(8_int64*max(rank, 1), 8, nest%index)
    do k = 1, rank
      call add(o_local, t_none, 0, nest%extent + 8*(k - 1))
      call write_extent(n, k)
      call add_plain(o_store, t_i64)
    end do
    if (checks_bounds) then
      if (.not. is_prepared(n)) call check_shapes(n, 0, nest)
    end if
  end subroutine open_extents

  ! The present element of n depends only on its place among all elements, since all arrays of its operations are whole and without
  ! gaps
  recursive function is_flat(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer :: part
    answer = node(n)%rank == 0
    if (answer) return
    if (is_prepared(n)) then
      if (prepared_kind(n) == p_box) answer = is_whole_array(n)
      return
    end if
    select case (node(n)%kind)
    case (e_unary, e_binary, e_parentheses)
      part = node(n)%child
    case (e_intrinsic)
      if (intrinsic(node(n)%symbol)%class /= c_elemental) return
      part = node(node(n)%child)%next
    case default
      return
    end select
    do while (part > 0)
      if (node(part)%kind == e_named) then
        if (.not. is_flat(node(part)%child)) return
      else if (.not. is_flat(part)) then
        return
      end if
      part = node(part)%next
    end do
    answer = .true.
  end function is_flat

  !> A copy of a section with elements in the memory of several objects. What changes in it goes back behind the statement
  recursive subroutine store_scattered(n, box)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    type(nest_record) :: nest
    integer(int64) :: list, cursor
    integer :: before
    call store_temporary(n, box)
    before = prepared_count
    call prepare(n)
    call open_extents(n, node(n)%rank, nest)
    call open_address(list)                          ! number, bytes and place of the copies, then the addresses of the elements
    call element_count(nest%extent, nest%rank)
    call add_number(o_multiply, t_i64, 8_int64)
    call add_number(o_add, t_i64, 24_int64)
    call convert(t_i64, t_u64)
    call take()
    call add_plain(o_store, t_u64)
    call load_local(list, t_u64)
    call element_count(nest%extent, nest%rank)
    call add_plain(o_store, t_i64)
    call load_local(list, t_u64)
    call add_offset(8_int64)
    call load_local(box + d_length, t_i64)
    call add_plain(o_store, t_i64)
    call load_local(list, t_u64)
    call add_offset(16_int64)
    call load_local(box + d_address, t_u64)
    call add_plain(o_store, t_u64)
    call open_address(cursor)
    call load_local(list, t_u64)
    call add_offset(24_int64)
    call add_plain(o_store, t_u64)
    call open_loops(nest)
    call load_local(cursor, t_u64)
    if (types(node(n)%type)%base == b_character) call write_text_address(n)
    if (types(node(n)%type)%base /= b_character) call write_address(n)
    call add_plain(o_store, t_u64)
    call change_local(cursor, t_u64, o_add, 8_int64)
    call close_nest(nest)
    call forget(before)
    if (ends_place < 0) call reserve_local(8_int64, 8, ends_place)
    call add(o_procedure_address, t_none, n_give_back, 0_int64)
    call convert(t_u64, t_i64)
    call load_local(list, t_i64)
    call add(o_call, t_none, n_end_later, 2_int64)
  end subroutine store_scattered

  subroutine join_dimensions(nest)                   ! one loop over all elements, for flat arrays
    type(nest_record), intent(inout) :: nest
    integer(int64) :: all
    integer :: k
    if (nest%rank < 2) return
    call open_address(all)
    call element_count(nest%extent, nest%rank)
    call add_plain(o_store, t_i64)
    call copy_local(nest%extent, all, t_i64)
    do k = 2, nest%rank
      call set_local(nest%index + 8*(k - 1), t_i64, 0_int64)
    end do
    nest%rank = 1
  end subroutine join_dimensions

  subroutine open_loops(nest)                        ! the numbers of elements are known
    type(nest_record), intent(in) :: nest
    integer :: k
    do k = nest%rank, 1, -1
      call open_loop(nest%index + 8*(k - 1), nest%extent + 8*(k - 1))
    end do
    index_place = nest%index
  end subroutine open_loops

  subroutine open_loop(index, extent)
    integer(int64), intent(in) :: index, extent
    call set_local(index, t_i64, 0_int64)
    call open_block(o_block)
    call open_block(o_loop)
    call load_local(index, t_i64)
    call load_local(extent, t_i64)
    call add_plain(o_greater_equal, t_i64)
    call branch(depth - 1, .true.)
  end subroutine open_loop

  subroutine close_loop(index)
    integer(int64), intent(in) :: index
    call change_local(index, t_i64, o_add, 1_int64)
    call branch(depth, .false.)
    call close_block()
    call close_block()
  end subroutine close_loop

  subroutine close_nest(nest)
    type(nest_record), intent(in) :: nest
    integer :: k
    do k = 1, nest%rank
      call close_loop(nest%index + 8*(k - 1))
    end do
    index_place = nest%outer_index
  end subroutine close_nest

  subroutine element_count(place, rank)              ! i64: the product of numbers in local memory
    integer(int64), intent(in) :: place
    integer, intent(in) :: rank
    integer :: k
    call add(o_constant, t_i64, 0, 1_int64)
    do k = 1, rank
      call load_local(place + 8*(k - 1), t_i64)
      call add_plain(o_multiply, t_i64)
    end do
  end subroutine element_count

  ! Any array as a new one without gaps, in memory that is given back at the end of the statement
  recursive subroutine store_temporary(n, box)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    type(nest_record) :: nest
    integer(int64) :: cursor, length, mask
    integer :: before, moved
    mask = needed_mask
    needed_mask = -1
    before = prepared_count
    call prepare(n)
    if (is_prepared(n) .and. .not. is_designator(n)) then
      if (prepared_kind(n) == p_box) then            ! it is one already
        call copy_box_of(n, box)
        temporary_is_own = n == moved_node .and. node(n)%kind == e_constructor
        return
      end if
    end if
    moved = moved_node                               ! here the elements are copied
    moved_node = 0
    call open_extents(n, node(n)%rank, nest)
    call store_element_bytes(n, box)
    call take_box(box, nest%rank, nest%extent)
    call store_length_of_box(n, box, length)
    call open_address(cursor)
    call load_local(box + d_address, t_u64)
    if (is_new_array(n)) call note_object(object_of_elements(n), 0_int64)
    call add_plain(o_store, t_u64)
    if (mask < 0 .and. is_flat(n)) call join_dimensions(nest)
    call open_loops(nest)
    if (types(node(n)%type)%is_class .or. types(node(n)%type)%base == b_any) then          ! the box knows the bytes of an element
      call load_local(cursor, t_u64)
      call write_reference(n)
      call load_local(box + d_length, t_u64)
      call add_plain(o_copy_memory, t_none)
    else
      if (mask >= 0) then
        call write_box_element(mask, node(n)%rank)
        call add_plain(o_load, t_i32)
        call open_block(o_if)
      end if
      call store_value(cursor, node(n)%type, length, n, .true.)
      if (mask >= 0) call close_block()
    end if
    call step_cursor(cursor, box)
    call close_nest(nest)
    call forget(before)
    moved_node = moved
    temporary_is_own = has_own_memory(n)
  end subroutine store_temporary

  subroutine step_cursor(cursor, box)                ! to the next element
    integer(int64), intent(in) :: cursor, box
    call add(o_local, t_none, 0, cursor)
    call load_local(cursor, t_u64)
    call load_local(box + d_length, t_u64)
    call add_plain(o_add, t_u64)
    call add_plain(o_store, t_u64)
  end subroutine step_cursor

  function local_length(place) result(length)        ! the number in local memory at this place
    integer(int64), intent(in) :: place
    integer(int64) :: length
    length = -1 - place
  end function local_length

  ! The length of the elements for store_value: a number, or a place in local memory
  subroutine store_length_of_box(n, box, length)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    integer(int64), intent(out) :: length
    length = 0
    if (types(node(n)%type)%base /= b_character) return
    length = bytes_of(node(n)%type)
    if (length >= 0) return
    length = local_length(box + d_length)
  end subroutine store_length_of_box

  function constant_length(type) result(length)      ! in bytes like all lengths here
    integer, intent(in) :: type
    integer(int64) :: length
    length = 0
    if (types(type)%base == b_character) length = max(bytes_of(type), 0_int64)
  end function constant_length

  subroutine write_known_length(length)              ! i32
    integer(int64), intent(in) :: length
    if (length >= 0) call add(o_constant, t_i32, 0, length)
    if (length < 0) call load_local(-1 - length, t_i32)
  end subroutine write_known_length

  subroutine take_box(box, rank, extent)             ! memory for a new array. The bytes of an element are known
    integer(int64), intent(in) :: box, extent
    integer, intent(in) :: rank
    call open_field(box, d_address)
    call element_count(extent, rank)
    call load_local(box + d_length, t_i64)
    call add_plain(o_multiply, t_i64)
    call take()
    call add_plain(o_store, t_u64)
    call set_dimensions(box, rank, extent)
  end subroutine take_box

  subroutine set_dimensions(box, rank, extent)       ! of an array without gaps whose first indices are 1
    integer(int64), intent(in) :: box, extent
    integer, intent(in) :: rank
    integer :: k
    call store_kind_of_box(box, rank, 0)
    do k = 1, rank
      call store_field(box, dimension_place(k, d_lower), 1_int64)
      call open_field(box, dimension_place(k, d_extent))
      call load_local(extent + 8*(k - 1), t_i64)
      call add_plain(o_store, t_i64)
      call open_field(box, dimension_place(k, d_stride))
      if (k == 1) then
        call load_local(box + d_length, t_i64)
      else
        call load_local(box + dimension_place(k - 1, d_stride), t_i64)
        call load_local(extent + 8*(k - 2), t_i64)
        call add_plain(o_multiply, t_i64)
      end if
      call add_plain(o_store, t_i64)
    end do
  end subroutine set_dimensions

  ! ------ [ ... ]

  recursive subroutine write_constructor(n, box)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    integer(int64) :: count, cursor, length, given
    integer :: first, before
    logical :: is_around
    first = node(n)%child
    call reserve_local(8_int64, 8, count)
    call set_local(count, t_i64, 0_int64)
    before = prepared_count
    given = -1
    if (types(node(n)%type)%base == b_character .and. types(node(n)%type)%length < 0) then
      call reserve_local(8_int64, 8, given)
      call set_local(given, t_i64, -1_int64)
      if (node(first)%kind == e_typed .and. node(first)%symbol > 0) call store_length_at(given, (node(first)%symbol), &
          (node(first)%type))
    end if
    call count_items(first, count, given, .false.)
    if (given >= 0) call cut_at_zero(given)
    call open_field(box, d_length)
    if (given >= 0) then
      call load_local(given, t_i64)
    else
      call write_element_bytes(n)
    end if
    call add_plain(o_store, t_i64)
    call take_box(box, 1, count)
    call store_length_of_box(n, box, length)
    call open_address(cursor)
    call load_local(box + d_address, t_u64)
    call add_plain(o_store, t_u64)
    is_around = needs_same_lengths
    needs_same_lengths = node(first)%kind /= e_typed
    call store_items(first, node(n)%type, box, cursor, length)
    needs_same_lengths = is_around
    call forget(before)
  end subroutine write_constructor

  recursive subroutine store_length_at(place, n, type) ! n: an integer, the length of a text of this type
    integer(int64), intent(in) :: place
    integer, intent(in) :: n, type
    call add(o_local, t_none, 0, place)
    call write_as(n, t_i64)
    call scale_length(type, t_i64)
    call add_plain(o_store, t_i64)
    call cut_at_zero(place)
  end subroutine store_length_at

  subroutine cut_at_zero(place)                      ! an i64 below 0 becomes 0
    integer(int64), intent(in) :: place
    call load_local(place, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call open_block(o_if)
    call set_local(place, t_i64, 0_int64)
    call close_block()
  end subroutine cut_at_zero

  ! length: place for the length of the first text, -1 if nobody needs it
  recursive subroutine count_items(first, count, length, is_repeated)
    integer, intent(in) :: first
    integer(int64), intent(in) :: count, length
    logical, intent(in) :: is_repeated
    integer(int64) :: rest, fixed
    integer :: a, k, before
    fixed = 0
    a = first
    do while (a > 0)
      if (is_control(a)) exit
      before = prepared_count
      if (node(a)%kind == e_implied_do) then
        call open_implied_loop(a, rest)
        call count_items(node(a)%child, count, length, .true.)
        call close_implied_loop(a, rest)
      else if (node(a)%kind /= e_typed) then
        if (node(a)%rank == 0) then
          fixed = fixed + 1
        else
          call prepare(a)
          call add(o_local, t_none, 0, count)
          call load_local(count, t_i64)
          call add(o_constant, t_i64, 0, 1_int64)
          do k = 1, node(a)%rank
            call write_extent(a, k)
            call add_plain(o_multiply, t_i64)
          end do
          call add_plain(o_add, t_i64)
          call add_plain(o_store, t_i64)
        end if
        if (length >= 0) then
          if (node(a)%rank == 0 .and. .not. is_repeated) call fix_text(a)
          call load_local(length, t_i64)
          call add_number(o_less, t_i64, 0_int64)
          call open_block(o_if)
          call add(o_local, t_none, 0, length)
          call write_length(a)
          call convert(t_i32, t_i64)
          call add_plain(o_store, t_i64)
          call close_block()
        end if
      end if
      if (is_repeated) call forget(before)
      a = node(a)%next
    end do
    if (fixed > 0) call change_local(count, t_i64, o_add, fixed)
  end subroutine count_items

  recursive subroutine store_items(first, type, box, cursor, length)
    integer, intent(in) :: first, type
    integer(int64), intent(in) :: box, cursor, length
    type(nest_record) :: nest
    integer(int64) :: rest
    integer :: a, before
    a = first
    do while (a > 0)
      if (is_control(a)) exit
      before = prepared_count
      if (node(a)%kind == e_implied_do) then
        call open_implied_loop(a, rest)
        call store_items(node(a)%child, type, box, cursor, length)
        call close_implied_loop(a, rest)
      else if (node(a)%kind /= e_typed) then
        if (node(a)%rank > 0) then
          call prepare(a)
          call open_nest(a, node(a)%rank, nest)
        end if
        if (needs_same_lengths .and. checks_bounds .and. length < 0) then
          if (is_checked_for(node(a)%token, rule_bounds)) call check_item_length(a, length)
        else if (needs_same_lengths .and. .not. is_extended .and. length < 0) then
          if (node(a)%rank == 0) call fix_text(a)
          call write_length(a)
          call write_known_length(length)
          call add_plain(o_not_equal, t_i32)
          call fail_if('the texts in an array constructor have different lengths')
        end if
        call store_value(cursor, type, length, a, .true.)
        call step_cursor(cursor, box)
        if (node(a)%rank > 0) call close_nest(nest)
      end if
      call forget(before)
      a = node(a)%next
    end do
  end subroutine store_items

  ! (..., i = first, last, step)
  recursive subroutine open_implied_loop(n, rest)
    integer, intent(in) :: n
    integer(int64), intent(out) :: rest
    integer(int64) :: step, start
    integer :: control, s, type, a
    control = node(n)%child
    do while (.not. is_control(control))
      control = node(control)%next
    end do
    s = node(control)%symbol
    type = ir_type(symbol(s)%type)
    if (object(s)%home == h_none) then
      object(s)%home = h_local
      object(s)%unit = this_unit
      object(s)%is_of_loop = .true.
      call reserve_local(16_int64, 8, object(s)%place)
    end if
    a = node(control)%next
    call reserve_local(8_int64, 8, rest)
    call reserve_local(8_int64, 8, step)
    call reserve_local(8_int64, 8, start)
    call add(o_local, t_none, 0, step)
    if (node(node(a)%next)%next > 0) call write_limit(node(node(a)%next)%next, type)
    if (node(node(a)%next)%next == 0) call add(o_constant, t_i64, 0, 1_int64)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, start)              ! once, and before the variable changes: both can use its old value
    call write_limit(a, type)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, rest)
    call write_limit(node(a)%next, type)
    call load_local(start, t_i64)
    call add_plain(o_subtract, t_i64)
    call load_local(step, t_i64)
    call add_plain(o_add, t_i64)
    call load_local(step, t_i64)
    call add_plain(o_divide, t_i64)
    call add_plain(o_store, t_i64)
    call write_loop_variable(s)
    call load_local(start, t_i64)
    call convert(t_i64, type)
    call add_plain(o_store, type)
    call open_block(o_block)
    call open_block(o_loop)
    call load_local(rest, t_i64)
    call add_number(o_less_equal, t_i64, 0_int64)
    call branch(depth - 1, .true.)
    prepared_place(control) = step                   ! for the end of the loop
  end subroutine open_implied_loop

  recursive subroutine write_limit(n, type)          ! as a value of the type of the index
    integer, intent(in) :: n, type
    call write_as(n, type)
    call convert(type, t_i64)
  end subroutine write_limit

  subroutine close_implied_loop(n, rest)
    integer, intent(in) :: n
    integer(int64), intent(in) :: rest
    integer :: control, s, type
    control = node(n)%child
    do while (.not. is_control(control))
      control = node(control)%next
    end do
    s = node(control)%symbol
    type = ir_type(symbol(s)%type)
    call write_loop_variable(s)
    call write_loop_variable(s)
    call add_plain(o_load, type)
    call load_local(prepared_place(control), t_i64)
    call convert(t_i64, type)
    call add_plain(o_add, type)
    call add_plain(o_store, type)
    call change_local(rest, t_i64, o_subtract, 1_int64)
    call branch(depth, .false.)
    call close_block()
    call close_block()
    if (object(s)%is_of_loop) object(s)%home = h_none          ! behind an entry the same loop stands in other memory
    object(s)%is_of_loop = .false.
  end subroutine close_implied_loop

  subroutine write_loop_variable(s)                  ! its address. It can be a pointer
    integer, intent(in) :: s
    call write_home(s)
    if (object(s)%is_box) call load_box_field(d_address, t_u64)
  end subroutine write_loop_variable

  subroutine write_kinds(n, box)                     ! integer_kinds, ieee_all and the like: two digits for each element
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    integer(int64) :: extent, value, i
    integer :: s, type
    type = t_i32
    if (types(node(n)%type)%base == b_derived) type = t_i64
    s = node(n)%symbol
    call reserve_local(8_int64, 8, extent)
    call set_local(extent, t_i64, symbol(s)%elements)
    call store_field(box, d_length, int(type_bytes(type), int64))
    call take_box(box, 1, extent)
    value = symbol(s)%value
    do i = 0, symbol(s)%elements - 1
      call load_local(box + d_address, t_u64)
      call add_offset(type_bytes(type)*i)
      call add(o_constant, type, 0, mod(value, 100_int64))
      call add_plain(o_store, type)
      value = value/100
    end do
  end subroutine write_kinds

  ! ------ Texts

  function is_one_character(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = types(node(n)%type)%base == b_character .and. types(node(n)%type)%length == 1
  end function is_one_character

  function character_type(n) result(type)
    integer, intent(in) :: n
    integer :: type
    type = t_u8
    if (types(node(n)%type)%kind == 4) type = t_u32
  end function character_type

  ! Lengths are bytes everywhere. This makes them from the characters that the program counts
  subroutine scale_length(type, number)
    integer, intent(in) :: type, number
    if (types(type)%kind > 1) call add_number(o_multiply, number, int(types(type)%kind, int64))
  end subroutine scale_length

  recursive subroutine write_character_count(n)      ! i32
    integer, intent(in) :: n
    call write_length(n)
    if (types(node(n)%type)%kind > 1) call add_number(o_divide, t_i32, int(types(node(n)%type)%kind, int64))
  end subroutine write_character_count

  subroutine call_comparison(n)                      ! of two texts with the kind of this one
    integer, intent(in) :: n
    integer :: name
    name = n_compare
    if (types(node(n)%type)%kind == 4) name = n_compare_wide
    call add(o_call, t_i32, name, 4_int64)
  end subroutine call_comparison

  subroutine call_trimmed(n)
    integer, intent(in) :: n
    integer :: name
    name = n_trimmed
    if (types(node(n)%type)%kind == 4) name = n_trimmed_wide
    call add(o_call, t_i32, name, 2_int64)
  end subroutine call_trimmed

  ! A text as one of this kind
  recursive subroutine write_text_of_kind(n, kind)
    integer, intent(in) :: n, kind
    integer(int64) :: text, new
    if (types(node(n)%type)%kind == kind) then
      call write_text(n)
      return
    end if
    call reserve_local(16_int64, 8, text)
    call reserve_local(16_int64, 8, new)
    call store_text(n, text)
    call add(o_local, t_none, 0, new + 8)
    call load_local(text + 8, t_i32)
    if (kind == 4) call add_number(o_multiply, t_i32, 4_int64)
    if (kind /= 4) call add_number(o_divide, t_i32, 4_int64)
    call add_plain(o_store, t_i32)
    call add(o_local, t_none, 0, new)
    call load_local(new + 8, t_i32)
    call convert(t_i32, t_i64)
    call take()
    call add_plain(o_store, t_u64)
    call load_local(text, t_u64)
    call load_local(text + 8, t_i32)
    call load_local(new, t_u64)
    call load_local(new + 8, t_i32)
    if (kind == 4) call add(o_call, t_none, n_widen, 4_int64)
    if (kind /= 4) call add(o_call, t_none, n_narrow_text, 4_int64)
    call load_local(new, t_u64)
    call load_local(new + 8, t_i32)
  end subroutine write_text_of_kind

  recursive subroutine write_character(n)            ! the value of a text of length 1
    integer, intent(in) :: n
    integer :: at, code, type
    type = character_type(n)
    if (.not. is_prepared(n)) then
      if (is_constant(n)) then
        call add(o_constant, type, 0, symbol(node(n)%symbol)%value)
        return
      else if (node(n)%kind == e_literal) then
        at = 0
        call next_character(node(n)%token, types(node(n)%type)%kind, at, code)
        call add(o_constant, type, 0, int(code, int64))
        return
      else if (node(n)%kind == e_intrinsic) then
        if (node(n)%symbol == i_achar .or. node(n)%symbol == i_char) then
          call write_as(first_argument(n), type)
          return
        else if (node(n)%symbol == i_new_line) then
          call add(o_constant, type, 0, 10_int64)
          return
        end if
      end if
    end if
    call write_text_address(n)
    call add_plain(o_load, type)
  end subroutine write_character

  function first_argument(n) result(a)
    integer, intent(in) :: n
    integer :: a
    a = part(n, 2)
    if (a > 0) then
      if (node(a)%kind == e_named) a = node(a)%child
    end if
  end function first_argument

  recursive subroutine write_text(n)
    integer, intent(in) :: n
    integer :: before
    before = prepared_count
    call fix_text(n)
    call write_text_address(n)
    call write_length(n)
    call forget(before)
  end subroutine write_text

  ! Calculates once what both the address and the length of a text need
  recursive subroutine fix_text(n)
    integer, intent(in) :: n
    integer(int64) :: place
    if (is_prepared(n) .or. types(node(n)%type)%base /= b_character) return
    select case (node(n)%kind)
    case (e_literal, e_name, e_member, e_element, e_part)
      return
    case (e_parentheses, e_images)
      call fix_text(node(n)%child)
    case (e_substring)
      if (types(node(n)%type)%length < 0) call save_bounds(n)
      call fix_text(node(n)%child)
    case default
      if (is_one_character(n) .and. node(n)%kind == e_intrinsic) then
        if (node(n)%symbol == i_achar .or. node(n)%symbol == i_char .or. node(n)%symbol == i_new_line) return
      end if
      call reserve_local(box_bytes(0, .false.), 8, place)
      select case (node(n)%kind)
      case (e_binary)
        call write_join(n, place)
      case (e_call)
        call write_call(n, place)
      case (e_intrinsic)
        call write_text_intrinsic(n, place)
      case (e_choice)
        call store_chosen_text(node(n)%child, place)
      case default
        call reject(node(n)%token, 'text not supported here')
      end select
      call set_prepared(n, p_text, place)
    end select
  end subroutine fix_text

  recursive subroutine write_chosen_complex(condition, type, place)
    integer, intent(in) :: condition, type
    integer(int64), intent(in) :: place
    integer :: value
    value = node(condition)%next
    call write_condition(condition)
    call open_block(o_if)
    call write_complex(value, type, place)
    call add_plain(o_else, t_none)
    if (node(node(value)%next)%next > 0) call write_chosen_complex(node(value)%next, type, place)
    if (node(node(value)%next)%next == 0) call write_complex(node(value)%next, type, place)
    call close_block()
  end subroutine write_chosen_complex

  recursive subroutine store_chosen_text(condition, place)
    integer, intent(in) :: condition
    integer(int64), intent(in) :: place
    integer :: value
    value = node(condition)%next
    call write_condition(condition)
    call open_block(o_if)
    call store_text(value, place)
    call add_plain(o_else, t_none)
    if (node(node(value)%next)%next > 0) call store_chosen_text(node(value)%next, place)
    if (node(node(value)%next)%next == 0) call store_text(node(value)%next, place)
    call close_block()
  end subroutine store_chosen_text

  recursive subroutine save_choices(a, b)            ! of merge, which calls the functions in both of them
    integer, intent(in) :: a, b
    if (.not. has_call(a) .and. .not. has_call(b)) return
    call save_value(a)
    call save_value(b)
  end subroutine save_choices

  recursive function has_call(n) result(answer)      ! of a function that can do more than give a value
    integer, intent(in) :: n
    logical :: answer
    integer :: child
    answer = .false.
    if (node(n)%kind == e_call) answer = .not. symbol(interface_or(node(n)%symbol))%is_pure
    child = node(n)%child
    do while (child > 0 .and. .not. answer)
      answer = has_call(child)
      child = node(child)%next
    end do
  end function has_call

  ! Subscripts with a function in them, for a statement that uses the address of the object n more than once
  recursive subroutine save_subscripts(n)
    integer, intent(in) :: n
    integer :: a, i
    a = n
    do while (a > 0)
      if (is_prepared(a)) return
      select case (node(a)%kind)
      case (e_parentheses, e_member, e_images)
      case (e_element, e_part)
        i = node(node(a)%child)%next
        do while (i > 0)
          if (node(i)%kind == e_section) then
            call save_calls(node(i)%child)
          else
            call save_call(i)
          end if
          i = node(i)%next
        end do
      case default
        return
      end select
      a = node(a)%child
    end do
  end subroutine save_subscripts

  recursive subroutine save_calls(first)
    integer, intent(in) :: first
    integer :: n
    n = first
    do while (n > 0)
      call save_call(n)
      n = node(n)%next
    end do
  end subroutine save_calls

  recursive subroutine save_call(n)
    integer, intent(in) :: n
    if (node(n)%kind == e_empty .or. node(n)%rank /= 0) return
    if (has_call(n)) call save_value(n)
  end subroutine save_call

  recursive subroutine save_bounds(n)                ! of a part of a text
    integer, intent(in) :: n
    integer :: section, i
    section = node(node(n)%child)%next
    do i = 1, 2
      if (node(part(section, i))%kind /= e_empty) call save_value(part(section, i))
    end do
  end subroutine save_bounds

  recursive subroutine write_text_address(n)
    integer, intent(in) :: n
    integer :: name, first
    integer(int64) :: place
    if (is_prepared(n)) then
      call write_address(n)
      return
    end if
    select case (node(n)%kind)
    case (e_literal)
      call write_literal(n, name)
      call add(o_address, t_none, name, 0_int64)
    case (e_parentheses, e_images)
      call write_text_address(node(n)%child)
    case (e_substring)
      if (checks_bounds) call check_substring(n)
      call write_text_address(node(n)%child)
      first = part(node(node(n)%child)%next, 1)
      if (node(first)%kind == e_empty) return
      call write_as(first, t_i64)
      call add_number(o_subtract, t_i64, 1_int64)
      call scale_length(node(n)%type, t_i64)
      call convert(t_i64, t_u64)
      call add_plain(o_add, t_u64)
    case (e_member, e_element)
      call write_address(n)
    case (e_name)
      if (.not. is_constant(n)) then
        call write_address(n)
        return
      end if
      call open_address(place)
      call write_character(n)
      call add_plain(o_store, character_type(n))
      call add(o_local, t_none, 0, place)
    case default
      if (types(node(n)%type)%base /= b_character) call reject(node(n)%token, 'text not supported here')          ! as of a missing module
      call fix_text(n)
      if (is_prepared(n)) then
        call load_local(prepared_place(n), t_u64)
      else                                           ! achar and the like
        call open_address(place)
        call write_character(n)
        call add_plain(o_store, character_type(n))
        call add(o_local, t_none, 0, place)
      end if
    end select
  end subroutine write_text_address

  recursive subroutine write_length(n)               ! i32
    integer, intent(in) :: n
    integer :: first, last
    integer(int64) :: place
    if (types(node(n)%type)%length >= 0) then
      call add(o_constant, t_i32, 0, bytes_of(node(n)%type))
      return
    end if
    if (is_prepared(n)) then
      if (prepared_kind(n) == p_text) call load_local(prepared_place(n) + 8, t_i32)
      if (prepared_kind(n) == p_box) then
        call load_local(prepared_place(n), t_u64)
        call load_box_field(d_length, t_i32)
      end if
      if (prepared_kind(n) == p_vectors) call write_length(node(n)%child)
      if (prepared_kind(n) == p_address .or. prepared_kind(n) == p_value) call reject(node(n)%token, 'length not supported here')
      return
    end if
    select case (node(n)%kind)
    case (e_name)
      call write_symbol_length(node(n)%symbol)
    case (e_member)
      if (.not. is_box(node(n)%symbol)) call reject(node(n)%token, 'length not supported here')
      if (node(node(n)%child)%rank > 0) then         ! the same in each element
        call write_box(node(n)%child, .false.)
        call load_box_field(d_address, t_u64)
        call add_offset(symbol(node(n)%symbol)%place)
      else
        call write_component_address(n)
      end if
      call load_box_field(d_length, t_i32)
    case (e_parentheses, e_element, e_part, e_images)
      call write_length(node(n)%child)
    case (e_binary)
      if (node(n)%rank == 0) call fix_text(n)
      if (is_prepared(n)) then
        call load_local(prepared_place(n) + 8, t_i32)
      else                                           ! perhaps in front of the loop over the elements
        call write_length(node(n)%child)
        call write_length(node(node(n)%child)%next)
        call add_plain(o_add, t_i32)
      end if
    case (e_substring)
      first = part(node(node(n)%child)%next, 1)
      last = part(node(node(n)%child)%next, 2)
      call open_address(place)
      if (node(last)%kind == e_empty) call write_character_count(node(n)%child)
      if (node(last)%kind == e_empty) call convert(t_i32, t_i64)
      if (node(last)%kind /= e_empty) call write_as(last, t_i64)
      if (node(first)%kind /= e_empty) then
        call write_as(first, t_i64)
        call add_plain(o_subtract, t_i64)
        call add_number(o_add, t_i64, 1_int64)
      end if
      call scale_length(node(n)%type, t_i64)
      call add_plain(o_store, t_i64)
      call load_local(place, t_i64)
      call add_number(o_less, t_i64, 0_int64)
      call add_plain(o_if, t_i32)
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_else, t_none)
      call load_local(place, t_i32)
      call add_plain(o_end, t_none)
    case (e_constructor)
      call prepare(n)
      call write_length(n)
    case (e_call)
      if (node(n)%rank > 0 .and. (index_place <= 0 .or. .not. symbol(interface_or(node(n)%symbol))%is_elemental)) then
        call prepare(n)
        call write_length(n)
      else
        call fix_text(n)
        call load_local(prepared_place(n) + 8, t_i32)
      end if
    case default
      if (keeps_length(n)) then
        call write_length(first_argument(n))
      else
        call fix_text(n)
        if (.not. is_prepared(n)) call reject(node(n)%token, 'length not supported here')
        call load_local(prepared_place(n) + 8, t_i32)
      end if
    end select
  end subroutine write_length

  function keeps_length(n) result(answer)            ! a function whose texts are as long as those of its first argument
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_intrinsic) return
    select case (intrinsic(node(n)%symbol)%rule)
    case (i_reshape, i_spread, i_pack, i_unpack, i_transpose, i_cshift, i_eoshift)
      answer = .true.
    end select
  end function keeps_length

  subroutine write_symbol_length(s)                  ! i32
    integer, intent(in) :: s
    if (types(symbol(s)%type)%length >= 0) then
      call add(o_constant, t_i32, 0, bytes_of(symbol(s)%type))
    else if (object(s)%length >= 0) then
      call write_frame_place(object(s)%unit, object(s)%length)
      call add_plain(o_load, t_i32)
    else if (object(s)%is_box) then
      call write_home(s)
      call load_box_field(d_length, t_i32)
    else if (object(s)%home == h_parameter) then
      call add(o_parameter, t_none, 0, object(s)%place - 1)
      call add_plain(o_load, t_i32)
    else if (types(symbol(s)%type)%length == l_assumed .and. symbol(s)%argument == 0) then
      call add(o_constant, t_i32, 0, 0_int64)        ! the result of another entry, which has no value here
    else
      call reject(symbol(s)%token, 'length not supported here')
    end if
  end subroutine write_symbol_length

  recursive subroutine list_pieces(n, piece, count)  ! of a // b // c
    integer, intent(in) :: n
    integer, intent(inout) :: piece(:)
    integer, intent(inout) :: count
    if (node(n)%kind == e_binary .and. .not. is_prepared(n)) then
      call list_pieces(node(n)%child, piece, count)
      call list_pieces(node(node(n)%child)%next, piece, count)
    else if (node(n)%kind == e_parentheses .and. .not. is_prepared(n)) then
      call list_pieces(node(n)%child, piece, count)
    else
      if (count == size(piece)) call reject(node(n)%token, 'expression too long')
      count = count + 1
      piece(count) = n
    end if
  end subroutine list_pieces

  recursive subroutine write_join(n, place)          ! place: of address and length
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    integer :: piece(1000)
    integer(int64) :: cursor, memory, fixed
    integer :: count, i
    count = 0
    call list_pieces(n, piece, count)
    fixed = 0
    do i = 1, count
      if (node(piece(i))%kind /= e_literal) call save_text(piece(i))
      fixed = fixed + max(bytes_of(node(piece(i))%type), 0_int64)
    end do
    call add(o_local, t_none, 0, place + 8)
    call add(o_constant, t_i64, 0, fixed)
    do i = 1, count
      if (types(node(piece(i))%type)%length >= 0) cycle
      call write_length(piece(i))
      call convert(t_i32, t_i64)
      call add_plain(o_add, t_i64)
    end do
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, place)
    if (bytes_of(node(n)%type) >= 0 .and. bytes_of(node(n)%type) <= 256) then
      call reserve_local(bytes_of(node(n)%type), 8, memory)
      call add(o_local, t_none, 0, memory)
    else
      call load_local(place + 8, t_i64)
      call take()
    end if
    call add_plain(o_store, t_u64)
    call open_address(cursor)
    call load_local(place, t_u64)
    call add_plain(o_store, t_u64)
    do i = 1, count
      call load_local(cursor, t_u64)
      if (is_one_character(piece(i))) then
        call write_character(piece(i))
        call add_plain(o_store, character_type(n))
      else
        call write_text_address(piece(i))
        call write_length(piece(i))
        call convert(t_i32, t_u64)
        call add_plain(o_copy_memory, t_none)
      end if
      if (i == count) exit
      call add(o_local, t_none, 0, cursor)
      call load_local(cursor, t_u64)
      call write_length(piece(i))
      call convert(t_i32, t_u64)
      call add_plain(o_add, t_u64)
      call add_plain(o_store, t_u64)
    end do
  end subroutine write_join

  recursive subroutine save_text(n)                  ! also a prepared element of an array: its address and length once
    integer, intent(in) :: n
    if (.not. is_prepared(n)) call save_value(n)
  end subroutine save_text

  recursive subroutine write_text_intrinsic(n, place)
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    integer(int64) :: other
    integer :: slot(12)
    integer :: a, i, s, number
    call fill_intrinsic_slots(n, slot)
    a = slot(1)
    number = intrinsic(node(n)%symbol)%rule
    select case (number)
    case (i_trim)
      call store_text(a, place)
      call add(o_local, t_none, 0, place + 8)
      call load_local(place, t_u64)
      call load_local(place + 8, t_i32)
      call call_trimmed(a)
      call add_plain(o_store, t_i32)
    case (i_merge)
      call save_choices(a, (slot(2)))
      call write_condition(slot(3))
      call open_block(o_if)
      call store_text(a, place)
      call add_plain(o_else, t_none)
      call store_text(slot(2), place)
      call close_block()
      if (checks_bounds) call check_choice(a, (slot(2)))
    case (i_min, i_max)
      call store_text(a, place)
      i = node(node(node(n)%child)%next)%next
      do while (i > 0)
        if (node(i)%kind == e_empty) then
          i = node(i)%next
          cycle
        end if
        call reserve_local(32_int64, 8, other)
        call store_text(i, other)
        call load_local(place, t_u64)
        call load_local(place + 8, t_i32)
        call load_local(other, t_u64)
        call load_local(other + 8, t_i32)
        call call_comparison(a)
        if (number == i_min) call add_number(o_less, t_i32, 0_int64)
        if (number == i_max) call add_number(o_greater, t_i32, 0_int64)
        call open_block(o_if)
        call add(o_local, t_none, 0, place)
        call add(o_local, t_none, 0, other)
        call add(o_constant, t_u64, 0, 16_int64)
        call add_plain(o_copy_memory, t_none)
        call close_block()
        i = node(i)%next
      end do
      call fill_to_longest(n, place)
    case (i_transfer)
      call write_transfer(n, slot, place)
    case (i_maxval, i_minval, i_reduce)
      call write_reduction(n, slot, number, -1_int64, place)
    case default
      if (number == i_repeat) call check_copies(slot(2))
      if (a == 0) call add_library_name(n, s)
      if (a > 0) call find_library(n, a, s)
      call write_library_call(s, slot, intrinsic(node(n)%symbol)%count, place)
    end select
  end subroutine write_text_intrinsic

  recursive subroutine check_copies(n)               ! the number of them that repeat gets, once
    integer, intent(in) :: n
    integer(int64) :: number, value
    logical :: is_known
    call find_value(n, value, is_known)
    if (is_known) return
    call save_value(n)
    call open_address(number)
    call write_as(n, t_i64)
    call add_plain(o_store, t_i64)
    call load_local(number, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call open_block(o_if)
    call open_report(node(n)%token)
    call add_report('Argument NCOPIES of REPEAT intrinsic is negative (its value is ')
    call add_marked_number(1)
    call add_report(')')
    call stop_with_numbers(number, number)
    call close_block()
  end subroutine check_copies

  ! The text at this place, chosen by min or max, gets blanks up to the length of the longest argument
  recursive subroutine fill_to_longest(n, place)
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    integer(int64) :: longest, filled
    integer :: a, first, name
    logical :: is_equal
    first = node(node(n)%child)%next
    is_equal = types(node(first)%type)%length >= 0
    a = node(first)%next
    do while (a > 0)
      if (node(a)%kind == e_empty) then              ! an absent argument
        a = node(a)%next
        cycle
      end if
      if (types(node(a)%type)%length /= types(node(first)%type)%length) is_equal = .false.
      a = node(a)%next
    end do
    if (is_equal) return
    call open_value(longest, t_i32)
    call write_length(first)
    a = node(first)%next
    call add_plain(o_store, t_i32)
    do while (a > 0)
      if (node(a)%kind == e_empty) then
        a = node(a)%next
        cycle
      end if
      call load_local(longest, t_i32)
      call write_length(a)
      call add_plain(o_less, t_i32)
      call open_block(o_if)
      call add(o_local, t_none, 0, longest)
      call write_length(a)
      call add_plain(o_store, t_i32)
      call close_block()
      a = node(a)%next
    end do
    call load_local(place + 8, t_i32)
    call load_local(longest, t_i32)
    call add_plain(o_less, t_i32)
    call open_block(o_if)
    call open_address(filled)
    call load_local(longest, t_i32)
    call convert(t_i32, t_i64)
    call take()
    call add_plain(o_store, t_u64)
    call add(o_constant, t_i32, 0, 1_int64)
    call load_local(place, t_u64)
    call load_local(place + 8, t_i32)
    call load_local(filled, t_u64)
    call load_local(longest, t_i32)
    name = n_assign
    if (types(node(n)%type)%kind == 4) name = n_assign_wide
    call add(o_call, t_none, name, 5_int64)
    call add(o_local, t_none, 0, place)
    call load_local(filled, t_u64)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, place + 8)
    call load_local(longest, t_i32)
    call add_plain(o_store, t_i32)
    call close_block()
  end subroutine fill_to_longest

  ! ------ Values in memory

  function gives_pointer(n) result(answer)           ! a call whose result is a pointer to a number
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_call .or. node(n)%rank > 0 .or. is_prepared(n)) return
    if (types(node(n)%type)%base == b_character .or. types(node(n)%type)%base == b_derived) return
    if (types(node(n)%type)%is_class .or. symbol(node(n)%symbol)%kind == s_intrinsic) return
    if (symbol(interface_or(node(n)%symbol))%result == 0) return
    answer = result_form(interface_or(node(n)%symbol)) == f_box
  end function gives_pointer

  recursive subroutine write_pointed_address(n)
    integer, intent(in) :: n
    integer(int64) :: place
    call reserve_local(result_bytes(n), 8, place)
    call write_call(n, place)
    call load_local(place, t_u64)
  end subroutine write_pointed_address

  recursive subroutine write_reference(n)            ! an address, for an expression that of a copy
    integer, intent(in) :: n
    integer(int64) :: place
    integer :: type
    if (is_prepared(n) .or. is_designator(n)) then
      call write_address(n)
      return
    end if
    if (is_chosen_variable(n)) then
      call write_chosen_reference(node(n)%child)
      return
    end if
    if (is_procedure_value(n)) then
      if (types(node(n)%type)%base == b_procedure) then
        call write_closure(n)
        return
      end if
    end if
    type = node(n)%type
    if (types(type)%base == b_character) then
      call write_text_address(n)
    else if (gives_pointer(n)) then
      call write_pointed_address(n)
    else if (types(type)%base == b_complex) then
      call reserve_local(bytes_of(type), 8, place)
      call write_complex(n, ir_type(type), place)
      call add(o_local, t_none, 0, place)
    else if (is_value_type(type)) then
      call open_value(place, ir_type(type))
      call write_value(n)
      call add_plain(o_store, ir_type(type))
      call add(o_local, t_none, 0, place)
    else
      call write_derived(n)
    end if
  end subroutine write_reference

  recursive subroutine write_derived(n)              ! the address of a value of a derived type
    integer, intent(in) :: n
    integer :: slot(12), procedure_symbol, i
    integer(int64) :: place, choices
    if (is_prepared(n) .or. is_designator(n)) then
      call write_address(n)
      return
    end if
    select case (node(n)%kind)
    case (e_parentheses)
      call write_derived(node(n)%child)
      return
    case (e_choice)
      call write_chosen_address(node(n)%child)
      return
    case (e_call)
      call reserve_local(result_bytes(n), 8, place)
      call write_call(n, place)
      if (result_form(interface_or(node(n)%symbol)) == f_box) then
        call load_local(place, t_u64)
        return
      end if
    case (e_structure)
      call reserve_local(bytes_of(node(n)%type), 8, place)
      call write_structure(n, place)
    case (e_name)                                    ! c_null_ptr, ieee_inexact
      call reserve_local(8_int64, 8, place)
      call set_local(place, t_i64, symbol(node(n)%symbol)%value)
    case (e_intrinsic)
      call fill_intrinsic_slots(n, slot)
      if (intrinsic(node(n)%symbol)%rule == i_merge) then
        do i = 1, 2                                  ! both functions are called
          if (i == 1) call reserve_local(16_int64, 8, choices)
          if (node(slot(i))%kind /= e_call .or. is_prepared(slot(i))) cycle
          call add(o_local, t_none, 0, choices + 8*(i - 1))
          call write_derived(slot(i))
          call add_plain(o_store, t_u64)
        end do
        call write_condition(slot(3))
        call add_plain(o_if, t_u64)
        do i = 1, 2
          if (i == 2) call add_plain(o_else, t_none)
          if (node(slot(i))%kind /= e_call .or. is_prepared(slot(i))) then
            call write_derived(slot(i))
          else
            call load_local(choices + 8*(i - 1), t_u64)
          end if
        end do
        call add_plain(o_end, t_none)
        return
      end if
      call reserve_local(bytes_of(node(n)%type), 8, place)
      if (intrinsic(node(n)%symbol)%rule == i_transfer) then
        call write_transfer(n, slot, place)
      else if (intrinsic(node(n)%symbol)%rule == i_reduce) then
        call write_reduction(n, slot, i_reduce, -1_int64, place)
      else if (is_named(n, 'c_loc')) then
        call add(o_local, t_none, 0, place)
        if (node(slot(1))%rank > 0 .and. (node(slot(1))%kind == e_part .or. node(slot(1))%kind == e_element .or. &
                                          node(slot(1))%kind == e_member .or. node(slot(1))%kind == e_call)) then
          call write_box(slot(1), .false.)
          call load_box_field(d_address, t_u64)
        else
          call write_reference(slot(1))
        end if
        call add_plain(o_store, t_u64)
      else if (is_named(n, 'get_team')) then
        call add(o_local, t_none, 0, place)
        if (slot(1) > 0) call write_as(slot(1), t_i64)
        if (slot(1) == 0) call add(o_constant, t_i64, 0, -1_int64)
        call add(o_call, t_i64, n_get_team, 1_int64)
        call add_plain(o_store, t_i64)
      else if (is_named(n, 'c_funloc')) then
        if (.not. is_linked) then
          procedure_symbol = node(slot(1))%symbol
          if (node(slot(1))%kind /= e_name .or. procedure_symbol <= 0) &
            call reject(node(slot(1))%token, 'native c_funloc requires a named procedure')
          if (symbol(procedure_symbol)%kind == s_generic) procedure_symbol = symbol(procedure_symbol)%result
          if (is_internal(procedure_symbol) .or. symbol(procedure_symbol)%is_procedure .or. &
              symbol(procedure_symbol)%argument > 0) &
            call reject(node(slot(1))%token, 'native c_funloc requires a procedure without a host context')
        end if
        call add(o_local, t_none, 0, place)
        call write_closure(slot(1))
        if (is_linked) call add(o_call, t_u64, n_c_address, 1_int64)
        if (.not. is_linked) call add_plain(o_load, t_u64)
        call add_plain(o_store, t_u64)
      else
        call write_library_intrinsic(n, slot, place)
      end if
    case default
      call reject(node(n)%token, 'not supported here')
    end select
    call add(o_local, t_none, 0, place)
  end subroutine write_derived

  recursive function is_chosen_variable(n) result(answer)        ! (a ? b : c) with variables, which an argument can change
    integer, intent(in) :: n
    logical :: answer
    integer :: value
    answer = .false.
    if (node(n)%kind /= e_choice .or. node(n)%rank /= 0) return
    if (types(node(n)%type)%base == b_character) return
    value = node(node(n)%child)%next
    answer = .true.
    do while (value > 0)
      if (.not. is_designator(value)) answer = .false.
      if (node(value)%type /= node(n)%type) answer = .false.
      value = node(value)%next
      if (value > 0) then
        if (node(value)%next > 0) value = node(value)%next
      end if
    end do
  end function is_chosen_variable

  recursive subroutine write_chosen_reference(condition)
    integer, intent(in) :: condition
    integer :: value
    value = node(condition)%next
    call write_condition(condition)
    call add_plain(o_if, t_u64)
    call write_reference(value)
    call add_plain(o_else, t_none)
    if (node(node(value)%next)%next > 0) call write_chosen_reference(node(value)%next)
    if (node(node(value)%next)%next == 0) call write_reference(node(value)%next)
    call add_plain(o_end, t_none)
  end subroutine write_chosen_reference

  recursive subroutine write_chosen_address(condition)
    integer, intent(in) :: condition
    integer :: value
    value = node(condition)%next
    call write_condition(condition)
    call add_plain(o_if, t_u64)
    call write_derived(value)
    call add_plain(o_else, t_none)
    if (node(node(value)%next)%next > 0) call write_chosen_address(node(value)%next)
    if (node(node(value)%next)%next == 0) call write_derived(node(value)%next)
    call add_plain(o_end, t_none)
  end subroutine write_chosen_address

  subroutine clear(place, bytes)                     ! local memory
    integer(int64), intent(in) :: place, bytes
    call add(o_local, t_none, 0, place)
    call add(o_constant, t_u64, 0, bytes)
    call add_plain(o_clear_memory, t_none)
  end subroutine clear

  function ends_later(type) result(answer)           ! the result of a function has a final procedure, or could have one
    integer, intent(in) :: type
    logical :: answer
    answer = types(type)%is_class
    if (.not. answer) answer = has_final(type)
  end function ends_later

  function is_temporary(n) result(answer)            ! a value of a derived type that nobody else has
    integer, intent(in) :: n
    logical :: answer
    integer :: s
    answer = node(n)%kind == e_structure
    if (node(n)%kind == e_call) then
      s = interface_or(node(n)%symbol)
      answer = .true.
      if (symbol(s)%result > 0) answer = .not. symbol(symbol(s)%result)%is_pointer
      if (answer) answer = .not. ends_later(node(n)%type)
    end if
  end function is_temporary

  recursive subroutine write_structure(n, place)     ! t(...) into local memory
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    integer :: component(1000)
    integer :: count, a, value, number, s, i, type
    integer(int64) :: address
    type = node(n)%symbol
    if (symbol(type)%is_fixed) call reject(node(n)%token, 'enumeration not supported here')
    if (has_start(node(n)%type)) then
      call open_address(address)
      call add(o_local, t_none, 0, place)
      call add_plain(o_store, t_u64)
      call write_new_object(node(n)%type, address, node(node(n)%child)%child)
    end if
    count = 0
    call list_components(type, component, count)
    number = 0
    a = node(node(n)%child)%next
    do while (a > 0)
      value = a
      if (node(a)%kind == e_named) then
        value = node(a)%child
        s = find_component(type, token(node(a)%token)%value)
        do i = 1, count
          if (component(i) == s) number = i
        end do
      else if (count == 0) then                      ! u(t()) with types without components
        a = node(a)%next
        cycle
      else
        number = number + 1
        do while (symbol(component(number))%is_fixed)          ! a parameter of the type
          number = number + 1
        end do
        s = component(number)
        if (number == 1 .and. is_parent_value(value, type, symbol(s)%type)) then
          call open_address(address)
          call add(o_local, t_none, 0, place)
          call add_plain(o_store, t_u64)
          call store_value(address, node(value)%type, 0_int64, value, .true.)
          number = 0
          do i = 1, count
            if (is_component_of(component(i), types(node(value)%type)%symbol)) number = i
          end do
          a = node(a)%next
          cycle
        end if
      end if
      call open_address(address)
      call add(o_local, t_none, 0, place + symbol(s)%place)
      call add_plain(o_store, t_u64)
      call widen_box(s, address)
      if (symbol(s)%is_allocatable .and. may_be_empty(value, 0)) then         ! without a value the component has none
        call write_box_address(value)
        call load_box_field(d_address, t_u64)
        call add_number(o_not_equal, t_u64, 0_int64)
        call open_block(o_if)
        call store_start(s, address, value)
        call close_block()
      else
        call store_start(s, address, value)
      end if
      if (.not. is_null(value)) call narrow_box(s, address)
      a = node(a)%next
    end do
  end subroutine write_structure

  function is_named_trim(n) result(answer)           ! its value is the beginning of the argument
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind == e_intrinsic) answer = node(n)%symbol == i_trim
  end function is_named_trim

  function is_parent_value(value, type, first) result(answer)    ! t(parent(1, 2), 3)
    integer, intent(in) :: value, type, first        ! first: type of the first component
    logical :: answer
    integer :: own
    answer = .false.
    if (types(node(value)%type)%base /= b_derived) return
    own = types(node(value)%type)%symbol
    if (types_fit(node(value)%type, first)) return
    if (symbol(type)%parent > 0) answer = is_extension(symbol(type)%parent, own)
  end function is_parent_value

  ! The first value of a variable or component. address: place of the address of what stands at its home
  recursive subroutine store_start(s, address, value)
    integer, intent(in) :: s, value
    integer(int64), intent(in) :: address
    type(nest_record) :: nest
    integer(int64) :: cursor, bytes
    integer :: before
    if (symbol(s)%is_procedure .and. symbol(s)%kind == s_component .and. .not. is_null(value)) then
      call store_packed(address, value)
    else if (symbol(s)%is_procedure) then
      call load_local(address, t_u64)
      if (is_null(value)) then
        call add(o_constant, t_u64, 0, variable_bytes(s))
        call add_plain(o_clear_memory, t_none)
      else
        call write_closure(value)
        call add(o_constant, t_u64, 0, closure_bytes)
        call add_plain(o_copy_memory, t_none)
      end if
    else if (is_null(value)) then
      return                                         ! the template has it
    else if (symbol(s)%is_pointer) then
      call store_pointer(address, value, symbol(s)%rank, types(symbol(s)%type)%is_class)
    else if (symbol(s)%is_optional) then
      call store_automatic(address, s, value)
    else if (symbol(s)%is_allocatable) then
      call store_allocatable(address, s, 0, value)
    else if (symbol(s)%rank == 0) then
      call store_value(address, symbol(s)%type, constant_length(symbol(s)%type), value, .true.)
    else
      if (bytes_of(symbol(s)%type) < 0) call reject(node(value)%token, 'length not supported here')
      before = prepared_count
      bytes = bytes_of(symbol(s)%type)
      call prepare(value)
      call open_address(cursor)
      call load_local(address, t_u64)
      call add_plain(o_store, t_u64)
      if (node(value)%rank > 0) then
        call open_nest(value, node(value)%rank, nest)
      else
        nest%rank = 1
        nest%outer_index = index_place
        call reserve_local(8_int64, 8, nest%index)
        call reserve_local(8_int64, 8, nest%extent)
        call set_local(nest%extent, t_i64, symbol(s)%elements)
        call open_loops(nest)
      end if
      call store_value(cursor, symbol(s)%type, constant_length(symbol(s)%type), value, .true.)
      call change_local(cursor, t_u64, o_add, bytes)
      call close_nest(nest)
      call forget(before)
    end if
  end subroutine store_start

  ! Values for a component whose size a len parameter gives. Its memory is there
  recursive subroutine store_automatic(to, s, value)
    integer(int64), intent(in) :: to
    integer, intent(in) :: s, value
    type(nest_record) :: nest
    integer(int64) :: cursor, length
    integer :: before, k
    before = prepared_count
    call prepare(value)
    length = constant_length(symbol(s)%type)
    if (types(symbol(s)%type)%base == b_character .and. types(symbol(s)%type)%length < 0) then
      call open_address(cursor)
      call load_local(to, t_u64)
      call load_box_field(d_length, t_i64)
      call add_plain(o_store, t_i64)
      length = local_length(cursor)
    end if
    nest%rank = symbol(s)%rank
    nest%outer_index = index_place
    call reserve_local(8_int64*max(nest%rank, 1), 8, nest%extent)
    call reserve_local(8_int64*max(nest%rank, 1), 8, nest%index)
    do k = 1, nest%rank
      call add(o_local, t_none, 0, nest%extent + 8*(k - 1))
      call load_local(to, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_plain(o_store, t_i64)
    end do
    call open_loops(nest)
    call open_address(cursor)
    call write_box_element(to, nest%rank)
    call add_plain(o_store, t_u64)
    call store_value(cursor, symbol(s)%type, length, value, .true.)
    call close_nest(nest)
    call forget(before)
  end subroutine store_automatic

  ! One value as one of this type to the address at a place in local memory. length: see constant_length and local_length.
  ! is_new: there is nothing yet whose memory has to be given back
  recursive subroutine store_value(to, type, length, n, is_new)
    integer(int64), intent(in) :: to, length
    integer, intent(in) :: type, n
    logical, intent(in) :: is_new
    integer(int64) :: x
    integer :: before, t, name
    select case (types(type)%base)
    case (b_integer, b_logical, b_real)
      call load_local(to, t_u64)
      call write_as(n, ir_type(type))
      call add_plain(o_store, ir_type(type))
    case (b_complex)
      t = ir_type(type)
      call reserve_local(32_int64, 8, x)
      call write_complex(n, t, x)
      call load_local(to, t_u64)
      call add(o_local, t_none, 0, x)
      call add(o_constant, t_u64, 0, bytes_of(type))
      call add_plain(o_copy_memory, t_none)
    case (b_character)
      if (length == types(type)%kind .and. is_one_character(n) .and. types(node(n)%type)%kind == types(type)%kind) then
        call load_local(to, t_u64)
        call write_character(n)
        call add_plain(o_store, character_type(n))
        return
      end if
      name = n_assign
      if (types(type)%kind == 4) name = n_assign_wide
      before = prepared_count
      if (types(node(n)%type)%kind /= types(type)%kind) then
        call add(o_constant, t_i32, 0, 1_int64)
        call write_text_of_kind(n, types(type)%kind)
        call load_local(to, t_u64)
        call write_known_length(length)
        call add(o_call, t_none, name, 5_int64)
        call forget(before)
        return
      end if
      call fix_text(n)
      if (is_new .or. is_prepared(n) .and. .not. is_designator(n) .and. .not. is_named_trim(n) .or. node(n)%kind == e_literal) then
        call add(o_constant, t_i32, 0, 1_int64)      ! can be copied from its beginning
      else
        call load_local(to, t_u64)
        call write_text_address(n)
        call add_plain(o_less_equal, t_u64)
      end if
      call write_text_address(n)
      call write_length(n)
      call load_local(to, t_u64)
      call write_known_length(length)
      call add(o_call, t_none, name, 5_int64)
      call forget(before)
    case (b_derived)
      if (.not. is_new) then
        if (has_assigned_part(type)) then
          call assign_by_parts(to, type, n)
          return
        end if
      end if
      if (.not. has_allocatable(type) .and. (is_new .or. .not. needs_free(type))) then
        call load_local(to, t_u64)
        call write_derived(n)
        call add(o_constant, t_u64, 0, bytes_of(type))
        call add_plain(o_copy_memory, t_none)
        return
      end if
      call reserve_local(bytes_of(type), 8, x)
      call store_own_copy(n, type, x)
      if (.not. is_new) then
        call request_type(r_free, type, name)
        call load_local(to, t_u64)
        call add(o_call, t_none, name, 1_int64)
      end if
      call load_local(to, t_u64)
      call add(o_local, t_none, 0, x)
      call add(o_constant, t_u64, 0, bytes_of(type))
      call add_plain(o_copy_memory, t_none)
    case default
      call reject(node(n)%token, 'type not supported here')
    end select
  end subroutine store_value

  recursive subroutine store_own_copy(n, type, x)    ! what the components have belongs to the object at x
    integer, intent(in) :: n, type
    integer(int64), intent(in) :: x
    integer :: name
    logical :: is_moved
    call add(o_local, t_none, 0, x)
    call write_derived(n)
    is_moved = is_temporary(n)
    if (is_prepared(n) .and. index_place > 0 .and. node(n)%rank == 0) is_moved = .false.       ! one value for many elements
    if (is_prepared(n) .and. n == moved_node) is_moved = .true.
    if (is_moved .or. .not. has_allocatable(type)) then
      call add(o_constant, t_u64, 0, bytes_of(type))
      call add_plain(o_copy_memory, t_none)
    else
      call request_type(r_copy, type, name)        ! to and from are in the order of its last parameters
      call add(o_call, t_none, name, 2_int64)
    end if
  end subroutine store_own_copy

  recursive subroutine assign_by_parts(to, type, n)  ! see assigned_parts
    integer(int64), intent(in) :: to
    integer, intent(in) :: type, n
    integer(int64) :: x
    integer :: name
    call reserve_local(bytes_of(type), 8, x)
    call store_own_copy(n, type, x)
    if (.not. without_final) call request_type(r_assign, type, name)
    if (without_final) call request_type(r_assign_new, type, name)
    call load_local(to, t_u64)
    call add(o_local, t_none, 0, x)
    call add(o_call, t_none, name, 2_int64)
    if (.not. has_allocatable(type)) return
    call request_type(r_free_parts, type, name)
    call add(o_local, t_none, 0, x)
    call add(o_call, t_none, name, 1_int64)
  end subroutine assign_by_parts

  ! ------ Calls

  function interface_or(s) result(p)                 ! the procedure with arguments and result, s itself if none is known
    integer, intent(in) :: s
    integer :: p
    p = interface_of(s)
    if (p == 0) p = s
    if (symbol(p)%kind == s_intrinsic) call find_specific(p)       ! procedure(iabs), pointer :: p, or as a specific of a generic
  end function interface_or

  ! The actual argument for each dummy argument, 0: missing. object: of a%b(...), 0: none
  subroutine fill_slots(first, s, p, object, slot)
    integer, intent(in) :: first, s, p, object
    integer, intent(inout) :: slot(:)
    integer :: a, i, place, number
    do i = 1, symbol(p)%arguments
      slot(i) = 0
    end do
    if (object > 0 .and. .not. symbol(s)%has_no_pass) slot(pass_place(s, p)) = object
    number = 0
    a = first
    do while (a > 0)
      if (node(a)%kind == e_named) then
        place = dummy_number(p, token(node(a)%token)%value)
        slot(place) = node(a)%child
      else
        number = number + 1
        if (slot(number) == object .and. object > 0) number = number + 1
        slot(number) = a
      end if
      a = node(a)%next
    end do
  end subroutine fill_slots

  function pass_place(s, p) result(place)            ! number of the argument that gets the object
    integer, intent(in) :: s, p
    integer :: place
    place = 1
    if (symbol(s)%pass > 0) place = dummy_number(p, symbol(s)%pass)
  end function pass_place

  ! place: of the memory for a result that is no single value. -1: the value is wanted on the stack
  recursive subroutine write_call(n, place)
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    call write_call_of(n, node(n)%symbol, node(n)%child, node(node(n)%child)%next, place)
  end subroutine write_call

  ! head: the name or a%b, 0 for an assignment that a program defines. first: the first argument
  recursive subroutine write_call_of(n, s, head, first, place)
    integer, intent(in) :: n, s, head, first
    integer(int64), intent(in) :: place
    integer, parameter :: argument_limit = 250
    integer :: slot(argument_limit)
    integer(int64) :: result, closure
    integer :: p, object, form, count, type, first_pack, table_number, name
    logical :: is_direct, is_member, is_array_element, gives_length
    if (symbol(s)%kind == s_unknown) call reject(node(n)%token, 'module interface is missing for this name')
    if (symbol(s)%is_external .and. is_system_call(symbol(s)%name)) then
      call write_system_call(symbol(s)%name, first)
      return
    end if
    if (symbol(s)%name == 0 .and. symbol(s)%kind == s_function) then       ! two values of an intrinsic module: a number each
      call write_reference(first)
      call add_plain(o_load, t_i64)
      call write_reference(node(first)%next)
      call add_plain(o_load, t_i64)
      if (symbol(s)%value == 0) call add_plain(o_equal, t_i64)
      if (symbol(s)%value /= 0) call add_plain(o_not_equal, t_i64)
      return
    end if
    p = interface_or(s)
    if (symbol(s)%argument > 0 .and. symbol(p)%arguments < 0) call describe_arguments(-s, first)
    if (symbol(s)%address > 0 .and. symbol(p)%arguments < 0) call describe_arguments(-p, first)
    if (symbol(p)%arguments > argument_limit) call reject(node(n)%token, 'too many arguments')
    is_member = .false.
    if (head > 0) is_member = node(head)%kind == e_member
    object = 0
    if (is_member) object = node(head)%child
    if (symbol(p)%arguments >= 0) call fill_slots(first, s, p, object, slot)
    table_number = 0
    closure = -1
    if (symbol(s)%kind == s_binding) then
      if (object == 0) object = slot(pass_place(s, p))         ! an operator
      if (types(node(object)%type)%is_class) then
        table_number = binding_number(s)
        if (.not. is_designator(object)) call save_value(object)         ! its table and its value are needed
      else if (symbol(s)%is_deferred) then
        call reject(node(n)%token, 'the procedure is deferred')
      end if
    else if (symbol(s)%is_procedure .or. symbol(s)%argument > 0) then
      call open_address(closure)
      if (is_member) call write_closure(head)
      if (.not. is_member) call write_home(s)
      call add_plain(o_store, t_u64)
    else if (symbol(s)%kind /= s_intrinsic) then
      p = s
    end if
    if (symbol(p)%kind == s_intrinsic) call reject(node(n)%token, 'not supported here')
    is_direct = closure < 0 .and. .not. takes_addresses(p) .and. symbol(p)%arguments >= 0
    if (table_number > 0) is_direct = .true.          ! its table has entries that take values
    form = result_form(p)
    if (n > 0 .and. symbol(p)%arguments < 0) then    ! called as a subroutine, whatever type its name could have
      if (node(n)%type == 0) form = f_none
    end if
    result = place
    if (form > f_value .and. place < 0) call reserve_local(result_bytes(n), 8, result)
    if (form == f_box) call give_memory(p, result)
    if (form == f_box) then
      gives_length = symbol(p)%result == 0 .or. is_length_given(p)
      if (symbol(p)%is_external .and. types(symbol(p)%type)%length >= 0) gives_length = .true. ! its result can be character(*)
      if (gives_length) call give_length(p, closure, result)
    end if
    first_pack = packs
    count = 0
    if (symbol(p)%arguments > 1) call save_in_order(scope(symbol(p)%inner)%first, symbol(p)%arguments, slot)
    if (closure >= 0) then
      call load_local(closure, t_u64)
      call load_box_field(8, t_u64)
      count = 1
    else if (is_internal(p)) then
      call write_link(p)
      count = 1
    end if
    if (symbol(p)%arguments >= 0) then
      if (symbol(p)%arguments > 0) &
        call write_arguments(scope(symbol(p)%inner)%first, 1, symbol(p)%arguments, slot, is_direct, count)
    else
      call write_references(first, count)
    end if
    if (form > f_value) then
      call pass_result(p, form, result)
      count = count + 1
    end if
    type = t_none
    if (form == f_value) type = ir_type(symbol(p)%type)
    if (closure >= 0) then
      call load_local(closure, t_u64)
      call add_plain(o_load, t_u64)
      call note_sparing(p, slot, packs > first_pack)
      call add(o_call_address, type, 0, int(count, int64))
    else if (table_number > 0) then
      call write_table(object)
      call note_object(3, 0_int64)
      call load_box_field(table_bytes + 8*(table_number - 1), t_u64)
      call note_sparing(p, slot, packs > first_pack)
      call name_candidates(types(node(object)%type)%symbol, table_number, type, count)
      call add(o_call_address, type, 0, int(count, int64))
    else
      name = int(symbol(p)%place)
      if (symbol(p)%arguments < 0) then
        call describe_arguments(p, first)
        if (is_linked) call name_shape(p, name)
      end if
      call note_call(p, count)
      call note_sparing(p, slot, packs > first_pack)
      call add(o_call, type, name, int(count, int64))
    end if
    call copy_back(first_pack)
    is_array_element = .false.
    if (n > 0) is_array_element = node(n)%rank > 0 .and. index_place > 0
    if (form > f_value .and. symbol(p)%result > 0 .and. (n == 0 .or. n /= gathered_node)) then
      if (.not. symbol(symbol(p)%result)%is_pointer .and. types(symbol(p)%type)%base == b_derived) then
        if (ends_later(symbol(p)%type)) call end_result_later(symbol(p)%type, symbol(symbol(p)%result)%rank, form, result, &
                                                               is_array_element)
      end if
    end if
    if (form > f_value .and. place < 0) then         ! a pointer to a single value
      call load_local(result, t_u64)
      call add_plain(o_load, ir_type(node(n)%type))
    end if
    if (form /= f_value .or. n == 0) return
    if (node(n)%type <= 0) return
    if (.not. is_value_type(node(n)%type) .or. .not. is_value_type(symbol(p)%type)) return
    count = ir_type(node(n)%type)                    ! what the caller expects of an external function can differ
    if (count /= type) call convert(type, count)
  end subroutine write_call_of

  ! What the call of p that follows leaves alone: variables of this procedure without the attribute target that it does not get, and
  ! descriptors, if it is pure and gets none that it could change. A pure one then only changes the objects that it gets
  subroutine note_sparing(p, slot, has_copies)
    integer, intent(in) :: p, slot(:)
    logical, intent(in) :: has_copies                ! of arguments
    integer, parameter :: most = 12
    integer :: e, d, k, form, a, objects, object(most)
    logical :: is_clear, is_complete
    if (is_library .or. symbol(p)%arguments < 0 .or. symbol(p)%is_bound .or. symbol(p)%is_external) return
    form = result_form(p)
    is_clear = symbol(p)%is_pure
    if (is_clear .and. form > f_value) is_clear = form /= f_box .and. .not. is_open_type(p)
    is_complete = is_clear .and. form <= f_value .and. .not. has_copies
    objects = 0
    e = 0
    if (symbol(p)%arguments > 0) e = scope(symbol(p)%inner)%first
    do k = 1, symbol(p)%arguments
      d = entry(e)%symbol
      e = entry(e)%next
      if (symbol(d)%is_asynchronous .or. symbol(d)%is_volatile) return
      if (symbol(d)%intent == intent_in .or. symbol(d)%is_value .or. symbol(d)%is_procedure) cycle
      if (symbol(d)%is_allocatable .or. symbol(d)%is_pointer .or. is_open_type(d)) is_clear = .false.
      a = slot(k)
      if (a == 0 .or. .not. is_complete) cycle
      if (node(a)%kind == e_named) a = node(a)%child
      objects = min(objects + 1, most)
      object(objects) = 0
      if (is_designator(a)) object(objects) = object_of(a)
      is_complete = object(objects) /= 0 .and. objects < most
      if (is_complete) is_complete = unit_of_object(object(objects)/4) == 0 .or. unit_of_object(object(objects)/4) == this_unit
    end do
    if (.not. is_clear) then
      call add(o_spares, t_none, 0, 0_int64)
    else if (.not. is_complete) then
      call add(o_spares, t_none, 0, 1_int64)
    else
      call add(o_spares, t_none, 0, 2_int64)
      do k = 1, objects
        call add(o_changes, t_none, 0, int(object(k), int64))
      end do
    end if
  end subroutine note_sparing

  function is_open_type(s) result(answer)            ! a value of s can have parts with a descriptor
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%type <= 0
    if (.not. answer) answer = has_pointer_part(symbol(s)%type) .or. has_allocatable(symbol(s)%type)
    if (symbol(s)%is_procedure) answer = .false.
  end function is_open_type

  subroutine describe_arguments(p, first)            ! for a library of which only the name is known. -s: for an argument s
    integer, intent(in) :: p, first
    integer :: n
    if (p < 0) then
      if (find_shape(p) > 0) return
      call note_shape(p)
    else
      call note_shape(int(symbol(p)%place))
    end if
    n = first
    do while (n > 0)
      if (node(n)%kind == e_alternate) then
        call add_shape('a')
      else if (node(n)%kind == e_passed_value) then
        call add_value_shape(node(n)%type)
      else if (types(node(n)%type)%base == b_procedure) then
        call add_shape('p')
      else if (types(node(n)%type)%base == b_character) then
        call add_shape('t')
      else
        call add_shape('a')
      end if
      n = node(n)%next
    end do
  end subroutine describe_arguments

  subroutine add_value_shape(type)                   ! %val(a): as an argument with value has it
    integer, intent(in) :: type
    integer :: number
    if (types(type)%base == b_complex) then
      if (types(type)%kind == 4) call add_shape('c')
      if (types(type)%kind /= 4) call add_shape('z')
      return
    end if
    number = ir_type(type)
    call add_shape('v')
    if (number > 9) call add_shape(achar(48 + number/10))
    call add_shape(achar(48 + mod(number, 10)))
  end subroutine add_value_shape

  subroutine write_link(s)                           ! the local memory of the procedure around an internal one
    integer, intent(in) :: s
    call write_frame_place(unit_scope(symbol(s)%scope), 0_int64)
  end subroutine write_link

  subroutine copy_back(first)                        ! arrays that were packed for a call
    integer, intent(in) :: first
    do while (packs > first)
      if (pack_chosen(packs) > 0) then
        call load_local(pack_chosen(packs), t_i32)
        call add_number(o_equal, t_i32, int(pack_number(packs), int64))
        call open_block(o_if)
      end if
      if (pack_of(packs) > 0) then
        call write_argument_presence(pack_of(packs), 0)
        call open_block(o_if)
      end if
      if (pack_of(packs) == -2) then
        call narrow_changed_box(pack_address(packs))
      else if (pack_of(packs) < 0) then
        call pack_closure(pack_box(packs), pack_address(packs))
      else
        call load_local(pack_address(packs), t_u64)
        call load_local(pack_box(packs), t_u64)
        call add(o_call, t_none, n_scatter, 2_int64)
      end if
      if (pack_of(packs) > 0) call close_block()
      if (pack_chosen(packs) > 0) call close_block()
      packs = packs - 1
    end do
  end subroutine copy_back

  !> The arguments behind the number of bytes for the memory of a variable: none, or those of the directive allocate
  recursive subroutine open_placement(alignment, allocator)
    integer, intent(in) :: alignment, allocator      ! nodes
    if (alignment == 0 .and. allocator == 0) return
    call write_placement(allocator, 0_int64)
    call write_placement(alignment, 16_int64)
  end subroutine open_placement

  recursive subroutine write_placement(n, usual)
    integer, intent(in) :: n
    integer(int64), intent(in) :: usual
    logical :: is_given, is_optional
    integer(int64) :: place
    is_given = n > 0
    if (is_given) is_given = node(n)%kind /= e_empty
    is_optional = .false.
    if (is_given) then
      if (node(n)%kind == e_name) is_optional = symbol(node(n)%symbol)%is_optional
    end if
    if (is_optional) then                            ! as gfortran, which takes one that is missing as 0
      call open_address(place)
      call add(o_constant, t_i64, 0, usual)
      call add_plain(o_store, t_i64)
      call write_presence(node(n)%symbol)
      call open_block(o_if)
      call add(o_local, t_none, 0, place)
      call write_as(n, t_i64)
      call add_plain(o_store, t_i64)
      call close_block()
      call load_local(place, t_i64)
      return
    end if
    if (is_given) call write_as(n, t_i64)
    if (.not. is_given) call add(o_constant, t_i64, 0, usual)
  end subroutine write_placement

  subroutine take_placed(s)                          ! the bytes are written: i64, the address
    integer, intent(in) :: s
    if (symbol(s)%alignment == 0 .and. symbol(s)%allocator == 0) then
      call add(o_call, t_i64, n_allocate, 1_int64)
    else
      call add(o_call, t_i64, n_placed_memory, 3_int64)
    end if
  end subroutine take_placed

  function is_system_call(name) result(answer)
    integer, intent(in) :: name
    logical :: answer
    answer = name == w_get_byte .or. name == w_put_byte .or. name == w_put_error_byte .or. name == w_take_memory .or. &
             name == w_take_aligned .or. &
             name == w_give_memory .or. name == w_copy_memory .or. name == w_system_call .or. &
             name == w_public_system_call .or. &
             name == w_get_state .or. name == w_set_state .or. name == w_get_environment .or. name == w_get_arguments .or. &
             name == w_thread_memory .or. name == w_lock .or. name == w_unlock .or. &
             name == w_start_thread .or. name == w_exchange_if .or. name == w_add_to
  end function is_system_call

  ! What every program of the chain can use, and operations for the runtime library
  recursive subroutine write_system_call(name, a)
    integer, intent(in) :: name, a
    integer :: type
    if (name == w_lock) call add(o_call, t_none, n_lock, 0_int64)
    if (name == w_unlock) call add(o_call, t_none, n_unlock, 0_int64)
    if (a == 0) return
    type = ir_type(node(a)%type)
    if (name == w_get_byte) then
      call write_address(a)
      call add(o_call, t_i64, n_read_byte, 0_int64)
      call convert(t_i64, type)
      call add_plain(o_store, type)
    else if (name == w_put_byte .or. name == w_put_error_byte) then
      call write_as(a, t_i64)
      if (name == w_put_byte) call add(o_call, t_none, n_write_byte, 1_int64)
      if (name == w_put_error_byte) call add(o_call, t_none, n_write_error_byte, 1_int64)
    else if (name == w_take_memory) then             ! bytes, address
      call write_address(node(a)%next)
      call write_as(a, t_i64)
      call add(o_call, t_i64, n_allocate, 1_int64)
      call add_plain(o_store, t_i64)
    else if (name == w_take_aligned) then            ! bytes, alignment, address
      call write_address(node(node(a)%next)%next)
      call write_as(node(a)%next, t_i64)
      call write_as(a, t_i64)
      call add(o_call, t_i64, n_allocate_aligned, 2_int64)
      call add_plain(o_store, t_i64)
    else if (name == w_get_environment) then
      call write_address(a)
      call add(o_call, t_i64, n_get_environment, 0_int64)
      call add_plain(o_store, t_i64)
    else if (name == w_get_arguments) then
      call write_address(a)
      call add(o_call, t_i64, n_get_arguments, 0_int64)
      call add_plain(o_store, t_i64)
    else if (name == w_start_thread) then            ! procedure, status
      call write_address(node(a)%next)
      call write_closure(a)
      call add_plain(o_load, t_u64)
      call add(o_call, t_i32, n_start_thread, 1_int64)
      call add_plain(o_store, t_i32)
    else if (name == w_exchange_if) then             ! address, old, new, found
      call write_address(node(node(node(a)%next)%next)%next)
      call write_as(node(node(a)%next)%next, t_i32)
      call write_as(node(a)%next, t_i32)
      call write_as(a, t_i64)
      call add(o_call, t_i32, n_exchange_if, 3_int64)
      call add_plain(o_store, t_i32)
    else if (name == w_add_to) then                  ! address, amount, before
      call write_address(node(node(a)%next)%next)
      call write_as(node(a)%next, t_i64)
      call write_as(a, t_i64)
      call add(o_call, t_i64, n_add_to, 2_int64)
      call add_plain(o_store, t_i64)
    else if (name == w_thread_memory) then
      call write_address(a)
      call add(o_pure, t_none, 0, 0_int64)
      call add(o_call, t_i64, n_thread_memory, 0_int64)
      call add_plain(o_store, t_i64)
    else if (name == w_give_memory) then             ! bytes, address
      call write_as(a, t_i64)
      call write_as(node(a)%next, t_i64)
      call add(o_call, t_none, n_free, 2_int64)
    else if (name == w_copy_memory) then             ! to, from, bytes
      call write_as(a, t_i64)
      call write_as(node(a)%next, t_i64)
      call write_as(node(node(a)%next)%next, t_i64)
      call add_plain(o_copy_memory, t_none)
    else if (name == w_get_state .or. name == w_set_state) then            ! an address
      call write_address(a)
      if (name == w_get_state) call add(o_call, t_none, n_get_state, 1_int64)
      if (name == w_set_state) call add(o_call, t_none, n_set_state, 1_int64)
    else                                             ! number and six arguments, result
      call write_system_arguments(a, 1)
    end if
  end subroutine write_system_call

  recursive subroutine write_system_arguments(a, number)
    integer, intent(in) :: a, number
    if (number == 8) then
      call write_address(a)
      return
    end if
    call write_system_arguments(node(a)%next, number + 1)
    call write_as(a, t_i64)
    if (number > 1) return
    call add(o_call, t_i64, n_system, 7_int64)
    call add_plain(o_store, t_i64)
  end subroutine write_system_arguments

  ! Functions in several arguments are called from left to right, as with gfortran. The last one follows with the arguments
  recursive subroutine save_in_order(first, count, slot)
    integer, intent(in) :: first, count              ! first: entry of the dummy arguments
    integer, intent(in) :: slot(:)
    integer :: i, last, calls, e, d
    calls = 0
    last = 0
    do i = 1, count
      if (slot(i) == 0) cycle
      if (.not. has_call(slot(i))) cycle
      calls = calls + 1
      last = i
    end do
    if (calls < 2) return
    e = first
    do i = 1, last - 1
      d = entry(e)%symbol
      e = entry(e)%next
      if (slot(i) == 0) cycle
      if (is_prepared(slot(i)) .or. .not. has_call(slot(i))) cycle
      if (is_designator(slot(i))) then
        call save_subscripts(slot(i))
      else if (.not. symbol(d)%is_pointer .and. .not. symbol(d)%is_procedure .and. .not. symbol(d)%is_allocatable) then
        call prepare(slot(i))
      end if
    end do
  end subroutine save_in_order

  recursive subroutine write_arguments(e, number, last, slot, is_direct, count)         ! the last one first
    integer, intent(in) :: e, number, last
    integer, intent(in) :: slot(:)
    logical, intent(in) :: is_direct
    integer, intent(inout) :: count
    integer :: d
    d = entry(e)%symbol
    if (number < last) call write_arguments(entry(e)%next, number + 1, last, slot, is_direct, count)
    if (passing_of(d, is_direct) == f_none) return
    count = count + parameter_count(d)
    call write_argument(slot(number), d, is_direct)
  end subroutine write_arguments

  function is_plain_dummy(n) result(answer)          ! that could be a number
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_name) return
    if (symbol(node(n)%symbol)%argument == 0 .or. node(n)%type <= 0) return
    answer = .not. is_procedure_value(n) .and. types(node(n)%type)%base <= b_logical
  end function is_plain_dummy

  recursive subroutine write_argument(a, d, is_direct)
    integer, intent(in) :: a, d
    logical, intent(in) :: is_direct
    integer :: form
    logical :: is_missing
    form = passing_of(d, is_direct)
    is_missing = a == 0
    if (.not. is_missing) then
      is_missing = node(a)%kind == e_empty
      if (form /= f_value .and. is_conditional_argument(a)) then
        call write_conditional_argument(a, d, is_direct)
        return
      end if
    end if
    if (.not. is_missing) then
      if (node(a)%kind == e_alternate) then
        call add(o_local, t_none, 0, alternate_place)
        return
      end if
      if (node(a)%type <= 0) call reject(node(a)%token, 'argument not supported here')
      if (node(a)%kind == e_name .and. types(node(a)%type)%base /= b_procedure) then
        if (is_procedure_kind(node(a)%symbol)) node(a)%type = t_procedure           ! call b(s), and call s() comes later
      end if
      is_missing = is_null(a) .and. .not. symbol(d)%is_pointer .and. .not. symbol(d)%is_procedure .and. &
                   .not. symbol(d)%is_allocatable
      if (symbol(d)%is_procedure .and. symbol(d)%is_optional .and. .not. symbol(d)%is_pointer) is_missing = is_null(a)
    end if
    if (is_missing) then
      call add(o_constant, t_u64, 0, 0_int64)
      if (parameter_count(d) == 2) call add(o_constant, t_i32, 0, 0_int64)
      return
    end if
    if (symbol(d)%is_procedure .or. is_procedure_kind(d)) then
      if (is_plain_dummy(a)) then                    ! a procedure that nothing there tells from a variable
        call write_address(a)
        return
      end if
      if (node(a)%rank > 0 .and. types(node(a)%type)%base /= b_procedure) then
        call write_passed(a, d, f_address, 1)
        return
      end if
    end if
    if (symbol(d)%is_optional .and. symbol(d)%is_value .and. parameter_count(d) == 1 .and. may_be_empty(a, d) .and. &
        may_be_missing(a)) then
      call write_present_value(a, d, form)           ! present, and it has a value
      return
    end if
    if (symbol(d)%is_optional .and. .not. symbol(d)%is_pointer .and. .not. is_prepared(a)) then
      if (gives_pointer_array(a) .and. node(a)%rank > 0) call prepare(a)       ! without a target it is absent
    end if
    if (symbol(d)%is_optional .and. (may_be_missing(a) .or. may_be_empty(a, d))) then
      call write_argument_presence(a, d)
      call add_plain(o_if, t_u64)
      call write_passed(a, d, form, 1)
      call add_plain(o_else, t_none)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_end, t_none)
      if (parameter_count(d) == 1) return
      call write_argument_presence(a, d)
      call add_plain(o_if, t_i32)
      call write_passed(a, d, form, 2)
      call add_plain(o_else, t_none)
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_end, t_none)
      return
    end if
    if (checks_pointers .and. .not. symbol(d)%is_optional) then
      if (node(a)%kind == e_passed_value) then
        if (is_checked_for(node(a)%token, rule_pointers) .and. may_be_empty(passed_name(a), 0)) call check_actual(passed_name(a))
      else
        if (is_checked_for(node(a)%token, rule_pointers) .and. may_be_empty(a, d)) call check_actual(a)
      end if
    end if
    if ((form == f_text .or. form == f_raw_text) .and. is_hollerith(a)) then
      call write_hollerith_argument(a)
    else if (form == f_text .and. .not. symbol(d)%is_value .and. types(node(a)%type)%base == b_character .and. &
             .not. (node(a)%rank > 0 .and. is_text_copy(a))) then
      call copy_text(a)
      call write_text(a)
    else
      call write_passed(a, d, form, 1)
      if (parameter_count(d) == 2) call write_passed(a, d, form, 2)
    end if
  end subroutine write_argument

  function is_conditional_argument(a) result(answer) ! (c ? x : y), where one of the variables is the argument
    integer, intent(in) :: a
    logical :: answer
    integer :: value
    logical :: has_variable
    answer = .false.
    if (node(a)%kind /= e_choice .or. is_prepared(a)) return
    has_variable = .false.
    answer = .true.
    value = node(node(a)%child)%next
    do while (value > 0)
      if (is_designator(value) .or. node(value)%kind == e_empty) then
        has_variable = .true.
      else if (has_own_memory(value) .or. types(node(value)%type)%is_class) then
        answer = .false.                             ! which is given back behind the call
      end if
      value = next_choice(value)
    end do
    answer = answer .and. has_variable
  end function is_conditional_argument

  recursive subroutine write_conditional_argument(a, d, is_direct)
    integer, intent(in) :: a, d
    logical, intent(in) :: is_direct
    integer(int64) :: chosen
    integer :: first, i
    call reserve_local(8_int64, 8, chosen)
    call store_chosen_number(node(a)%child, chosen, 1)
    first = packs
    call write_chosen_argument(node(node(a)%child)%next, d, is_direct, chosen, 1, 1)
    if (parameter_count(d) == 2) call write_chosen_argument(node(node(a)%child)%next, d, is_direct, chosen, 1, 2)
    do i = first + 1, packs
      if (pack_chosen(i) == 0) pack_chosen(i) = chosen
    end do
  end subroutine write_conditional_argument

  recursive subroutine store_chosen_number(condition, chosen, number)
    integer, intent(in) :: condition, number
    integer(int64), intent(in) :: chosen
    integer :: next
    call write_condition(condition)
    call open_block(o_if)
    call set_local(chosen, t_i32, int(number, int64))
    call add_plain(o_else, t_none)
    next = node(node(condition)%next)%next
    if (node(next)%next > 0) call store_chosen_number(next, chosen, number + 1)
    if (node(next)%next == 0) call set_local(chosen, t_i32, number + 1_int64)
    call close_block()
  end subroutine store_chosen_number

  recursive subroutine write_chosen_argument(value, d, is_direct, chosen, number, part)
    integer, intent(in) :: value, d, number, part    ! part = 2: the length behind the address
    logical, intent(in) :: is_direct
    integer(int64), intent(in) :: chosen
    integer :: next, type, first, i
    type = t_u64
    if (part == 2) type = t_i32
    next = next_choice(value)
    if (next > 0) then
      call load_local(chosen, t_i32)
      call add_number(o_equal, t_i32, int(number, int64))
      call add_plain(o_if, type)
    end if
    first = packs
    if (node(value)%kind == e_empty) then
      call add(o_constant, type, 0, 0_int64)
    else if (parameter_count(d) == 1) then
      call write_argument(value, d, is_direct)
    else
      call write_passed(value, d, passing_of(d, is_direct), part)
    end if
    do i = first + 1, packs
      if (pack_number(i) == 0) pack_number(i) = number
    end do
    if (next == 0) return
    call add_plain(o_else, t_none)
    call write_chosen_argument(next, d, is_direct, chosen, number + 1, part)
    call add_plain(o_end, t_none)
  end subroutine write_chosen_argument

  subroutine write_zero_instead()                    ! as the address of what is missing
    call add_plain(o_else, t_none)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_end, t_none)
  end subroutine write_zero_instead

  recursive subroutine write_present_value(a, d, form)           ! allocatable and optional, for a value
    integer, intent(in) :: a, d, form
    call write_presence(node(a)%symbol)
    call add_plain(o_if, t_i32)
    call write_reference(a)
    call add_number(o_not_equal, t_u64, 0_int64)
    call add_plain(o_else, t_none)
    call add(o_constant, t_i32, 0, 0_int64)
    call add_plain(o_end, t_none)
    call add_plain(o_if, t_u64)
    call write_passed(a, d, form, 1)
    call add_plain(o_else, t_none)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_end, t_none)
  end subroutine write_present_value

  function may_be_missing(n) result(answer)          ! the name of an optional argument
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind == e_name) answer = symbol(node(n)%symbol)%is_optional
  end function may_be_missing

  function may_have_no_value(n) result(answer)       ! a single variable that an elemental procedure can get as a missing argument
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%rank /= 0 .or. .not. (node(n)%kind == e_name .or. node(n)%kind == e_member)) return
    if (node(n)%symbol == 0) return
    answer = symbol(node(n)%symbol)%is_optional .or. symbol(node(n)%symbol)%is_allocatable .or. symbol(node(n)%symbol)%is_pointer
  end function may_have_no_value

  recursive subroutine write_place(a)                ! loc
    integer, intent(in) :: a
    if (types(node(a)%type)%base == b_procedure) then
      call write_closure(a)
      if (is_linked) call add(o_call, t_u64, n_c_address, 1_int64)
      if (.not. is_linked) call add_plain(o_load, t_u64)
    else if (node(a)%rank > 0) then
      if (may_be_missing(a)) then
        call write_presence(node(a)%symbol)
        call add_plain(o_if, t_u64)
      end if
      call write_box(a, .false.)
      call load_box_field(d_address, t_u64)
      if (may_be_missing(a)) then
        call add_plain(o_else, t_none)
        call add(o_constant, t_u64, 0, 0_int64)
        call add_plain(o_end, t_none)
      end if
    else
      call write_reference(a)
    end if
  end subroutine write_place

  function passed_name(n) result(inner)              ! a of %val(a)
    integer, intent(in) :: n
    integer :: inner
    inner = n
    do while (node(inner)%kind == e_passed_value .or. node(inner)%kind == e_parentheses)
      inner = node(inner)%child
    end do
  end function passed_name

  function may_be_empty(n, d) result(answer)         ! no memory now, which makes an optional argument d absent
    integer, intent(in) :: n, d
    logical :: answer
    answer = .false.
    if (d > 0) then
      if (symbol(d)%is_pointer .or. symbol(d)%is_allocatable) return
    end if
    if (d > 0 .and. gives_pointer_array(n)) then
      answer = is_prepared(n)                        ! the function is called once
      return
    end if
    if (node(n)%kind /= e_name .and. node(n)%kind /= e_member) return
    if (node(n)%symbol == 0) return                  ! z%re
    if (node(n)%rank /= symbol(node(n)%symbol)%rank) return
    if (symbol(node(n)%symbol)%is_procedure) then
      if (d == 0) return
      if (.not. symbol(d)%is_procedure) return
    end if
    answer = symbol(node(n)%symbol)%is_allocatable .or. symbol(node(n)%symbol)%is_pointer
  end function may_be_empty

  recursive subroutine write_argument_presence(a, d) ! for the argument d, 0: for a value. i32
    integer, intent(in) :: a, d
    if (may_be_missing(a)) then
      call write_presence(node(a)%symbol)
      if (.not. may_be_empty(a, d)) return
      call add_plain(o_if, t_i32)
      call write_memory_presence(a)
      call add_plain(o_else, t_none)
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_end, t_none)
      return
    end if
    call write_memory_presence(a)
  end subroutine write_argument_presence

  recursive subroutine write_memory_presence(a)      ! i32
    integer, intent(in) :: a
    if (is_procedure_value(a)) then
      call write_closure(a)
      call add_plain(o_load, t_u64)
    else if (node(a)%rank == 0) then
      call write_reference(a)
    else if (node(a)%kind == e_call) then            ! the pointer that a function has given
      call write_box(a, .false.)
      call load_box_field(d_address, t_u64)
    else
      call write_box_address(a)
      call load_box_field(d_address, t_u64)
    end if
    call add_number(o_not_equal, t_u64, 0_int64)
  end subroutine write_memory_presence

  subroutine write_presence(s)                       ! of an optional argument, i32
    integer, intent(in) :: s
    call write_home(s)
    if (object(s)%home == h_local) call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
  end subroutine write_presence

  recursive subroutine write_passed(a, d, form, number)          ! number = 2: the length behind the address
    integer, intent(in) :: a, d, form, number
    integer(int64) :: place, address
    logical :: is_copy
    if (number == 2) then
      if (types(node(a)%type)%base /= b_character) then        ! old programs give numbers for a text
        call add(o_constant, t_i32, 0, bytes_of(node(a)%type))
        return
      end if
      if (node(a)%rank > 0 .and. is_prepared(a)) call load_box_length(a)
      if (node(a)%rank == 0 .or. .not. is_prepared(a)) call write_length(a)
      return
    end if
    if (node(a)%kind == e_passed_value .and. form /= f_value .and. .not. symbol(d)%is_value .and. node(a)%rank == 0) then
      if (types(node(a)%type)%base == b_integer .and. .not. is_wide(node(a)%type)) then
        call write_as(a, t_i64)                      ! %val(n) for a dummy that wants an address: n is that address
        call convert(t_i64, t_u64)
        return
      end if
    end if
    is_copy = node(a)%kind == e_parentheses .and. symbol(d)%rank /= 0
    if (is_copy) is_copy = is_designator(inside(a))  ! (x) stays as it is when the procedure changes x
    if ((symbol(d)%is_value .and. symbol(d)%rank /= 0 .and. node(a)%rank > 0 .and. is_designator(a)) .or. &
        (is_copy .and. node(a)%rank > 0)) then
      call reserve_local(box_bytes(node(a)%rank, .true.), 8, place)
      call store_temporary(a, place)
      if (temporary_is_own .and. .not. symbol(d)%is_value) call end_parts_later(a, place)      ! otherwise the procedure ends it
      if (has_allocatable(node(a)%type) .and. .not. temporary_is_own) then
        call open_address(address)
        call add(o_local, t_none, 0, place)
        call add_plain(o_store, t_u64)
        call own_elements(a, address, place, .false.)
      end if
      if (types(symbol(d)%type)%is_class .or. types(symbol(d)%type)%base == b_any) then
        call open_field(place, dimension_place(node(a)%rank + 1, 0))
        call write_table(a)
        call add_plain(o_store, t_u64)
      end if
      if (form == f_box) call add(o_local, t_none, 0, place)
      if (form /= f_box) call load_local(place + d_address, t_u64)
      return
    end if
    select case (form)
    case (f_value)
      if (types(symbol(d)%type)%base == b_derived) then          ! c_ptr
        call reserve_local(8_int64, 8, place)
        call store_own_copy(a, node(a)%type, place)
        call load_local(place, t_u64)
      else
        call write_as(a, ir_type(symbol(d)%type))
      end if
    case (f_text)
      if (symbol(d)%is_value .or. node(a)%rank > 0 .and. is_text_copy(a)) then          ! a copy
        call open_address(place)
        call write_length(a)
        call convert(t_i32, t_i64)
        call take()
        call add_plain(o_store, t_u64)
        call load_local(place, t_u64)
        call write_text_address(a)
        call write_length(a)
        call convert(t_i32, t_u64)
        call add_plain(o_copy_memory, t_none)
        call load_local(place, t_u64)
      else
        if (types(node(a)%type)%base == b_character) call write_text_address(a)
        if (types(node(a)%type)%base /= b_character) call write_reference(a)
      end if
    case (f_box)
      if (symbol(d)%is_value .and. symbol(d)%rank == 0 .and. node(a)%rank == 0 .and. .not. is_null(a) .and. &
          (types(symbol(d)%type)%is_class .or. types(symbol(d)%type)%base == b_any)) then
        call write_class_copy(a)
      else if (is_c_argument(d)) then
        call write_box_for_c(a, d)
      else
        call write_boxed(a, d)
      end if
    case (f_raw, f_raw_text)
      if (form == f_raw .and. node(a)%kind == e_literal .and. types(node(a)%type)%base == b_character) then
        call write_text_for_numbers(a)
        return
      end if
      call write_raw(a, symbol(d)%intent /= intent_in)
    case (f_closure)
      if (.not. symbol(d)%is_optional .or. symbol(d)%is_pointer .or. is_null(a)) then
        call write_target_closure(a, d)
        return
      end if
      call open_address(address)                     ! without a target it is missing
      call write_target_closure(a, d)
      call add_plain(o_store, t_u64)
      call load_local(address, t_u64)
      call add_number(o_equal, t_u64, 0_int64)
      call add_plain(o_if, t_u64)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_else, t_none)
      call load_local(address, t_u64)
      call add_plain(o_load, t_u64)
      call add_number(o_equal, t_u64, 0_int64)
      call add_plain(o_if, t_u64)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_else, t_none)
      call load_local(address, t_u64)
      call add_plain(o_end, t_none)
      call add_plain(o_end, t_none)
    case default
      if (symbol(d)%is_value .and. types(node(a)%type)%base == b_derived) then       ! a copy
        call reserve_local(bytes_of(node(a)%type), 8, place)
        call store_own_copy(a, node(a)%type, place)
        call add(o_local, t_none, 0, place)
      else if (symbol(d)%is_value .and. types(node(a)%type)%base == b_complex .and. symbol(d)%rank == 0) then
        call reserve_local(32_int64, 8, place)
        call write_complex(a, ir_type(symbol(d)%type), place)
        call add(o_local, t_none, 0, place)
      else if (symbol(d)%is_value .and. is_value_type(symbol(d)%type) .and. symbol(d)%rank == 0) then
        call open_value(place, ir_type(symbol(d)%type))
        call write_as(a, ir_type(symbol(d)%type))
        call add_plain(o_store, ir_type(symbol(d)%type))
        call add(o_local, t_none, 0, place)
      else if (node(a)%rank > 0 .and. symbol(d)%rank == 0 .and. index_place == 0) then
        call write_raw(a, symbol(d)%intent /= intent_in)
      else if (types(node(a)%type)%base == b_character .and. .not. is_text(d)) then
        call write_text_for_numbers(a)
      else if (node(a)%kind == e_parentheses .and. types(node(a)%type)%base == b_derived .and. has_allocatable(node(a)%type) &
               .and. .not. types(node(a)%type)%is_class .and. is_designator(inside(a)) .and. symbol(d)%rank == 0) then
        call open_address(place)
        call write_kept_copy(a)
        call add_plain(o_store, t_u64)
        call load_local(place, t_u64)
      else if (node(a)%kind == e_parentheses .and. types(node(a)%type)%base == b_derived .and. &
               .not. has_allocatable(node(a)%type)) then
        call reserve_local(bytes_of(node(a)%type), 8, place)
        call store_own_copy(a, node(a)%type, place)
        call add(o_local, t_none, 0, place)
      else
        call write_reference(a)
      end if
    end select
  end subroutine write_passed

  recursive subroutine write_target_closure(a, d)    ! the target now, which stays when the procedure changes the pointer
    integer, intent(in) :: a, d
    integer(int64) :: copy, address
    logical :: is_pointer
    if (is_packed(a) .and. symbol(d)%is_pointer .and. symbol(d)%intent /= intent_in) then
      call open_address(address)
      call write_component_address(a)
      call add_plain(o_store, t_u64)
      call open_address(copy)
      call write_closure(a)
      call add_plain(o_store, t_u64)
      call note_pack(a, address, copy)
      pack_of(packs) = -1
      call load_local(copy, t_u64)
      return
    end if
    is_pointer = node(a)%kind == e_name .or. node(a)%kind == e_member
    if (is_pointer) is_pointer = node(a)%symbol > 0
    if (is_pointer) is_pointer = symbol(node(a)%symbol)%is_pointer
    if (symbol(d)%is_pointer .or. .not. is_pointer) then
      call write_closure(a)
      return
    end if
    call reserve_local(closure_bytes + 8, 8, copy)
    call add(o_local, t_none, 0, copy)
    call write_closure(a)
    call add(o_constant, t_u64, 0, closure_bytes)
    call add_plain(o_copy_memory, t_none)
    call add(o_local, t_none, 0, copy)
  end subroutine write_target_closure

  recursive subroutine write_text_for_numbers(a)     ! the address of a text for a dummy argument that is none
    integer, intent(in) :: a
    integer(int64) :: place, bytes
    integer :: word
    bytes = bytes_of(node(a)%type)
    if (node(a)%kind /= e_literal .or. bytes > 2000) then
      call write_text_address(a)
      return
    end if
    bytes = 8*((bytes + 7)/8)                        ! blanks fill the last number
    call reserve_local(bytes, 8, place)
    do word = 1, int(bytes)/8
      call set_local(place + 8*(word - 1), t_i64, 2314885530818453536_int64)
    end do
    call add(o_local, t_none, 0, place)
    call write_text_address(a)
    call add(o_constant, t_u64, 0, bytes_of(node(a)%type))
    call add_plain(o_copy_memory, t_none)
    call add(o_local, t_none, 0, place)
  end subroutine write_text_for_numbers

  recursive subroutine copy_text(n)                  ! (x) and trim(x) stay as they are when the procedure changes x
    integer, intent(in) :: n
    integer(int64) :: place
    integer :: a
    if (node(n)%rank /= 0 .or. types(node(n)%type)%base /= b_character .or. is_prepared(n)) return
    a = inside(n)
    if (is_named_trim(a)) a = inside(first_argument(a))
    if (a == n .or. .not. is_designator(a) .or. is_constant(a)) return
    call reserve_local(32_int64, 8, place)
    call store_own_text(n, place)
    call set_prepared(n, p_text, place)
  end subroutine copy_text

  function inside(n) result(answer)                  ! of all parentheses around it
    integer, intent(in) :: n
    integer :: answer
    answer = n
    do while (node(answer)%kind == e_parentheses)
      answer = node(answer)%child
    end do
  end function inside

  subroutine load_box_length(n)                      ! of a prepared array of texts, i32
    integer, intent(in) :: n
    call load_local(prepared_place(n), t_u64)
    call load_box_field(d_length, t_i32)
  end subroutine load_box_length

  recursive subroutine write_boxed(a, d)
    integer, intent(in) :: a, d
    integer(int64) :: box, copy
    integer :: rank, s
    logical :: as_class
    as_class = types(symbol(d)%type)%is_class .or. types(symbol(d)%type)%base == b_any
    s = 0
    if (symbol(d)%is_pointer .or. symbol(d)%is_allocatable) s = short_box_of(a)
    if (s > 0 .and. is_short_box(d)) then
      call write_box_address(a)
      return
    end if
    if (as_class .or. symbol(d)%intent == intent_in) s = 0
    if (is_null(a)) then
      rank = max(symbol(d)%rank, 0)
      if (symbol(d)%rank < 0) then                   ! that of the mold
        if (first_argument(a) > 0) rank = node(first_argument(a))%rank
      end if
      call reserve_local(box_bytes(rank, .true.), 8, box)
      call clear(box, box_bytes(rank, .true.))
      call store_kind_of_box(box, rank, (symbol(d)%type))
      if (types(symbol(d)%type)%base == b_character .and. first_argument(a) > 0) then
        call open_field(box, d_length)
        call write_element_bytes(first_argument(a))
        call add_plain(o_store, t_i64)
      else
        call store_field(box, d_length, max(bytes_of(symbol(d)%type), 0_int64))
      end if
      call add(o_local, t_none, 0, box)
    else if ((node(a)%rank > 0 .and. symbol(d)%rank == 0) .or. (as_class .and. symbol(d)%rank == 0 .and. &
             .not. symbol(d)%is_pointer .and. .not. symbol(d)%is_allocatable .and. is_scalar_pointer(a))) then
      ! an element, for an elemental procedure, or the target of a pointer whose own box the procedure can change
      call reserve_local(box_bytes(0, .true.), 8, box)
      call store_scalar_box(a, box, as_class)
      call add(o_local, t_none, 0, box)
    else if (s > 0) then
      call open_address(box)
      call write_box_address(a)
      call add_plain(o_store, t_u64)
      copy = box
      call widen_box(s, copy)
      call note_pack(a, box, copy)
      pack_of(packs) = -2
      call load_local(copy, t_u64)
    else if (needs_no_gaps(d) .and. node(a)%rank > 0 .and. (is_designator(a) .or. gives_pointer_array(a)) .and. &
             .not. is_without_gaps(a) .and. .not. is_row(a) .and. .not. is_scattered(a)) then
      call write_gathered_box(a, as_class, symbol(d)%intent /= intent_in)
    else if (symbol(d)%is_pointer) then
      call write_own_box(a, as_class)
    else if (symbol(d)%intent /= intent_in .and. .not. as_class .and. is_scattered(a)) then
      call reserve_local(box_bytes(node(a)%rank, .true.), 8, box)
      call store_scattered(a, box)
      call add(o_local, t_none, 0, box)
    else
      call write_box(a, as_class)
    end if
  end subroutine write_boxed

  function is_scalar_pointer(n) result(answer)       ! of a class
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%rank /= 0 .or. (node(n)%kind /= e_name .and. node(n)%kind /= e_member)) return
    if (node(n)%symbol == 0) return
    if (types(node(n)%type)%is_class) answer = symbol(node(n)%symbol)%is_pointer
  end function is_scalar_pointer

  function is_c_argument(d) result(answer)              ! a dummy argument of a procedure with bind(c)
    integer, intent(in) :: d
    logical :: answer
    integer :: owner
    answer = .false.
    if (types(symbol(d)%type)%base == b_any) then    ! type(*): it can go on to C, which wants to know the type
      answer = symbol(d)%rank /= 0 .and. .not. types(symbol(d)%type)%is_class
      return
    end if
    owner = scope(symbol(d)%scope)%owner
    if (owner > 0) answer = c_name(owner) /= 0
  end function is_c_argument

  recursive subroutine write_box_for_c(a, d)
    integer, intent(in) :: a, d
    integer(int64) :: box, copy
    integer :: rank, attribute
    call open_address(box)
    call write_boxed(a, d)
    call add_plain(o_store, t_u64)
    rank = symbol(d)%rank
    if (symbol(d)%has_any_rank) rank = node(a)%rank
    if (symbol(d)%is_allocatable .and. symbol(d)%intent == intent_out) then        ! C does not do this
      call load_local(box, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call open_block(o_if)
      call free_box(box, symbol(d)%type, rank)
      call close_block()
    end if
    rank = max(rank, node(a)%rank)
    if (rank < 0) rank = 15
    attribute = 2
    if (symbol(d)%is_allocatable) attribute = 1
    if (symbol(d)%is_pointer) attribute = 0
    call reserve_local(box_bytes(rank, .false.), 8, copy)
    call add(o_constant, t_i32, 0, int(attribute, int64))
    call write_type_for_c(a)
    call add(o_local, t_none, 0, copy)
    call load_local(box, t_u64)
    call add(o_call, t_i64, n_for_c, 4_int64)
  end subroutine write_box_for_c

  recursive subroutine write_type_for_c(a)
    integer, intent(in) :: a
    logical :: is_in_box
    is_in_box = .false.
    if (types(node(a)%type)%base == b_any .and. .not. types(node(a)%type)%is_class) is_in_box = has_box(a)
    if (is_in_box) is_in_box = .not. may_be_missing(a)
    if (is_in_box) then                              ! type(*): only the box given knows it
      call write_box_address(a)
      call load_box_field(d_rank, t_i32)
      call add_number(o_shift_right, t_i32, 16_int64)
    else
      call add(o_constant, t_i32, 0, int(type_for_c(node(a)%type), int64))
    end if
  end subroutine write_type_for_c

  function type_for_c(t) result(code)                ! as in ISO_Fortran_binding.h of gcc. 0: not known here
    integer, intent(in) :: t
    integer :: code
    code = 0
    if (t == 0) return
    if (types(t)%is_class) return
    select case (types(t)%base)
    case (b_integer)
      code = 1 + 256*types(t)%kind
    case (b_logical)
      code = 2 + 256*types(t)%kind
    case (b_real)
      code = 3 + 256*types(t)%kind
    case (b_complex)
      code = 4 + 256*types(t)%kind
    case (b_character)
      code = 5 + 256*types(t)%kind
    case (b_derived)
      code = 6
      if (.not. symbol(types(t)%symbol)%is_sequence) code = -1
      if (symbol(types(t)%symbol)%token == 0) then
        code = 7
        if (symbol(types(t)%symbol)%name == w_c_funptr) code = 8
      end if
    end select
  end function type_for_c

  function needs_no_gaps(d) result(answer)           ! a dummy argument with a box
    integer, intent(in) :: d
    logical :: answer
    answer = .false.
    if (symbol(d)%is_pointer .or. symbol(d)%is_allocatable .or. symbol(d)%rank == 0) return
    answer = symbol(d)%is_contiguous .or. symbol(d)%shape == a_explicit .or. symbol(d)%shape == a_assumed_size
  end function needs_no_gaps

  recursive subroutine write_gathered_box(a, as_class, is_changed)         ! of a copy, if there are gaps
    integer, intent(in) :: a
    logical, intent(in) :: as_class, is_changed
    integer(int64) :: box, address, new
    call expect_taken()
    call open_address(box)
    call write_box(a, as_class)
    call add_plain(o_store, t_u64)
    call open_address(address)
    call load_local(box, t_u64)
    call add(o_call, t_i64, n_gather, 1_int64)
    call add_plain(o_store, t_i64)
    call reserve_local(box_bytes(node(a)%rank, .true.), 8, new)
    if (as_class) call add(o_constant, t_i32, 0, 1_int64)
    if (.not. as_class) call add(o_constant, t_i32, 0, 0_int64)
    call load_local(address, t_u64)
    call add(o_local, t_none, 0, new)
    call load_local(box, t_u64)
    call add(o_call, t_none, n_close_up, 4_int64)
    if (is_changed) call note_pack(a, box, address)
    call add(o_local, t_none, 0, new)
  end subroutine write_gathered_box

  subroutine note_pack(a, box, address)              ! copy_back does the rest behind the call
    integer, intent(in) :: a
    integer(int64), intent(in) :: box, address
    if (packs == pack_limit) call reject(node(a)%token, 'too many arguments')
    packs = packs + 1
    pack_box(packs) = box
    pack_address(packs) = address
    pack_of(packs) = 0
    pack_chosen(packs) = 0
    pack_number(packs) = 0
    if (gives_pointer_array(a)) pack_of(packs) = a
    if (node(a)%kind /= e_name .and. node(a)%kind /= e_member) return
    if (node(a)%symbol == 0) return
    if (may_be_missing(a) .or. symbol(node(a)%symbol)%is_pointer) pack_of(packs) = a
  end subroutine note_pack

  ! The address of the first element of an array without gaps, if necessary of a copy. An element stands for all behind it
  recursive subroutine write_raw(a, is_changed)
    integer, intent(in) :: a
    logical, intent(in) :: is_changed
    integer(int64) :: box, address, new
    logical :: is_class
    is_class = types(node(a)%type)%is_class .and. types(node(a)%type)%base == b_derived
    if (is_class .and. node(a)%kind == e_name) is_class = symbol(node(a)%symbol)%shape /= a_assumed_size ! else of unknown size
    if (node(a)%rank == 0) then
      call write_reference(a)
    else if (is_without_gaps(a) .and. .not. is_class) then
      call write_address(a)
    else if (is_changed .and. .not. is_class .and. is_scattered(a)) then
      call reserve_local(box_bytes(node(a)%rank, .true.), 8, box)
      call store_scattered(a, box)
      call load_local(box + d_address, t_u64)
    else
      call open_address(box)
      call write_box(a, .false.)
      call add_plain(o_store, t_u64)
      if (is_class) then                             ! the elements can be larger than those of the declared type
        call reserve_local(box_bytes(node(a)%rank, .false.), 8, new)
        call add(o_constant, t_i64, 0, bytes_of(node(a)%type))
        call add(o_local, t_none, 0, new)
        call load_local(box, t_u64)
        call add(o_call, t_none, n_narrow, 3_int64)
        call add(o_local, t_none, 0, box)
        call add(o_local, t_none, 0, new)
        call add_plain(o_store, t_u64)
      end if
      if (.not. is_class .and. (is_row(a) .or. (.not. is_designator(a) .and. .not. gives_pointer_array(a)))) then
        call load_local(box, t_u64)
        call add_plain(o_load, t_u64)
        return
      end if
      call expect_taken()
      call open_address(address)
      call load_local(box, t_u64)
      if (node(a)%rank == 1) then                    ! the usual case needs no call
        call load_box_field(d_address, t_u64)
        call add_plain(o_store, t_u64)
        call load_local(box, t_u64)
        call load_box_field(dimension_place(1, d_stride), t_i64)
        call load_local(box, t_u64)
        call load_box_field(d_length, t_i64)
        call add_plain(o_not_equal, t_i64)
        call open_block(o_if)
        call add(o_local, t_none, 0, address)
        call load_local(box, t_u64)
      end if
      call add(o_call, t_i64, n_gather, 1_int64)
      call add_plain(o_store, t_i64)
      if (node(a)%rank == 1) call close_block()
      call load_local(address, t_u64)
      if (is_changed) call note_pack(a, box, address)
    end if
  end subroutine write_raw

  function gives_pointer_array(n) result(answer)     ! a call whose result can have gaps
    integer, intent(in) :: n
    logical :: answer
    integer :: r
    answer = .false.
    if (node(n)%kind /= e_call) return
    r = symbol(interface_or(node(n)%symbol))%result
    if (r > 0) answer = symbol(r)%is_pointer
  end function gives_pointer_array

  function is_without_gaps(n) result(answer)         ! as far as the declaration tells
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (.not. is_prepared(n)) answer = is_whole_array(n)
  end function is_without_gaps

  function has_step(n) result(answer)                ! a(1:3:2) with elements that take no memory
    integer, intent(in) :: n
    logical :: answer
    integer(int64) :: step
    integer :: i
    logical :: is_known
    answer = .false.
    if (node(n)%kind /= e_part) return
    if (types(node(n)%type)%base == b_character .and. types(node(n)%type)%length < 0) return
    if (types(node(n)%type)%is_class .or. types(node(n)%type)%base == b_any) return
    if (bytes_of(node(n)%type) /= 0) return
    i = node(node(n)%child)%next
    do while (i > 0)
      if (node(i)%kind == e_section) then
        if (node(part(i, 3))%kind /= e_empty) then
          call find_value(part(i, 3), step, is_known)
          if (.not. is_known .or. step /= 1) answer = .true.
        end if
      end if
      i = node(i)%next
    end do
  end function has_step

  function is_whole_array(n) result(answer)          ! one that is declared without gaps
    integer, intent(in) :: n
    logical :: answer
    integer :: s
    answer = .false.
    if (node(n)%kind /= e_name .and. node(n)%kind /= e_member) return
    if (is_constant(n)) return
    s = node(n)%symbol
    if (s == 0) return
    if (symbol(s)%token == 0) return
    if (node(n)%kind == e_member) then
      if (node(node(n)%child)%rank > 0) return
    end if
    if (symbol(s)%shape == a_deferred .and. .not. symbol(s)%is_allocatable .and. .not. symbol(s)%is_pointer) return  ! an associate name
    answer = symbol(s)%is_allocatable .or. .not. is_box(s) .or. symbol(s)%is_contiguous
    if (.not. symbol(s)%is_pointer .and. (symbol(s)%shape == a_explicit .or. symbol(s)%shape == a_assumed_size)) answer = .true.
  end function is_whole_array

  ! A section whose elements stand behind each other for any bounds, such as a(:, 2:n, k) of an array without gaps: whole
  ! dimensions, then one with a range, then single indices. The standard calls it simply contiguous
  function is_row(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer :: i, step
    integer(int64) :: value
    logical :: is_last, is_known
    answer = .false.
    if (is_prepared(n) .or. node(n)%kind /= e_part) return
    if (types(node(n)%type)%is_class .or. .not. is_without_gaps(node(n)%child)) return
    is_last = .false.
    i = node(node(n)%child)%next
    do while (i > 0)
      if (node(i)%kind == e_section) then
        if (is_last) return
        step = part(i, 3)
        if (step > 0) then
          if (node(step)%kind /= e_empty) then
            call find_value(step, value, is_known)
            if (.not. is_known .or. value /= 1) return
          end if
        end if
        is_last = node(part(i, 1))%kind /= e_empty .or. node(part(i, 2))%kind /= e_empty
      else
        if (node(i)%rank > 0) return
        is_last = .true.
      end if
      i = node(i)%next
    end do
    answer = .true.
  end function is_row

  function is_part_of_elements(n) result(answer)     ! a%x with an array a
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (n == 0) return
    answer = node(n)%kind == e_member
    if (answer) answer = node(node(n)%child)%rank > 0
  end function is_part_of_elements

  function is_text_copy(n) result(answer)            ! (x) stays as it is when the procedure changes x
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == e_parentheses .and. types(node(n)%type)%base == b_character
    if (answer) answer = is_designator(inside(n))
  end function is_text_copy

  function is_hollerith(n) result(answer)            ! 3habc
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind == e_literal .and. types(node(n)%type)%base == b_character
    if (answer) answer = token(node(n)%token)%kind == k_hollerith
  end function is_hollerith

  subroutine write_hollerith_argument(n)             ! the variable can be longer, and blanks fill it
    integer, intent(in) :: n
    call write_text_for_numbers(n)
    call add(o_constant, t_i32, 0, 8*((bytes_of(node(n)%type) + 7)/8))
  end subroutine write_hollerith_argument

  recursive subroutine write_references(actual, count)           ! for a procedure of which only the name is known
    integer, intent(in) :: actual
    integer, intent(inout) :: count
    if (actual == 0) return
    call write_references(node(actual)%next, count)
    count = count + 1
    if (node(actual)%kind == e_alternate) then
      call add(o_local, t_none, 0, alternate_place)
      return
    end if
    if (node(actual)%kind == e_passed_value) then
      if (node(actual)%rank > 0) call reject(node(actual)%token, 'needs one value')
      if (checks_pointers) then
        if (is_checked_for(node(actual)%token, rule_pointers) .and. may_be_empty(passed_name(actual), 0)) &
          call check_actual(passed_name(actual))
      end if
      if (types(node(actual)%type)%base == b_complex) call write_reference(node(actual)%child)
      if (types(node(actual)%type)%base /= b_complex) call write_value(actual)
    else if (types(node(actual)%type)%base == b_procedure) then
      call write_closure(actual)
    else if (node(actual)%rank > 0) then
      if (may_be_missing(actual)) then
        call write_argument_presence(actual, 0)
        call add_plain(o_if, t_u64)
        call write_raw(actual, .true.)
        call add_plain(o_else, t_none)
        call add(o_constant, t_u64, 0, 0_int64)
        call add_plain(o_end, t_none)
      else
        call write_raw(actual, .true.)
      end if
      if (types(node(actual)%type)%base == b_character) call write_length(actual)
      if (types(node(actual)%type)%base == b_character) count = count + 1
    else if (is_hollerith(actual)) then
      call write_hollerith_argument(actual)
      count = count + 1
    else if (types(node(actual)%type)%base == b_character) then
      call write_text(actual)
      count = count + 1
    else
      call write_reference(actual)
    end if
  end subroutine write_references

  ! A procedure as a value: the address of its address and of the local memory of the procedure around it
  recursive subroutine write_closure(n)
    integer, intent(in) :: n
    integer(int64) :: place
    integer :: s, name, link, twin
    call reserve_local(closure_bytes + 8, 8, place)  ! and the length of its result
    twin = 0
    s = node(n)%symbol
    if (is_null(n)) then
      call clear(place, closure_bytes)
      call add(o_local, t_none, 0, place)
      return
    end if
    if (.not. is_procedure_value(n)) then
      if (.not. is_extended .or. types(node(n)%type)%base == b_procedure) &
        call reject(node(n)%token, 'procedure not supported here')
      call add(o_local, t_none, 0, place)            ! an old call with a number for a procedure that is never called
      call write_reference(n)
      call add_plain(o_store, t_u64)
      call add(o_local, t_none, 0, place + 8)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_store, t_u64)
      call add(o_local, t_none, 0, place)
      return
    end if
    if (node(n)%kind == e_call) then
      call write_call(n, place)
      call add(o_local, t_none, 0, place)
      return
    end if
    if (node(n)%kind == e_member) then
      if (symbol(s)%kind /= s_component) call reject(node(n)%token, 'procedure not supported here')
      call unpack_component(n, place)
      call add(o_local, t_none, 0, place)
      return
    end if
    if (symbol(s)%argument > 0 .or. symbol(s)%kind == s_variable) then
      call write_home(s)
      return
    end if
    if (symbol(s)%kind == s_generic) then
      if (symbol(s)%result > 0) s = symbol(s)%result
    end if
    if (symbol(s)%kind == s_intrinsic .or. symbol(s)%kind == s_generic) call find_intrinsic_procedure(n, s)
    name = int(symbol(s)%place)
    if (needs_adapter(s)) call request_adapter(s, name)
    call note_call(s, 0)
    if (is_linked) then
      ! C has an external procedure with bind(c) itself, or note_export has noted it
      link = 0
      if (.not. symbol(s)%is_external .or. c_name(s) == 0) call note_twin(s, name, link)
      if (link > 0 .and. .not. makes_objects) then   ! objects have stubs, see closure_stubs.a2
        call add(o_address, t_none, link, 0_int64)
        call write_link(s)
        call add_plain(o_store, t_u64)
      end if
      if (is_elsewhere(s)) call find_twin(name, twin)
    end if
    call add(o_local, t_none, 0, place)
    call add(o_procedure_address, t_none, name, 0_int64)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, place + 8)
    if (is_internal(s)) then
      call write_link(s)
    else if (twin > 0) then                          ! c_address finds what C calls behind a procedure of another object file
      call add(o_procedure_address, t_none, twin, 0_int64)
    else
      call add(o_constant, t_u64, 0, 0_int64)
    end if
    call add_plain(o_store, t_u64)
    if (symbol(s)%type > 0) then
      if (types(symbol(s)%type)%base == b_character .and. (types(symbol(s)%type)%length >= 0 .or. symbol(s)%length > 0)) then
        call add(o_local, t_none, 0, place + closure_bytes)
        call write_external_length(s)
        call add_plain(o_store, t_i64)
      end if
    end if
    call add(o_local, t_none, 0, place)
  end subroutine write_closure

  ! A component has one word: the address of the procedure, or that of the two words with the sign bit, which no address has
  recursive subroutine unpack_component(n, place)
    integer, intent(in) :: n
    integer(int64), intent(in) :: place
    call add(o_local, t_none, 0, place)
    call write_component_address(n)
    call add_plain(o_load, t_u64)
    call add_plain(o_store, t_u64)
    call set_local(place + 8, t_u64, 0_int64)
    call load_local(place, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call open_block(o_if)
    call add(o_local, t_none, 0, place)
    call load_local(place, t_u64)
    call add_number(o_and, t_u64, 9223372036854775807_int64)
    call add(o_constant, t_u64, 0, closure_bytes)
    call add_plain(o_copy_memory, t_none)
    call close_block()
  end subroutine unpack_component

  recursive subroutine store_packed(to, value)       ! to: place of the address of the component
    integer(int64), intent(in) :: to
    integer, intent(in) :: value
    integer(int64) :: closure
    call open_address(closure)
    call write_closure(value)
    call add_plain(o_store, t_u64)
    call pack_closure(to, closure)
  end subroutine store_packed

  subroutine pack_closure(to, closure)               ! places of addresses
    integer(int64), intent(in) :: to, closure
    call load_local(to, t_u64)
    call load_local(closure, t_u64)
    call add_offset(8_int64)
    call add_plain(o_load, t_u64)
    call load_local(closure, t_u64)
    call add_plain(o_load, t_u64)
    call add(o_call, t_i64, n_pack_closure, 2_int64)
    call add_plain(o_store, t_i64)
  end subroutine pack_closure

  function is_packed(n) result(answer)               ! a procedure pointer that is a component
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_member .or. node(n)%symbol == 0) return
    answer = symbol(node(n)%symbol)%kind == s_component .and. symbol(node(n)%symbol)%is_procedure
  end function is_packed

  subroutine find_intrinsic_procedure(n, s)          ! that can stand as an argument (16.8)
    integer, intent(in) :: n
    integer, intent(inout) :: s
    call find_specific(s)
    if (.not. is_procedure_kind(s)) call reject(node(n)%token, 'not supported as an argument')
  end subroutine find_intrinsic_procedure

  subroutine request_adapter(s, name)
    integer, intent(in) :: s
    integer, intent(out) :: name
    call name_adapter(s, name)
    call add_request(r_adapter, s, name)
  end subroutine request_adapter

  ! ------ Procedures of types. Their numbers in the table are the same in all types that extend one

  recursive function count_bindings(type) result(count)          ! type: symbol
    integer, intent(in) :: type
    integer :: count, e
    count = 0
    if (symbol(type)%parent > 0) count = count_bindings(symbol(type)%parent)
    if (symbol(type)%inner == 0) return
    e = scope(symbol(type)%inner)%first
    do while (e > 0)
      if (is_new_binding(type, entry(e)%symbol)) count = count + 1
      e = entry(e)%next
    end do
  end function count_bindings

  function is_new_binding(type, s) result(answer)    ! no other procedure for one of the extended type
    integer, intent(in) :: type, s
    logical :: answer
    answer = symbol(s)%kind == s_binding .and. symbol(s)%scope == symbol(type)%inner
    if (answer) answer = first_binding(s) == s
  end function is_new_binding

  function binding_number(s) result(number)          ! from 1
    integer, intent(in) :: s
    integer :: number, first, type, e
    first = first_binding(s)
    type = scope(symbol(first)%scope)%owner
    number = 0
    if (symbol(type)%parent > 0) number = count_bindings(symbol(type)%parent)
    e = scope(symbol(type)%inner)%first
    do while (e > 0)
      if (is_new_binding(type, entry(e)%symbol)) then
        number = number + 1
        if (entry(e)%symbol == first) return
      end if
      e = entry(e)%next
    end do
  end function binding_number

  ! ------ Procedures of the runtime library

  ! place: of a result that is no single value, -1: none or on the stack
  recursive subroutine write_library_call(s, slot, count, place)
    integer, intent(in) :: s, count
    integer, intent(in) :: slot(:)
    integer(int64), intent(in) :: place
    integer(int64) :: back_place(20)
    integer :: back_node(20), back_type(20)
    integer :: parameters, backs, form, type, single, name, lanes, called, meaning
    integer(int64) :: number
    parameters = 0
    backs = 0
    if (is_rounding(s)) then
      call reserve_local(8_int64, 8, number)
      call add(o_local, t_none, 0, number)
    end if
    if (symbol(s)%arguments > 1) call save_in_order(scope(symbol(s)%inner)%first, symbol(s)%arguments, slot)
    if (symbol(s)%arguments > 0) &
      call write_library_arguments(scope(symbol(s)%inner)%first, 1, symbol(s)%arguments, slot, count, parameters, &
                                   back_node, back_type, back_place, backs)
    form = result_form(s)
    if (form == f_box) call give_memory(s, place)
    if (form > f_value) then
      call pass_result(s, form, place)
      parameters = parameters + 1
    end if
    type = t_none
    if (form == f_value) type = ir_type(symbol(s)%type)
    if (is_rounding(s)) then
      call add_plain(o_store, t_f64)
      call write_rounding(int(symbol(s)%name), number)
    else
      call find_wide_form(int(symbol(s)%place), single, name, lanes)
      call find_fast_form(int(symbol(s)%place), called, form, meaning)
      if (form > 0) call add(o_pure, t_none, form, int(meaning, int64))
      if (single > 0) call add(o_pure, t_none, single, 1_int64)
      if (name > 0) call add(o_pure, t_none, name, int(lanes, int64))
      if (is_fused_operation(int(symbol(s)%place))) then           ! the numbers stand in front of it, the first one last
        call add_plain(o_multiply, type)
        call add_plain(o_one_rounding, t_none)
        call add_plain(o_add, type)
      else
        call add(o_call, type, called, int(parameters, int64))
      end if
    end if
    do while (backs > 0)
      type = ir_type(node(back_node(backs))%type)
      if (may_be_missing(back_node(backs))) then
        call write_presence(node(back_node(backs))%symbol)
        call open_block(o_if)
      end if
      call write_address(back_node(backs))
      call load_local(back_place(backs), back_type(backs))
      call convert(back_type(backs), type)
      call add_plain(o_store, type)
      if (may_be_missing(back_node(backs))) call close_block()
      backs = backs - 1
    end do
  end subroutine write_library_call

  recursive subroutine write_library_arguments(e, number, last, slot, count, parameters, back_node, back_type, back_place, backs)
    integer, intent(in) :: e, number, last, count
    integer, intent(in) :: slot(:)
    integer, intent(inout) :: parameters, backs
    integer, intent(inout) :: back_node(:), back_type(:)
    integer(int64), intent(inout) :: back_place(:)
    integer :: d, a, form
    if (number < last) call write_library_arguments(entry(e)%next, number + 1, last, slot, count, parameters, back_node, &
                                                    back_type, back_place, backs)
    d = entry(e)%symbol
    a = 0
    if (number <= count) a = slot(number)
    form = passing_of(d, .true.)
    parameters = parameters + parameter_count(d)
    if (a == 0) then
      if (.not. symbol(d)%is_optional) call reject(symbol(d)%token, 'argument of the runtime library missing')
      call add(o_constant, t_u64, 0, 0_int64)
      if (form == f_text) call add(o_constant, t_i32, 0, 0_int64)
      return
    end if
    if (symbol(d)%is_optional .and. may_be_missing(a)) then
      call write_presence(node(a)%symbol)
      call add_plain(o_if, t_u64)
      call write_library_argument(a, d, form, backs, back_node, back_type, back_place)
      call add_plain(o_else, t_none)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_end, t_none)
      if (form /= f_text) return
      call write_presence(node(a)%symbol)
      call add_plain(o_if, t_i32)
      call write_length(a)
      call add_plain(o_else, t_none)
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_end, t_none)
      return
    end if
    if (form == f_text) then
      call write_text(a)
    else
      call write_library_argument(a, d, form, backs, back_node, back_type, back_place)
    end if
  end subroutine write_library_arguments

  recursive subroutine write_library_argument(a, d, form, backs, back_node, back_type, back_place)  ! of a text only the address
    integer, intent(in) :: a, d, form
    integer, intent(inout) :: backs
    integer, intent(inout) :: back_node(:), back_type(:)
    integer(int64), intent(inout) :: back_place(:)
    integer(int64) :: x
    integer :: type
    type = symbol(d)%type
    if (form == f_text) then                         ! a name
      call write_text_address(a)
    else if (types(node(a)%type)%base == b_procedure) then       ! for signal
      call write_place(a)
      call convert(t_u64, ir_type(type))
    else if (form == f_value) then
      call write_as(a, ir_type(type))
    else if (is_library_box(type)) then
      call write_box(a, .false.)
    else if (types(type)%base == b_complex) then
      call reserve_local(bytes_of(type), 8, x)
      call write_complex(a, ir_type(type), x)
      call add(o_local, t_none, 0, x)
    else if (is_value_type(type) .and. symbol(d)%rank == 0) then
      call reserve_local(16_int64, 8, x)
      if (symbol(d)%intent /= intent_out) then
        call add(o_local, t_none, 0, x)
        call write_as(a, ir_type(type))
        call add_plain(o_store, ir_type(type))
      end if
      call add(o_local, t_none, 0, x)
      if (symbol(d)%intent == intent_in) return
      backs = backs + 1
      back_node(backs) = a
      back_type(backs) = ir_type(type)
      back_place(backs) = x
    else
      call write_reference(a)
    end if
  end subroutine write_library_argument

  function is_library_box(type) result(answer)       ! such an argument is the box of any array
    integer, intent(in) :: type
    logical :: answer
    answer = .false.
    if (types(type)%base == b_derived) answer = symbol(types(type)%symbol)%name == w_box
  end function is_library_box

  ! The procedure for an intrinsic one and the type of an argument: its name and a letter for the type, then the kind
  subroutine find_library(n, a, s)
    integer, intent(in) :: n, a
    integer, intent(out) :: s
    integer :: name, base, kind, last
    name = intrinsic_name(n)
    if (is_named(n, 'atan') .and. node(node(node(n)%child)%next)%next > 0) call enter_text(spelling, 'atan2', name)
    base = types(node(a)%type)%base
    kind = types(node(a)%type)%kind
    if (is_named(n, 'atan') .and. base == b_real) kind = types(node(n)%type)%kind          ! atan(y, x) with two kinds
    if ((is_named(n, 'bessel_jn') .or. is_named(n, 'bessel_yn')) .and. node(a)%next > 0) then
      last = node(a)%next
      if (node(last)%next > 0) last = node(last)%next
      if (types(node(last)%type)%kind > 8) base = b_real
      if (base == b_real) kind = types(node(last)%type)%kind
    end if
    s = 0
    if (is_named(n, 'tokenize')) then
      if (is_position(n)) base = 0
      if (base == 0 .and. kind == 4) call reject(node(node(n)%child)%token, 'positions in a text of kind 4')
    end if
    select case (base)
    case (b_real)
      if (node(n)%type > 0) then
        if (is_wide(node(n)%type) .and. types(node(n)%type)%base == b_integer) call find_procedure(name, '_long', s)
      end if
      if (s > 0) return
      if (kind == 2) call find_procedure(name, '_r2', s)
      if (kind == 4 .and. has_wide_functions .and. runs_on_fma .and. is_linked) call find_procedure(name, '_short_r4', s)
      if (s == 0 .and. kind <= 4) call find_procedure(name, '_r4', s)
      if (kind == 10) call find_procedure(name, '_r10', s)
      if (s == 0 .and. kind > 8) call find_procedure(name, '_r16', s)
      if (s == 0) call find_procedure(name, '_r8', s)
    case (b_complex)
      if (kind > 8) call find_procedure(name, '_c16', s)
      if (s == 0) call find_procedure(name, '_c8', s)
    case (b_character)
      if (kind == 4) call find_procedure(name, '_w', s)
      if (s == 0) call find_procedure(name, '_t', s)
    case (b_logical)
      call find_procedure(name, '_l', s)
    end select
    if (is_unsigned(node(a)%type)) then              ! only where the bits of a number with sign are not enough
      if (kind == 1) call find_procedure(name, '_u1', s)
      if (kind == 2) call find_procedure(name, '_u2', s)
      if (kind == 4) call find_procedure(name, '_u4', s)
      if (kind == 8) call find_procedure(name, '_u8', s)
      if (kind == 16) call find_procedure(name, '_u16', s)
      if (s > 0) return
    end if
    if (base == b_integer .and. kind == 1) call find_procedure(name, '_i1', s)
    if (base == b_integer .and. kind == 2) call find_procedure(name, '_i2', s)
    if (base == b_integer .and. kind == 4) call find_procedure(name, '_i4', s)
    if (base == b_integer .and. kind == 16) call find_procedure(name, '_i16', s)
    if (s == 0 .and. (base == b_integer .or. base == b_logical)) call find_procedure(name, '_i8', s)
    if (s == 0) call find_for_all_types(name, s)
    if (s == 0) call reject(node(node(n)%child)%token, 'not supported here')
  end subroutine find_library

  function is_position(n) result(answer)             ! tokenize gives numbers
    integer, intent(in) :: n
    logical :: answer
    integer :: slot(12)
    call fill_intrinsic_slots(n, slot)
    answer = .false.
    if (slot(3) > 0) answer = types(node(slot(3))%type)%base == b_integer
  end function is_position

  subroutine add_library_name(n, s)                  ! the same without arguments
    integer, intent(in) :: n
    integer, intent(out) :: s
    call find_for_all_types(intrinsic_name(n), s)
    if (s == 0) call reject(node(node(n)%child)%token, 'not supported here')
  end subroutine add_library_name

  subroutine find_for_all_types(name, s)
    integer, intent(in) :: name
    integer, intent(out) :: s
    s = 0
    if (lacks_real_10) call find_procedure(name, '_without_10', s)
    if (s == 0) call find_procedure(name, '_any', s)
  end subroutine find_for_all_types

  function intrinsic_name(n) result(name)            ! whatever the program calls it. The name for all types: exp for dexp
    integer, intent(in) :: n
    integer :: name, s, i
    name = token(node(node(n)%child)%token)%value
    s = node(node(n)%child)%symbol
    if (s > 0) then
      if (symbol(s)%kind == s_intrinsic) name = symbol(s)%name
    end if
    if (name == last_name) then
      name = last_generic
      return
    end if
    last_name = name
    do i = 1, size(old_name)
      if (old_name(i) == last_name) name = generic_name(i)
    end do
    last_generic = name
  end function intrinsic_name

  subroutine enter_old_names()
    integer :: count
    count = 0
    call enter_pairs('alog log,dlog log,clog log,alog10 log10,dlog10 log10,dexp exp,cexp exp,dsin sin,csin sin,', count)
    call enter_pairs('dcos cos,ccos cos,dtan tan,dasin asin,dacos acos,datan atan,datan2 atan2,dsinh sinh,', count)
    call enter_pairs('dcosh cosh,dtanh tanh,dsqrt sqrt,csqrt sqrt,dint aint,dnint anint,idnint nint,amod mod,', count)
    call enter_pairs('dmod mod,cabs abs,dabs abs,iabs abs,cdabs abs,cdexp exp,cdlog log,cdsqrt sqrt,cdsin sin,', count)
    call enter_pairs('cdcos cos,dsign sign,isign sign,ddim dim,idim dim,amax0 max,amax1 max,dmax1 max,max0 max,', count)
    call enter_pairs('max1 max,amin0 min,amin1 min,dmin1 min,min0 min,min1 min,dconjg conjg,dcmplx cmplx,complex cmplx,', count)
    call enter_pairs('imag aimag,dimag aimag,imagpart aimag,dreal real,realpart real,dfloat dble,float dble,', count)
    call enter_pairs('sngl dble,ifix dble,idint dble,derf erf,derfc erfc,dgamma gamma,algama log_gamma,', count)
    call enter_pairs('dlgama log_gamma,alngam log_gamma,dasinh asinh,dacosh acosh,datanh atanh,besj0 bessel_j0,', count)
    call enter_pairs('dbesj0 bessel_j0,besj1 bessel_j1,dbesj1 bessel_j1,besy0 bessel_y0,dbesy0 bessel_y0,', count)
    call enter_pairs('besy1 bessel_y1,dbesy1 bessel_y1,besjn bessel_jn,dbesjn bessel_jn,besyn bessel_yn,', count)
    call enter_pairs('dbesyn bessel_yn,zabs abs,zexp exp,zlog log,zsqrt sqrt,zsin sin,zcos cos,lshift shiftl,', count)
    call enter_pairs('rshift shifta,lgamma log_gamma,dacosd acosd,dasind asind,datand atand,datan2d atan2d,', count)
    call enter_pairs('dcosd cosd,dsind sind,dtand tand,dcotan cotan,dcotand cotand,lnblnk len_trim,', count)
  end subroutine enter_old_names

  subroutine enter_pairs(text, count)                ! an old name, a blank, the new name, a comma
    character(len=*), intent(in) :: text
    integer, intent(inout) :: count
    integer :: first, blank, i
    first = 1
    blank = 1
    do i = 1, len(text)
      if (text(i:i) == ' ') blank = i
      if (text(i:i) == ',') then
        count = count + 1
        call enter_text(spelling, text(first:blank - 1), old_name(count))
        call enter_text(spelling, text(blank + 1:i - 1), generic_name(count))
        first = i + 1
      end if
    end do
  end subroutine enter_pairs

  function is_named(n, text) result(answer)          ! an intrinsic procedure
    integer, intent(in) :: n
    character(len=*), intent(in) :: text
    logical :: answer
    integer :: name, first, i
    name = intrinsic_name(n)
    first = spelling%first(name)
    answer = spelling%first(name + 1) - first == len(text)
    if (.not. answer) return
    do i = 1, len(text)
      if (spelling%text%c(first + i - 1) /= text(i:i)) answer = .false.
    end do
  end function is_named

  ! The arguments of an intrinsic procedure in the order of its table, 0: missing. The argument kind is left out
  subroutine fill_intrinsic_slots(n, slot)
    integer, intent(in) :: n
    integer, intent(inout) :: slot(:)
    integer :: a, i, k, number, place, value
    number = node(n)%symbol
    do i = 1, size(slot)
      slot(i) = 0
    end do
    a = node(node(n)%child)%next
    place = 0
    do while (a > 0)
      place = place + 1
      value = a
      i = place
      if (node(a)%kind == e_named) then
        value = node(a)%child
        do k = 1, intrinsic(number)%count
          if (argument(intrinsic(number)%first + k - 1)%name == token(node(a)%token)%value) i = k
        end do
      end if
      if (i < intrinsic(number)%count .and. types(node(value)%type)%base == b_logical) then
        if (is_dim(number, i)) then                  ! sum(a, mask), and minloc(a, mask, kind)
          i = i + 1
          place = place + 1
        end if
      end if
      if (i <= size(slot) .and. node(value)%kind /= e_empty) slot(i) = value
      a = node(a)%next
    end do
    k = 0
    do i = 1, min(intrinsic(number)%count, size(slot))
      if (argument(intrinsic(number)%first + i - 1)%name == n_kind) cycle
      k = k + 1
      slot(k) = slot(i)
    end do
    do i = k + 1, min(intrinsic(number)%count, size(slot))
      slot(i) = 0
    end do
  end subroutine fill_intrinsic_slots

  function is_dim(number, i) result(answer)          ! argument i of this intrinsic procedure is the number of a dimension
    integer, intent(in) :: number, i
    logical :: answer
    integer :: name
    name = argument(intrinsic(number)%first + i - 1)%name
    answer = name == w_dim
  end function is_dim

  recursive subroutine write_library_intrinsic(n, slot, place)
    integer, intent(in) :: n
    integer, intent(in) :: slot(:)
    integer(int64), intent(in) :: place
    integer :: s
    if (slot(1) == 0) call add_library_name(n, s)
    if (slot(1) > 0) call find_library(n, slot(1), s)
    call write_library_call(s, slot, size(slot), place)
  end subroutine write_library_intrinsic

  ! ------ Intrinsic procedures with one integer, logical or real value

  function largest(type) result(bits)
    integer, intent(in) :: type
    integer(int64) :: bits
    select case (type)
    case (t_f32)
      bits = 2139095039
    case (t_f64)
      bits = 9218868437227405311_int64
    case (t_f16)                                     ! as a number of kind 8
      bits = 4679235614791434240_int64
    case (t_x10, t_x16)                              ! infinite, as a number of kind 8
      bits = 9218868437227405312_int64
    case (t_u8, t_u16, t_u32)
      bits = ishft(1_int64, 8*type_bytes(type)) - 1
    case (t_u64)
      bits = -1
    case default
      bits = ishft(9223372036854775807_int64, 8*type_bytes(type) - 64)
    end select
  end function largest

  subroutine set_wide_extreme(place, type, which)    ! 1: the largest number, 2: the smallest one, 3: tiny, 4: epsilon
    integer(int64), intent(in) :: place
    integer, intent(in) :: type, which
    integer(int64) :: first, second
    first = -1
    if (which > 2) first = 0
    if (type == t_u128) then
      if (which == 2) first = 0
      second = first
    else if (type == t_i128) then
      second = 9223372036854775807_int64
      if (which == 2) first = 0
      if (which == 2) second = -second - 1
    else if (type == t_x16) then
      second = 9223090561878065151_int64
      if (which == 2) second = ior(second, ishft(1_int64, 63))
      if (which == 3) second = 281474976710656_int64
      if (which == 4) second = 4579879346059083776_int64
    else
      second = 32766
      if (which == 2) second = 65534
      if (which == 3) second = 1
      if (which == 4) second = 16320
      if (which > 2) first = ishft(1_int64, 63)
    end if
    call set_local(place, t_i64, first)
    call set_local(place + 8, t_i64, second)
  end subroutine set_wide_extreme

  subroutine write_wide_extreme(type, which)
    integer, intent(in) :: type, which
    integer(int64) :: place
    call reserve_local(16_int64, 8, place)
    call set_wide_extreme(place, type, which)
    call add(o_local, t_none, 0, place)
  end subroutine write_wide_extreme

  subroutine judge_gaps(a, way)                       ! is_contiguous. 1: with less than two elements, 2: always, 3: never, 0: known later
    integer, intent(in) :: a
    integer, intent(out) :: way
    way = 0
    if (has_vector(a)) then
      way = 1
    else if (is_without_gaps(a)) then                ! even if it is not there
      way = 2
    else if (is_part_of_elements(a)) then            ! also if the type has no other component, as with gfortran
      way = 3
    else if (has_step(a)) then                       ! of elements without bytes
      way = 3
    end if
  end subroutine judge_gaps

  recursive subroutine write_intrinsic(n, type)
    integer, intent(in) :: n, type
    integer :: slot(12)
    integer :: a, b, own, bits, kind, way
    integer(int64) :: value, place
    logical :: is_done, is_complex
    is_complex = .false.
    call fill_intrinsic_slots(n, slot)
    a = slot(1)
    b = slot(2)
    bits = 8*type_bytes(type)
    own = t_i32
    if (a > 0) then
      if (is_value_type(node(a)%type)) own = ir_type(node(a)%type)
      is_complex = types(node(a)%type)%base == b_complex
    end if
    call write_reduction_or_nothing(n, slot, -1_int64, is_done)
    if (is_done) return
    select case (intrinsic(node(n)%symbol)%rule)
    case (i_iand)
      call write_two(a, b, type, o_and)
    case (i_ior)
      call write_two(a, b, type, o_or)
    case (i_ieor)
      call write_two(a, b, type, o_xor)
    case (i_not)
      call write_as(a, type)
      call add_number(o_xor, type, -1_int64)
    case (i_ibset, i_ibclr)
      call write_as(a, type)
      call add(o_constant, type, 0, 1_int64)
      call write_as(b, t_i32)
      call add_plain(o_shift_left, type)
      if (intrinsic(node(n)%symbol)%rule == i_ibclr) call add_number(o_xor, type, -1_int64)
      if (intrinsic(node(n)%symbol)%rule == i_ibclr) call add_plain(o_and, type)
      if (intrinsic(node(n)%symbol)%rule == i_ibset) call add_plain(o_or, type)
    case (i_btest)
      call write_as(a, own)
      call write_as(b, t_i32)
      call add_plain(o_shift_right, own)
      call add_number(o_and, own, 1_int64)
      call convert(own, type)
    case (i_shiftl, i_shiftr, i_shifta)
      call write_plain_shift(a, b, type, intrinsic(node(n)%symbol)%rule)
    case (i_ishft)
      call write_shift(a, b, type)
    case (i_mod)
      if (type_is_real(type)) call write_from_library(n, slot, type)
      if (.not. type_is_real(type)) call write_two(a, b, type, o_remainder)
    case (i_modulo)
      if (is_unsigned(node(a)%type)) call write_two(a, b, type, o_remainder)
      if (is_unsigned(node(a)%type)) return
      if (type_is_real(type) .or. type_bytes(type) > 8) then
        call write_from_library(n, slot, type)
      else
        call write_modulo(a, b, type)
      end if
    case (i_min)
      call write_smallest(node(node(n)%child)%next, type, o_less)
    case (i_max)
      call write_smallest(node(node(n)%child)%next, type, o_greater)
    case (i_abs)
      if (types(node(a)%type)%base == b_complex) call write_from_library(n, slot, type)
      if (types(node(a)%type)%base /= b_complex) call write_absolute(a, type)
    case (i_int, i_real, i_logical)
      call write_as(a, type)
      if (types(node(n)%type)%base == b_logical .and. types(node(a)%type)%base == b_integer) then
        call add(o_constant, type, 0, 0_int64)       ! any number but 0 is true
        call add_plain(o_not_equal, type)
        call convert(t_i32, type)
      end if
    case (i_ichar, i_iachar)
      if (is_one_character(a)) then
        call write_character(a)
      else
        call write_text_address(a)
        call add_plain(o_load, character_type(a))
      end if
      call convert(character_type(a), type)
    case (i_len)
      call write_character_count(a)
      call convert(t_i32, type)
    case (i_index)
      if (slot(3) > 0 .or. types(node(a)%type)%kind == 4) then
        call write_from_library(n, slot, type)
      else
        call write_text(b)
        call write_text(a)
        call add(o_call, t_i32, n_find, 4_int64)
        call convert(t_i32, type)
      end if
    case (i_len_trim)
      call write_text(a)
      call call_trimmed(a)
      if (types(node(a)%type)%kind == 4) call add_number(o_divide, t_i32, 4_int64)
      call convert(t_i32, type)
    case (i_merge)
      call save_choices(a, b)
      call write_condition(slot(3))
      call add_plain(o_if, type)
      call write_as(a, type)
      call add_plain(o_else, t_none)
      call write_as(b, type)
      call add_plain(o_end, t_none)
    case (i_allocated)
      call write_box_address(a)
      call load_box_field(d_address, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call convert(t_i32, type)
    case (i_associated)
      call write_association(a, b)
      call convert(t_i32, type)
    case (i_present)
      call write_presence(node(a)%symbol)
      call convert(t_i32, type)
    case (i_size)
      call write_size(a, b)
      call convert(t_i64, type)
    case (i_lbound, i_ubound)
      call write_one_bound(a, b, intrinsic(node(n)%symbol)%rule)
      call convert(t_i64, type)
    case (i_lcobound, i_ucobound, i_this_image)
      call write_cobound(a, b, intrinsic(node(n)%symbol)%rule)
      call convert(t_i64, type)
    case (i_image_index)
      call write_image_index(a, b)
      call convert(t_i64, type)
    case (i_rank)
      if (node(a)%rank < 0) then
        call write_box_address(a)
        call load_box_field(d_rank, t_i8)
        call convert(t_i32, type)
      else
        call add(o_constant, type, 0, int(node(a)%rank, int64))
      end if
    case (i_c_sizeof, i_storage)
      call write_element_bytes(a)
      if (intrinsic(node(n)%symbol)%rule == i_storage) call add_number(o_multiply, t_i64, 8_int64)
      if (intrinsic(node(n)%symbol)%rule == i_c_sizeof .and. node(a)%rank /= 0) then
        call write_size(a, 0)
        call add_plain(o_multiply, t_i64)
      end if
      call convert(t_i64, type)
    case (i_transfer)
      call reserve_local(16_int64, 8, place)
      call write_transfer(n, slot, place)
      call load_local(place, type)
    case (i_huge)
      if (type_bytes(type) == 16) call write_wide_extreme(type, 1)
      if (type_bytes(type) < 16) call add(o_constant, type, 0, largest(type))
    case default
      way = 0
      if (is_named(n, 'is_contiguous')) call judge_gaps(a, way)
      if (way == 1) then
        call write_size(a, 0)
        call add_number(o_less, t_i64, 2_int64)
        call convert(t_i32, type)
      else if (way == 2) then
        call add(o_constant, type, 0, 1_int64)
      else if (way == 3) then
        call add(o_constant, type, 0, 0_int64)
      else if (is_named(n, 'loc')) then
        if (may_be_missing(a)) call write_presence(node(a)%symbol)
        if (may_be_missing(a)) call add_plain(o_if, t_u64)
        call write_place(a)
        if (may_be_missing(a)) call write_zero_instead()
        call convert(t_u64, type)
      else if (is_named(n, 'sqrt')) then
        call write_as(a, type)
        call add_plain(o_square_root, type)
      else if (is_named(n, 'dble') .or. is_named(n, 'real')) then
        call write_as(a, type)
      else if (is_named(n, 'abs') .and. .not. is_complex) then
        call write_absolute(a, type)
      else if (is_named(n, 'sign')) then
        call write_sign(a, b, type)
      else if (is_letter_test(n, slot)) then
        call write_letter_test(a, b, is_named(n, 'verify'))
        call convert(t_i32, type)
      else if (is_named(n, 'tiny') .and. type_bytes(type) == 16) then
        call write_wide_extreme(type, 3)
      else if (is_named(n, 'tiny')) then
        value = 8388608
        if (type == t_f64) value = 4503599627370496_int64
        if (type == t_f16) value = 4544132024016830464_int64
        call add(o_constant, type, 0, value)
      else if (is_named(n, 'epsilon') .and. type_bytes(type) == 16) then
        call write_wide_extreme(type, 4)
      else if (is_named(n, 'epsilon')) then
        value = 872415232
        if (type == t_f64) value = 4372995238176751616_int64
        if (type == t_f16) value = 4562146422526312448_int64
        call add(o_constant, type, 0, value)
      else if (is_named(n, 'aimag')) then
        call reserve_local(32_int64, 8, place)
        call write_complex(a, type, place)
        call load_local(place + type_bytes(type), type)
      else if (is_named(n, 'max') .or. is_named(n, 'min')) then
        kind = type                                  ! max1 compares real numbers and gives an integer
        if (type_is_real(own)) kind = own
        if (is_named(n, 'min')) call write_smallest(node(node(n)%child)%next, kind, o_less)
        if (is_named(n, 'max')) call write_smallest(node(node(n)%child)%next, kind, o_greater)
        call convert(kind, type)
      else if ((own == t_i128 .or. type == t_i128 .or. own == t_u128 .or. type == t_u128) .and. is_bit_function(n)) then
        call write_from_library(n, slot, type)
      else if (is_named(n, 'umaskr') .or. is_named(n, 'umaskl') .or. is_named(n, 'maskr') .or. is_named(n, 'maskl') .or. &
               is_named(n, 'dshiftl') .or. is_named(n, 'dshiftr')) then
        call write_bit_pattern(n, slot, type)
      else if (is_named(n, 'out_of_range')) then
        call write_range_check(slot, type)
      else if (is_named(n, 'dprod')) then
        call write_two(a, b, type, o_multiply)
      else if (is_named(n, 'lge')) then
        call write_comparison_of_texts(a, b, o_greater_equal)
        call convert(t_i32, type)
      else if (is_named(n, 'lgt')) then
        call write_comparison_of_texts(a, b, o_greater)
        call convert(t_i32, type)
      else if (is_named(n, 'lle')) then
        call write_comparison_of_texts(a, b, o_less_equal)
        call convert(t_i32, type)
      else if (is_named(n, 'llt')) then
        call write_comparison_of_texts(a, b, o_less)
        call convert(t_i32, type)
      else if (is_named(n, 'bge') .or. is_named(n, 'bgt') .or. is_named(n, 'ble') .or. is_named(n, 'blt')) then
        call write_bits(a)
        call write_bits(b)
        if (is_named(n, 'bge')) call add_plain(o_greater_equal, t_u64)
        if (is_named(n, 'bgt')) call add_plain(o_greater, t_u64)
        if (is_named(n, 'ble')) call add_plain(o_less_equal, t_u64)
        if (is_named(n, 'blt')) call add_plain(o_less, t_u64)
        call convert(t_i32, type)
      else if (is_named(n, 'leadz')) then
        call write_bits(a)
        call add_plain(o_leading_zeros, t_u64)
        call convert(t_u64, type)
        call add_number(o_subtract, type, 64_int64 - 8*type_bytes(own))
      else if (is_named(n, 'trailz')) then           ! those of 64 bits that are 1 in x - 1 and not in x
        call open_value(place, type)
        call add(o_constant, type, 0, 64_int64)
        call write_bits(a)
        call add_plain(o_duplicate, t_none)
        call add_plain(o_duplicate, t_none)
        call add(o_constant, t_u64, 0, -1_int64)
        call add_plain(o_add, t_u64)
        call add_plain(o_or, t_u64)
        call add_plain(o_xor, t_u64)
        call add_plain(o_leading_zeros, t_u64)
        call convert(t_u64, type)
        call add_plain(o_subtract, type)
        call add_plain(o_store, type)
        call load_smaller(place, type, 8_int64*type_bytes(own))
      else if (is_named(n, 'popcnt') .or. is_named(n, 'poppar')) then
        call write_bit_function(n, a, type)
      else if (is_named(n, 'ibits')) then
        call write_bits(a)
        call write_as(b, t_i32)
        call add_plain(o_shift_right, t_u64)
        call save_value(slot(3))                     ! 0 to 64, but no shift can be by 64
        call add(o_constant, t_u64, 0, -1_int64)
        call write_as(slot(3), t_i32)
        call add_number(o_divide, t_i32, 2_int64)
        call add_plain(o_shift_left, t_u64)
        call write_as(slot(3), t_i32)
        call write_as(slot(3), t_i32)
        call add_number(o_divide, t_i32, 2_int64)
        call add_plain(o_subtract, t_i32)
        call add_plain(o_shift_left, t_u64)
        call add_number(o_xor, t_u64, -1_int64)
        call add_plain(o_and, t_u64)
        call convert(t_u64, type)
      else if (is_named(n, 'ishftc') .and. slot(3) == 0) then
        call write_rotation(a, b, type, bits)
      else if (is_named(n, 'merge_bits')) then
        call write_two(a, slot(3), type, o_and)
        call write_as(b, type)
        call write_as(slot(3), type)
        call add_number(o_xor, type, -1_int64)
        call add_plain(o_and, type)
        call add_plain(o_or, type)
      else if (is_named(n, 'same_type_as') .or. is_named(n, 'extends_type_of')) then
        call write_type_comparison(a, b, is_named(n, 'same_type_as'))
        call convert(t_i32, type)
      else
        call write_from_library(n, slot, type)
      end if
    end select
  end subroutine write_intrinsic

  ! out_of_range(x, mold [, round]). The library gets x as a number with 16 bytes and the kind of mold,
  ! negative for integers without sign
  recursive subroutine write_range_check(slot, type)
    integer, intent(in) :: slot(:), type
    integer :: x, mold, round, name, own
    x = slot(1)
    mold = slot(2)
    round = slot(3)
    own = ir_type(node(x)%type)
    if (round == 0) then
      call add(o_constant, t_i32, 0, 0_int64)
    else if (may_be_missing(round)) then
      call write_presence(node(round)%symbol)
      call add_plain(o_if, t_i32)
      call write_as(round, t_i32)
      call add_plain(o_else, t_none)
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_end, t_none)
    else
      call write_as(round, t_i32)
    end if
    call push_kind(node(mold)%type)
    if (type_is_real(own)) then
      call add(o_constant, t_i32, 0, int(types(node(mold)%type)%base, int64))
      call write_as(x, t_x16)
      call enter_text(spelling, 'ffc_rt_wide.is_real_out', name)
    else
      call add(o_constant, t_i32, 0, int(types(node(mold)%type)%base, int64))
      call push_kind(node(x)%type)
      if (unsigned_of(own) == own) call write_as(x, t_u128)
      if (unsigned_of(own) /= own) call write_as(x, t_i128)
      call enter_text(spelling, 'ffc_rt_wide.is_integer_out', name)
    end if
    if (type_is_real(own)) call add(o_call, t_i32, name, 4_int64)
    if (.not. type_is_real(own)) call add(o_call, t_i32, name, 5_int64)
    call convert(t_i32, type)
  end subroutine write_range_check

  subroutine push_kind(type)
    integer, intent(in) :: type
    integer(int64) :: kind
    kind = types(type)%kind
    if (is_unsigned(type)) kind = -kind
    call add(o_constant, t_i32, 0, kind)
  end subroutine push_kind

  subroutine find_wider(n, s)                        ! maskl(i, 16)
    integer, intent(in) :: n
    integer, intent(inout) :: s
    integer :: wide
    wide = 0
    if (is_named(n, 'maskl') .or. is_named(n, 'maskr')) call find_procedure(intrinsic_name(n), '_i16', wide)
    if (wide > 0) s = wide
  end subroutine find_wider

  function is_bit_function(n) result(answer)         ! that has a version for integers of kind 16 in the library
    integer, intent(in) :: n
    logical :: answer
    integer :: s
    s = 0
    if (.not. is_named(n, 'ishftc')) call find_procedure(intrinsic_name(n), '_i16', s)
    answer = s > 0
  end function is_bit_function

  function is_letter_test(n, slot) result(answer)    ! scan and verify of one letter and a set that is known here
    integer, intent(in) :: n, slot(:)
    logical :: answer
    answer = .false.
    if (.not. is_named(n, 'scan') .and. .not. is_named(n, 'verify')) return
    if (slot(3) > 0 .or. .not. is_one_character(slot(1))) return
    if (types(node(slot(1))%type)%kind /= 1 .or. types(node(slot(2))%type)%kind /= 1) return
    answer = constant_text(slot(2)) > 0
  end function is_letter_test

  recursive subroutine write_letter_test(a, b, is_other)         ! i32: 1 if the letter is in the set, is_other: if it is not
    integer, intent(in) :: a, b
    logical, intent(in) :: is_other
    integer(int64) :: place
    integer :: name
    call write_letter_set(constant_text(b), name)
    call reserve_local(8_int64, 8, place)
    call add(o_local, t_none, 0, place)
    call write_character(a)
    call convert(t_u8, t_i32)
    call add_plain(o_store, t_i32)
    call add(o_address, t_none, name, 0_int64)
    call load_local(place, t_i32)
    call add_number(o_shift_right, t_i32, 3_int64)
    call convert(t_i32, t_u64)
    call add_plain(o_add, t_u64)
    call add_plain(o_load, t_u8)
    call convert(t_u8, t_i32)
    call load_local(place, t_i32)
    call add_number(o_and, t_i32, 7_int64)
    call add_plain(o_shift_right, t_i32)
    call add_number(o_and, t_i32, 1_int64)
    if (is_other) call add_number(o_xor, t_i32, 1_int64)
  end subroutine write_letter_test

  recursive subroutine write_from_library(n, slot, type)
    integer, intent(in) :: n, type
    integer, intent(in) :: slot(:)
    integer :: s
    if (slot(1) == 0) call add_library_name(n, s)
    if (slot(1) > 0) call find_library(n, slot(1), s)
    if ((type == t_i128 .or. type == t_u128) .and. slot(1) > 0) call find_wider(n, s)
    if (.not. is_value_type(symbol(s)%type)) call reject(node(n)%token, 'not supported here')
    call write_library_value(s, slot, size(slot), type)
  end subroutine write_from_library

  recursive subroutine write_two(a, b, type, operation)
    integer, intent(in) :: a, b, type, operation
    call write_as(a, type)
    call write_as(b, type)
    call add_plain(operation, type)
  end subroutine write_two

  recursive subroutine write_bits(n)                 ! of an integer as a number without a sign
    integer, intent(in) :: n
    integer :: own
    own = ir_type(node(n)%type)
    call write_as(n, own)
    call convert(own, unsigned_of(own))
    call convert(unsigned_of(own), t_u64)
  end subroutine write_bits

  recursive subroutine write_bit_function(n, a, type)            ! of the library, for 64 bits
    integer, intent(in) :: n, a, type
    integer :: s
    call find_library(n, a, s)
    call write_bits(a)
    call convert(t_u64, t_i64)
    call add(o_call, ir_type(symbol(s)%type), int(symbol(s)%place), 1_int64)
    call convert(ir_type(symbol(s)%type), type)
  end subroutine write_bit_function

  recursive subroutine write_bit_pattern(n, slot, type)          ! of the library, which gets the number of bits last
    integer, intent(in) :: n, type
    integer, intent(in) :: slot(:)
    integer :: s, count, i
    logical :: has_right
    has_right = is_named(n, 'maskr') .or. is_named(n, 'umaskr')
    count = intrinsic(node(n)%symbol)%count
    if (is_named(n, 'maskl') .or. is_named(n, 'umaskl') .or. has_right) count = 1
    if (.not. has_right) call add(o_constant, t_i64, 0, 8_int64*type_bytes(type))
    do i = count, 1, -1
      call write_as(slot(i), t_i64)
    end do
    if (.not. has_right) count = count + 1
    i = intrinsic_name(n)
    if (is_named(n, 'umaskl')) call enter_text(spelling, 'maskl', i)
    if (is_named(n, 'umaskr')) call enter_text(spelling, 'maskr', i)
    call find_procedure(i, '_i8', s)
    call add(o_call, t_i64, int(symbol(s)%place), int(count, int64))
    call convert(t_i64, type)
  end subroutine write_bit_pattern

  subroutine load_smaller(place, type, most)         ! the local number, but not more than a constant
    integer(int64), intent(in) :: place, most
    integer, intent(in) :: type
    call load_local(place, type)
    call add_number(o_greater, type, most)
    call add_plain(o_if, type)
    call add(o_constant, type, 0, most)
    call add_plain(o_else, t_none)
    call load_local(place, type)
    call add_plain(o_end, t_none)
  end subroutine load_smaller

  recursive subroutine write_smallest(first, type, operation)    ! for greater: the largest
    integer, intent(in) :: first, type, operation
    integer(int64) :: best, next
    integer :: n
    call open_value(best, type)
    call write_as(first, type)
    call add_plain(o_store, type)
    call reserve_local(16_int64, 8, next)
    n = node(first)%next
    do while (n > 0)
      if (node(n)%kind == e_empty) then              ! an absent argument
        n = node(n)%next
        cycle
      end if
      if (type == t_f32 .or. type == t_f64) then     ! the standard leaves it open which zero and what of NaN is the result
        call add(o_local, t_none, 0, best)
        call write_as(n, type)
        call load_local(best, type)
        call add_plain(o_any_order, t_none)
        if (operation == o_less) call add_plain(o_smaller, type)
        if (operation == o_greater) call add_plain(o_larger, type)
        call add_plain(o_store, type)
      else
        call add(o_local, t_none, 0, next)
        call write_as(n, type)
        call add_plain(o_store, type)
        call load_local(next, type)
        call load_local(best, type)
        call add_plain(operation, type)
        call open_block(o_if)
        call copy_local(best, next, type)
        call close_block()
      end if
      n = node(n)%next
    end do
    call load_local(best, type)
  end subroutine write_smallest

  subroutine copy_local(to, from, type)
    integer(int64), intent(in) :: to, from
    integer, intent(in) :: type
    call add(o_local, t_none, 0, to)
    call load_local(from, type)
    call add_plain(o_store, type)
  end subroutine copy_local

  recursive subroutine write_modulo(a, b, type)      ! the remainder, and b more if it has the other sign
    integer, intent(in) :: a, b, type
    integer(int64) :: rest, by, value
    integer :: wide
    logical :: is_known
    wide = type
    if (type_bytes(type) < 4) wide = t_i32
    call find_value(b, value, is_known)
    if (.not. is_known) value = 0
    if (value > 0 .and. iand(value, value - 1) == 0) then          ! a power of 2: the lowest digits, also below 0
      call write_as(a, wide)
      call add_number(o_and, wide, value - 1)
      call convert(wide, type)
      return
    end if
    call open_value(rest, wide)
    call write_as(a, wide)
    if (value > 0) then
      call add_number(o_remainder, wide, value)
      call add_plain(o_store, wide)
      call load_local(rest, wide)
      call add(o_constant, t_i32, 0, int(8*type_bytes(wide) - 1, int64))
      call add_plain(o_shift_right, wide)            ! all bits of a rest below 0
      call add_number(o_and, wide, value)
    else
      call add_plain(o_store, wide)
      call open_value(by, wide)
      call write_as(b, wide)
      call add_plain(o_store, wide)
      call add(o_local, t_none, 0, rest)
      call load_local(rest, wide)
      call load_local(by, wide)
      call add_plain(o_remainder, wide)
      call add_plain(o_store, wide)
      call load_local(rest, wide)
      call load_local(by, wide)
      call add_plain(o_xor, wide)
      call load_local(rest, wide)
      call load_local(rest, wide)
      call add_plain(o_negate, wide)
      call add_plain(o_or, wide)                     ! the sign bit is that of a rest other than 0
      call add_plain(o_and, wide)
      call add(o_constant, t_i32, 0, int(8*type_bytes(wide) - 1, int64))
      call add_plain(o_shift_right, wide)
      call load_local(by, wide)
      call add_plain(o_and, wide)
    end if
    call load_local(rest, wide)
    call add_plain(o_add, wide)
    call convert(wide, type)
  end subroutine write_modulo

  recursive subroutine write_absolute(a, type)
    integer, intent(in) :: a, type
    integer(int64) :: place
    integer :: bits
    if (type > t_i64 .and. type <= t_u64 .or. type == t_u128) then       ! has no sign
      call write_as(a, type)
      return
    end if
    call open_value(place, type)
    call write_as(a, type)
    call add_plain(o_store, type)
    if (type == t_x10 .or. type == t_x16) then
      call add(o_local, t_none, 0, place + 8)
      call load_local(place + 8, t_i64)
      if (type == t_x10) call add_number(o_and, t_i64, 32767_int64)
      if (type == t_x16) call add_number(o_and, t_i64, 9223372036854775807_int64)
      call add_plain(o_store, t_i64)
      call load_local(place, type)
      return
    else if (type_is_real(type)) then                ! without the sign
      bits = t_i64
      if (type == t_f32) bits = t_i32
      if (type == t_f16) bits = t_i16
      call add(o_local, t_none, 0, place)
      call load_local(place, bits)
      call add_number(o_and, bits, ishft(9223372036854775807_int64, 8*type_bytes(type) - 64))
      call add_plain(o_store, bits)
      call load_local(place, type)
      return
    end if
    call load_local(place, type)
    call add_number(o_less, type, 0_int64)
    call add_plain(o_if, type)
    call load_local(place, type)
    call add_plain(o_negate, type)
    call add_plain(o_else, t_none)
    call load_local(place, type)
    call add_plain(o_end, t_none)
  end subroutine write_absolute

  recursive subroutine write_sign(a, b, type)        ! a with the sign of b
    integer, intent(in) :: a, b, type
    integer(int64) :: first, second
    integer :: bits
    call open_value(first, type)
    call write_absolute(a, type)
    call add_plain(o_store, type)
    call open_value(second, type)
    call write_as(b, type)
    call add_plain(o_store, type)
    if (has_unsigned_zeros .and. type_is_real(type)) then
      call load_local(second, type)
      call add_number(o_equal, type, 0_int64)
      call open_block(o_if)
      call clear(second, int(type_bytes(type), int64))
      call close_block()
    end if
    if (type == t_x10 .or. type == t_x16) then
      call add(o_local, t_none, 0, first + 8)
      call load_local(first + 8, t_i64)
      call load_local(second + 8, t_i64)
      if (type == t_x10) call add_number(o_and, t_i64, 32768_int64)
      if (type == t_x16) call add_number(o_and, t_i64, ishft(1_int64, 63))
      call add_plain(o_or, t_i64)
      call add_plain(o_store, t_i64)
      call load_local(first, type)
      return
    else if (type_is_real(type)) then
      bits = t_i64
      if (type == t_f32) bits = t_i32
      if (type == t_f16) bits = t_i16
      call add(o_local, t_none, 0, first)
      call load_local(first, bits)
      call load_local(second, bits)
      call add_number(o_and, bits, ishft(-1_int64, 8*type_bytes(type) - 1))
      call add_plain(o_or, bits)
      call add_plain(o_store, bits)
      call load_local(first, type)
      return
    end if
    call load_local(second, type)
    call add_number(o_less, type, 0_int64)
    call add_plain(o_if, type)
    call load_local(first, type)
    call add_plain(o_negate, type)
    call add_plain(o_else, t_none)
    call load_local(first, type)
    call add_plain(o_end, t_none)
  end subroutine write_sign

  ! shiftl and the others: the count is from 0 to the number of bits, which gives 0 or only the sign
  recursive subroutine write_plain_shift(a, b, type, rule)
    integer, intent(in) :: a, b, type, rule
    integer(int64) :: value, bits, count
    integer :: unsigned
    logical :: is_known
    bits = 8*type_bytes(type)
    call find_value(b, value, is_known)
    if (is_known .and. value < bits) then
      call write_as(a, type)
      unsigned = unsigned_of(type)
      if (rule == i_shiftr) call convert(type, unsigned)
      if (rule /= i_shifta) call add(o_constant, t_i32, 0, value)
      if (rule == i_shiftl) call add_plain(o_shift_left, type)
      if (rule == i_shifta) then
        call convert(type, signed_of(type))
        call add(o_constant, t_i32, 0, value)
        call add_plain(o_shift_right, signed_of(type))
        call convert(signed_of(type), type)
        return
      end if
      if (rule == i_shiftr) call add_plain(o_shift_right, unsigned)
      if (rule == i_shiftr) call convert(unsigned, type)
      return
    end if
    call open_address(count)
    call write_as(b, t_i32)
    call add_plain(o_store, t_i32)
    call load_local(count, t_i32)
    call add_number(o_greater_equal, t_i32, bits)
    if (rule == i_shifta) then
      call open_block(o_if)
      call set_local(count, t_i32, bits - 1)
      call close_block()
      call write_as(a, type)
      call convert(type, signed_of(type))
      call load_local(count, t_i32)
      call add_plain(o_shift_right, signed_of(type))
      call convert(signed_of(type), type)
      return
    end if
    call add_plain(o_if, type)
    call add(o_constant, type, 0, 0_int64)
    call add_plain(o_else, t_none)
    call write_as(a, type)
    if (rule == i_shiftl) then
      call load_local(count, t_i32)
      call add_plain(o_shift_left, type)
    else
      unsigned = unsigned_of(type)
      call convert(type, unsigned)
      call load_local(count, t_i32)
      call add_plain(o_shift_right, unsigned)
      call convert(unsigned, type)
    end if
    call add_plain(o_end, t_none)
  end subroutine write_plain_shift

  recursive subroutine write_rotation(a, b, type, bits)          ! ishftc without a size
    integer, intent(in) :: a, b, type, bits
    integer(int64) :: x, count
    integer :: unsigned
    unsigned = unsigned_of(type)
    call open_value(x, type)
    call write_as(a, type)
    call add_plain(o_store, type)
    call open_address(count)
    call write_as(b, t_i32)                          ! 0 to bits - 1, whatever the sign was
    call add_number(o_and, t_i32, int(bits - 1, int64))
    call add_plain(o_store, t_i32)
    call load_local(x, unsigned)
    call load_local(count, t_i32)
    call add_plain(o_shift_left, unsigned)
    call load_local(x, unsigned)
    call add(o_constant, t_i32, 0, int(bits, int64))
    call load_local(count, t_i32)
    call add_plain(o_subtract, t_i32)
    call add_number(o_and, t_i32, int(bits - 1, int64))
    call add_plain(o_shift_right, unsigned)
    call add_plain(o_or, unsigned)
    call convert(unsigned, type)
  end subroutine write_rotation

  recursive subroutine write_shift(a, b, type)       ! ishft: negative numbers to the right. 0 if all bits are gone
    integer, intent(in) :: a, b, type
    integer(int64) :: value, place, count, bits
    logical :: is_known
    bits = 8*type_bytes(type)
    call find_value(b, value, is_known)
    if (is_known) then
      if (abs(value) >= bits) then
        call add(o_constant, type, 0, 0_int64)
        return
      end if
      call write_as(a, type)
      if (value > 0) then
        call add(o_constant, t_i32, 0, value)
        call add_plain(o_shift_left, type)
      else if (value < 0) then
        call shift_right(type, value, 0_int64)
      end if
      return
    end if
    call open_value(place, type)
    call write_as(a, type)
    call add_plain(o_store, type)
    call open_address(count)
    call write_as(b, t_i32)
    call add_plain(o_store, t_i32)
    call load_local(count, t_i32)
    call add_number(o_less, t_i32, 0_int64)
    call add_plain(o_if, type)
    call load_local(count, t_i32)
    call add_number(o_less_equal, t_i32, -bits)
    call add_plain(o_if, type)
    call add(o_constant, type, 0, 0_int64)
    call add_plain(o_else, t_none)
    call load_local(place, type)
    call shift_right(type, 0_int64, count)
    call add_plain(o_end, t_none)
    call add_plain(o_else, t_none)
    call load_local(count, t_i32)
    call add_number(o_greater_equal, t_i32, bits)
    call add_plain(o_if, type)
    call add(o_constant, type, 0, 0_int64)
    call add_plain(o_else, t_none)
    call load_local(place, type)
    call load_local(count, t_i32)
    call add_plain(o_shift_left, type)
    call add_plain(o_end, t_none)
    call add_plain(o_end, t_none)
  end subroutine write_shift

  subroutine shift_right(type, value, place)         ! by -value, or if that is 0 by the negative of a local variable
    integer, intent(in) :: type
    integer(int64), intent(in) :: value, place
    integer :: unsigned
    unsigned = unsigned_of(type)
    call convert(type, unsigned)
    if (value /= 0) then
      call add(o_constant, t_i32, 0, -value)
    else
      call load_local(place, t_i32)
      call add_plain(o_negate, t_i32)
    end if
    call add_plain(o_shift_right, unsigned)
    call convert(unsigned, type)
  end subroutine shift_right

  recursive subroutine write_association(a, b)       ! associated(a), associated(a, b). i32
    integer, intent(in) :: a, b
    integer(int64) :: place
    logical :: is_object
    is_object = .false.
    if (b > 0) is_object = types(node(a)%type)%base == b_derived .and. types(node(b)%type)%base == b_derived .and. &
                           node(a)%rank == 0 .and. node(b)%rank == 0
    if (is_procedure_value(a)) then
      if (b > 0) then
        call write_same_procedure(a, b)
        return
      end if
      call write_closure(a)
      call add_plain(o_load, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
    else if (b == 0) then
      call write_box(a, .false.)
      call load_box_field(d_address, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
    else if (is_object) then                         ! also of a type without components, as with gfortran
      call open_address(place)
      call write_box(a, .false.)
      call load_box_field(d_address, t_u64)
      call add_plain(o_store, t_u64)
      call write_box(b, .false.)
      call load_box_field(d_address, t_u64)
      call load_local(place, t_u64)
      call add_plain(o_equal, t_u64)
      call load_local(place, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
      call add_plain(o_and, t_i32)
    else
      call write_box(b, .false.)
      call write_box(a, .false.)
      call add(o_call, t_i32, n_is_same, 2_int64)
    end if
  end subroutine write_association

  ! Two internal procedures are the same if they also have the same memory around them. One that came from C is another code, but has
  ! the same address there
  recursive subroutine write_same_procedure(a, b)    ! i32
    integer, intent(in) :: a, b
    integer(int64) :: first, second
    call open_address(first)
    call write_closure(a)
    call add_plain(o_store, t_u64)
    call open_address(second)
    call write_closure(b)
    call add_plain(o_store, t_u64)
    call load_local(first, t_u64)
    call add_plain(o_load, t_u64)
    call load_local(second, t_u64)
    call add_plain(o_load, t_u64)
    call add_plain(o_equal, t_u64)
    call add_plain(o_if, t_i32)
    call load_local(first, t_u64)
    call add_offset(8_int64)
    call add_plain(o_load, t_u64)
    call load_local(second, t_u64)
    call add_offset(8_int64)
    call add_plain(o_load, t_u64)
    call add_plain(o_equal, t_u64)
    if (makes_objects) then                          ! only other object files need the word for C behind a procedure of a module
      call load_local(first, t_u64)
      call add_offset(8_int64)
      call add_plain(o_load, t_u64)
      call add_number(o_equal, t_u64, 0_int64)
      call add_plain(o_or, t_i32)
      call load_local(second, t_u64)
      call add_offset(8_int64)
      call add_plain(o_load, t_u64)
      call add_number(o_equal, t_u64, 0_int64)
      call add_plain(o_or, t_i32)
    end if
    call load_local(first, t_u64)
    call add_plain(o_load, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call add_plain(o_and, t_i32)
    call add_plain(o_else, t_none)
    if (is_linked) then
      call load_local(first, t_u64)
      call add(o_call, t_u64, n_c_address, 1_int64)
      call load_local(second, t_u64)
      call add(o_call, t_u64, n_c_address, 1_int64)
      call add_plain(o_equal, t_u64)
    else
      call add(o_constant, t_i32, 0, 0_int64)
    end if
    call add_plain(o_end, t_none)
  end subroutine write_same_procedure

  recursive subroutine write_dynamic_table(n)        ! without an object it is that of the declared type, 0 for class(*)
    integer, intent(in) :: n
    integer :: name
    logical :: is_open
    is_open = .false.
    if (types(node(n)%type)%is_class .and. (node(n)%kind == e_name .or. node(n)%kind == e_member)) &
      is_open = symbol(node(n)%symbol)%is_allocatable .or. symbol(node(n)%symbol)%is_pointer .or. &
                types(node(n)%type)%base == b_any .and. symbol(node(n)%symbol)%argument > 0        ! it gets one without a value
    if (.not. is_open) then
      call write_table(n)
      return
    end if
    if (types(node(n)%type)%base == b_any .and. symbol(node(n)%symbol)%is_pointer) then
      call write_table(n)                            ! it can have the type of a pointer without a target
      return
    end if
    call write_box_address(n)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call add_plain(o_if, t_u64)
    call write_table(n)
    call add_plain(o_else, t_none)
    if (types(node(n)%type)%base == b_derived) then
      call request_type(r_table, symbol(types(node(n)%type)%symbol)%type, name)
      call add(o_address, t_none, name, 0_int64)
    else
      call add(o_constant, t_u64, 0, 0_int64)
    end if
    call add_plain(o_end, t_none)
  end subroutine write_dynamic_table

  recursive subroutine write_type_comparison(a, b, is_same)      ! same_type_as, extends_type_of. i32
    integer, intent(in) :: a, b
    logical, intent(in) :: is_same
    integer(int64) :: type, base
    if (is_same) then
      call open_address(type)
      call write_dynamic_table(a)
      call add_plain(o_store, t_u64)
      call open_address(base)
      call write_dynamic_table(b)
      call add_plain(o_store, t_u64)
      call write_family(type)
      call write_family(base)
      call add_plain(o_equal, t_u64)
      call load_local(type, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)   ! class(*) without a type
      call add_plain(o_and, t_i32)
      return
    end if
    call open_address(type)
    call write_dynamic_table(a)
    call add_plain(o_store, t_u64)
    call open_address(base)
    call write_dynamic_table(b)
    call add_plain(o_store, t_u64)
    call write_extension_test(type, base, .false.)
    if (types(node(b)%type)%base /= b_any .or. .not. has_box(b)) return
    call write_box_address(b)                        ! a class(*) without a value has no type, which all others extend
    call load_box_field(d_address, t_u64)
    call add_number(o_equal, t_u64, 0_int64)
    call add_plain(o_or, t_i32)
  end subroutine write_type_comparison

  subroutine write_family(table)                     ! what types that differ only in their kinds have in common, for others the table
    integer(int64), intent(in) :: table
    call load_local(table, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call add_plain(o_if, t_u64)
    call load_local(table, t_u64)
    call load_box_field(table_family, t_u64)
    call add_plain(o_else, t_none)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_end, t_none)
    call add_number(o_not_equal, t_u64, 0_int64)
    call add_plain(o_if, t_u64)
    call load_local(table, t_u64)
    call load_box_field(table_family, t_u64)
    call add_plain(o_else, t_none)
    call load_local(table, t_u64)
    call add_plain(o_end, t_none)
  end subroutine write_family

  function family_number(s) result(number)           ! of the declaration with parameters: larger than every address
    integer, intent(in) :: s
    integer(int64) :: number
    integer :: owner
    number = 0
    if (.not. is_same_everywhere(symbol(s)%type)) number = s
    call add_letters(symbol(s)%name, number)
    owner = scope(symbol(s)%scope)%owner
    if (owner > 0) call add_letters(symbol(owner)%name, number)
    number = number + 4611686018427387904_int64
  end function family_number

  subroutine add_letters(name, number)
    integer, intent(in) :: name
    integer(int64), intent(inout) :: number
    integer :: i
    do i = spelling%first(name), spelling%first(name + 1) - 1
      number = mod(131*number + ichar(spelling%text%c(i)), 36028797018963913_int64)
    end do
  end subroutine add_letters

  ! The places have the addresses of two tables: whether the first type is the second one or extends it. i32. Changes the first place
  subroutine write_extension_test(type, base, has_kinds)         ! has_kinds: other kinds make another type
    integer(int64), intent(in) :: type, base
    logical, intent(in) :: has_kinds
    call open_block(o_block)
    call open_block(o_loop)
    if (has_kinds) then
      call load_local(type, t_u64)
      call load_local(base, t_u64)
    else
      call write_family(type)
      call write_family(base)
    end if
    call add_plain(o_equal, t_u64)
    call load_local(type, t_u64)
    call add_number(o_equal, t_u64, 0_int64)
    call add_plain(o_or, t_i32)
    call branch(depth - 1, .true.)
    call add(o_local, t_none, 0, type)
    call load_local(type, t_u64)
    call load_box_field(table_parent, t_u64)
    call add_plain(o_store, t_u64)
    call branch(depth, .false.)
    call close_block()
    call close_block()
    call load_local(type, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
  end subroutine write_extension_test

  ! ------ Bounds of arrays

  function is_whole(a) result(answer)                ! a variable or component with bounds of its own
    integer, intent(in) :: a
    logical :: answer
    answer = node(a)%kind == e_name
    if (node(a)%kind == e_member) answer = node(node(a)%child)%rank == 0
    if (answer) answer = symbol(node(a)%symbol)%token > 0
  end function is_whole

  recursive subroutine open_bounds(a, box)
    integer, intent(in) :: a
    integer(int64), intent(out) :: box
    box = -1
    if (is_whole(a) .and. .not. is_prepared(a)) then
      if (checks_pointers) then
        if (is_checked_for(node(a)%token, rule_pointers) .and. may_be_empty(a, 0) .and. .not. may_be_missing(a)) &
          call check_actual(a)
      end if
      call open_array(a, box)
    else
      call prepare(a)
    end if
  end subroutine open_bounds

  recursive subroutine write_bound(a, box, k, rule)  ! i_size, i_lbound or i_ubound of dimension k. i64
    integer, intent(in) :: a, k, rule
    integer(int64), intent(in) :: box
    logical :: has_own
    has_own = is_whole(a) .and. .not. is_prepared(a)
    if (rule == i_size .or. .not. has_own) then
      if (rule == i_lbound) call add(o_constant, t_i64, 0, 1_int64)
      if (rule == i_lbound) return
      if (has_own) call write_array_field(a, box, k, d_extent)
      if (.not. has_own) call write_extent(a, k)
      return
    end if
    call write_array_field(a, box, k, d_extent)      ! 1 and 0 for no element
    call add_number(o_equal, t_i64, 0_int64)
    call add_plain(o_if, t_i64)
    if (rule == i_lbound) call add(o_constant, t_i64, 0, 1_int64)
    if (rule == i_ubound) call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_else, t_none)
    if (rule == i_lbound) call write_array_field(a, box, k, d_lower)
    if (rule == i_ubound) call write_last_index(a, box, k)
    call add_plain(o_end, t_none)
  end subroutine write_bound

  recursive subroutine write_size(a, dim)            ! dim = 0: all elements. i64
    integer, intent(in) :: a, dim
    integer(int64) :: box, count
    integer :: k
    if (dim > 0) then
      call write_one_bound(a, dim, i_size)
      return
    end if
    if (node(a)%kind == e_intrinsic .and. .not. is_prepared(a)) then
      call count_elements(a, count)
      if (count >= 0) then                           ! nothing in it is needed
        call add(o_constant, t_i64, 0, count)
        return
      end if
    end if
    if (node(a)%rank < 0) then
      call write_box_address(a)
      call add(o_call, t_i64, n_count, 1_int64)
      return
    end if
    call open_bounds(a, box)
    do k = 1, node(a)%rank
      call write_bound(a, box, k, i_size)
      if (k > 1) call add_plain(o_multiply, t_i64)
    end do
  end subroutine write_size

  recursive subroutine write_one_bound(a, dim, rule) ! i64
    integer, intent(in) :: a, dim, rule
    integer(int64) :: box, value
    integer :: k
    logical :: is_known
    if (dim == 0) call reject(node(a)%token, 'not supported here')
    if (node(a)%rank < 0) then
      call write_bound_rule(a, rule)
      call write_as(dim, t_i32)
      call write_box_address(a)
      call add(o_call, t_i64, n_bound, 3_int64)
      return
    end if
    call open_bounds(a, box)
    call find_value(dim, value, is_known)
    if (is_known) then
      call write_bound(a, box, int(value), rule)
      return
    end if
    do k = 1, node(a)%rank - 1
      call write_as(dim, t_i32)
      call add_number(o_equal, t_i32, int(k, int64))
      call add_plain(o_if, t_i64)
      call write_bound(a, box, k, rule)
      call add_plain(o_else, t_none)
    end do
    call write_bound(a, box, node(a)%rank, rule)
    do k = 1, node(a)%rank - 1
      call add_plain(o_end, t_none)
    end do
  end subroutine write_one_bound

  ! The bounds of a coarray in brackets. The last upper one belongs to the only image, so it is the lower one
  recursive subroutine write_cobound(a, dim, rule)   ! i64. a = 0: this_image()
    integer, intent(in) :: a, dim, rule
    integer(int64) :: value
    integer :: k, s
    logical :: is_known
    s = 0
    if (a > 0) then
      s = node(coarray_of(a))%symbol
      if (types(node(a)%type)%base == b_derived .and. s > 0) then
        if (symbol(s)%corank == 0) s = 0             ! this_image(team)
      end if
    end if
    if (s == 0) then
      call add(o_constant, t_i64, 0, 1_int64)
      return
    end if
    value = 1
    is_known = .true.
    if (dim > 0) call find_value(dim, value, is_known)
    if (is_known) then
      call write_cobound_of(a, int(value), rule)
      return
    end if
    do k = 1, symbol(s)%corank - 1
      call write_as(dim, t_i32)
      call add_number(o_equal, t_i32, int(k, int64))
      call add_plain(o_if, t_i64)
      call write_cobound_of(a, k, rule)
      call add_plain(o_else, t_none)
    end do
    call write_cobound_of(a, symbol(s)%corank, rule)
    do k = 1, symbol(s)%corank - 1
      call add_plain(o_end, t_none)
    end do
  end subroutine write_cobound

  function coarray_of(n) result(a)                   ! x%y(2)%z is a coarray if y is one
    integer, intent(in) :: n
    integer :: a, s
    a = n
    do
      s = node(a)%symbol
      if (node(a)%kind == e_name .or. (node(a)%kind /= e_member .and. node(a)%child == 0)) exit
      if (node(a)%kind == e_member .and. s > 0) then
        if (symbol(s)%corank > 0) exit
      end if
      a = node(a)%child
    end do
  end function coarray_of

  recursive subroutine write_cobound_of(coarray, k, rule)        ! rule: i_lcobound, i_ucobound, i_this_image or i_coshape
    integer, intent(in) :: coarray, k, rule
    integer :: a, s, n, i, lower, upper
    a = coarray_of(coarray)
    s = node(a)%symbol
    if (symbol(s)%is_allocatable) then               ! as the statement allocate gave them
      if (rule == i_ucobound .or. rule == i_coshape) then
        call write_box_address(a)
        call add_offset(cobound_place(symbol(s)%rank, k) + 8)
        call add_plain(o_load, t_i64)
        if (rule == i_ucobound) return
      end if
      call write_box_address(a)
      call add_offset(cobound_place(symbol(s)%rank, k))
      call add_plain(o_load, t_i64)
      if (rule /= i_coshape) return
      call add_plain(o_subtract, t_i64)
      call add_number(o_add, t_i64, 1_int64)
      return
    end if
    lower = 0
    upper = 0
    i = 1
    n = 0
    if (symbol(s)%cobounds > 0) n = node(symbol(s)%cobounds)%child
    do while (n > 0)
      if (node(n)%kind == r_lower_cobound .and. i == k) lower = node(n)%child
      if (node(n)%kind == r_upper_cobound) then
        if (i == k) upper = node(n)%child
        i = i + 1
      end if
      n = node(n)%next
    end do
    if (upper == 0) then
      if (rule == i_coshape .or. lower == 0) call add(o_constant, t_i64, 0, 1_int64)
      if (rule /= i_coshape .and. lower > 0) call write_as(lower, t_i64)
      return
    end if
    if (rule == i_ucobound .or. rule == i_coshape) call write_as(upper, t_i64)
    if (rule == i_ucobound) return
    if (lower > 0) call write_as(lower, t_i64)
    if (lower == 0) call add(o_constant, t_i64, 0, 1_int64)
    if (rule /= i_coshape) return
    call add_plain(o_subtract, t_i64)
    call add_number(o_add, t_i64, 1_int64)
  end subroutine write_cobound_of

  recursive subroutine write_all_cobounds(n, a, box)
    integer, intent(in) :: n, a
    integer(int64), intent(in) :: box
    integer(int64) :: extent
    integer :: type, k, corank
    type = ir_type(node(n)%type)
    corank = 0                                       ! no image has failed or stopped
    if (intrinsic(node(n)%symbol)%rule /= i_no_images) corank = symbol(node(coarray_of(a))%symbol)%corank
    call reserve_local(8_int64, 8, extent)
    call set_local(extent, t_i64, int(corank, int64))
    call store_field(box, d_length, int(type_bytes(type), int64))
    call take_box(box, 1, extent)
    do k = 1, corank
      call load_local(box + d_address, t_u64)
      call add_offset(int(type_bytes(type)*(k - 1), int64))
      call write_cobound_of(a, k, intrinsic(node(n)%symbol)%rule)
      call convert(t_i64, type)
      call add_plain(o_store, type)
    end do
  end subroutine write_all_cobounds

  recursive subroutine write_image_index(a, sub)     ! i64. 1 if these are the lower bounds, otherwise there is no such image
    integer, intent(in) :: a, sub
    integer(int64) :: box
    integer :: k
    call open_address(box)
    call write_box(sub, .false.)
    call add_plain(o_store, t_u64)
    call add(o_constant, t_i64, 0, 1_int64)
    do k = 1, symbol(node(coarray_of(a))%symbol)%corank
      call load_local(box, t_u64)
      call load_box_field(d_address, t_u64)
      call load_local(box, t_u64)
      call load_box_field(dimension_place(1, d_stride), t_u64)
      call add_number(o_multiply, t_u64, int(k - 1, int64))
      call add_plain(o_add, t_u64)
      call add_plain(o_load, ir_type(node(sub)%type))
      call convert(ir_type(node(sub)%type), t_i64)
      call write_cobound_of(a, k, i_lcobound)
      call add_plain(o_equal, t_i64)
      call convert(t_i32, t_i64)
      call add_plain(o_and, t_i64)
    end do
  end subroutine write_image_index

  subroutine write_bound_rule(a, rule)               ! as ffc_rt_boxes numbers them. a: an array of unknown rank
    integer, intent(in) :: a, rule
    integer(int64) :: number
    logical :: has_own
    has_own = symbol(node(a)%symbol)%is_allocatable .or. symbol(node(a)%symbol)%is_pointer
    number = 0
    if (rule == i_lbound) number = 3                 ! all are 1
    if (rule == i_lbound .and. has_own) number = 1
    if (rule == i_ubound .and. has_own) number = 2
    call add(o_constant, t_i32, 0, number)
  end subroutine write_bound_rule

  recursive subroutine write_all_bounds(n, a, box)   ! shape, lbound and ubound of an array
    integer, intent(in) :: n, a
    integer(int64), intent(in) :: box
    integer(int64) :: extent, own
    integer :: type, rule, k
    type = ir_type(node(n)%type)
    rule = intrinsic(node(n)%symbol)%rule
    if (rule == i_shape) rule = i_size
    if (node(a)%rank < 0) then
      call add(o_constant, t_i32, 0, int(type_bytes(type), int64))
      call write_bound_rule(a, rule)
      call write_box_address(a)
      call add(o_local, t_none, 0, box)
      call add(o_call, t_none, n_bounds, 4_int64)
      call expect_taken()
      return
    end if
    call reserve_local(8_int64, 8, extent)
    call set_local(extent, t_i64, int(node(a)%rank, int64))
    call store_field(box, d_length, int(type_bytes(type), int64))
    call take_box(box, 1, extent)
    if (node(a)%rank == 0) return
    call open_bounds(a, own)
    do k = 1, node(a)%rank
      call load_local(box + d_address, t_u64)
      call add_offset(int(type_bytes(type)*(k - 1), int64))
      call write_bound(a, own, k, rule)
      call convert(t_i64, type)
      call add_plain(o_store, type)
    end do
  end subroutine write_all_bounds

  ! ------ Intrinsic functions with arrays as result

  recursive subroutine write_array_intrinsic(n, box)
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    integer :: slot(12)
    call fill_intrinsic_slots(n, slot)
    if (checks_bounds) call check_arguments(n, slot)
    if (reduction_of(n) /= 0) then
      call write_reduction(n, slot, reduction_of(n), box, -1_int64)
      return
    end if
    select case (intrinsic(node(n)%symbol)%rule)
    case (i_shape, i_lbound, i_ubound)
      call write_all_bounds(n, slot(1), box)
    case (i_lcobound, i_ucobound, i_coshape, i_this_image, i_no_images)
      call write_all_cobounds(n, slot(1), box)
    case (i_matmul)
      call write_matmul(n, slot(1), slot(2), box)
    case (i_transpose)
      if (viewed_by(n) > 0) then
        call write_transposed(n, box)
      else
        call write_library_array(n, slot, box)
      end if
    case (i_reshape)
      if (gives_new_array(viewed_by(n))) then
        call view_reshaped(n, box)
      else
        call write_library_array(n, slot, box)
      end if
    case (i_transfer)
      call write_transferred_array(slot, box)
    case (i_bessel)
      call write_orders(n, slot, box)
    case default
      call write_library_array(n, slot, box)
    end select
  end subroutine write_array_intrinsic

  recursive subroutine write_library_array(n, slot, box)         ! a subroutine of the library, with the box of the result first
    integer, intent(in) :: n
    integer, intent(inout) :: slot(:)
    integer(int64), intent(in) :: box
    integer :: s, count, first
    call find_library(n, slot(1), s)
    count = 1
    first = scope(symbol(s)%inner)%first
    call write_result_call(s, entry(first)%next, symbol(s)%arguments - 1, slot, count, box)
  end subroutine write_library_array

  function viewed_by(n) result(x)                    ! x in transpose(x) or reshape(x, shape) with numbers, 0: something else
    integer, intent(in) :: n
    integer :: x
    integer :: slot(12), base, rule
    x = 0
    if (node(n)%kind /= e_intrinsic) return
    rule = intrinsic(node(n)%symbol)%rule
    if (rule /= i_transpose .and. rule /= i_reshape .or. types(node(n)%type)%is_class) return
    base = types(node(n)%type)%base
    if (base /= b_integer .and. base /= b_real .and. base /= b_logical .and. base /= b_complex) return
    call fill_intrinsic_slots(n, slot)
    if (rule == i_reshape) then
      if (slot(3) > 0 .or. slot(4) > 0) return
      if (.not. tells_shape(slot(2), node(n)%rank)) return
    end if
    x = slot(1)
  end function viewed_by

  function tells_shape(n, rank) result(answer)       ! [a, b] or shape(a), whose numbers need no array
    integer, intent(in) :: n, rank
    logical :: answer
    integer :: a, count
    answer = .false.
    if (node(n)%kind == e_intrinsic) then
      if (intrinsic(node(n)%symbol)%rule == i_shape) answer = node(first_argument(n))%rank == rank
      return
    end if
    if (node(n)%kind /= e_constructor) return
    count = 0
    a = first_element(n)
    do while (a > 0)
      if (node(a)%rank /= 0 .or. node(a)%kind == e_implied_do) return
      count = count + 1
      a = node(a)%next
    end do
    answer = count == rank
  end function tells_shape

  recursive subroutine view_reshaped(n, box)         ! the elements of the source, if necessary of a copy without gaps
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    integer(int64) :: own, extent, bytes
    integer :: slot(12), a, k
    call fill_intrinsic_slots(n, slot)
    call open_field(box, d_address)
    call write_raw(slot(1), .false.)
    call add_plain(o_store, t_u64)
    call store_field(box, d_length, bytes_of(node(n)%type))
    call store_kind_of_box(box, node(n)%rank, (node(n)%type))
    call open_value(bytes, t_i64)
    call add(o_constant, t_i64, 0, bytes_of(node(n)%type))
    call add_plain(o_store, t_i64)
    own = -1
    a = first_element(slot(2))
    if (node(slot(2))%kind == e_intrinsic) then
      a = first_argument(slot(2))
      call open_bounds(a, own)
    end if
    do k = 1, node(n)%rank
      extent = box + dimension_place(k, d_extent)
      call store_field(box, dimension_place(k, d_lower), 1_int64)
      call copy_local(box + dimension_place(k, d_stride), bytes, t_i64)
      call add(o_local, t_none, 0, extent)
      if (node(slot(2))%kind == e_intrinsic) then
        call write_bound(a, own, k, i_size)
      else
        call write_as(a, t_i64)
        a = node(a)%next
      end if
      call add_plain(o_store, t_i64)
      call load_local(extent, t_i64)
      call add_number(o_less, t_i64, 0_int64)
      call open_block(o_if)
      call set_local(extent, t_i64, 0_int64)
      call close_block()
      call add(o_local, t_none, 0, bytes)
      call load_local(bytes, t_i64)
      call load_local(extent, t_i64)
      call add_plain(o_multiply, t_i64)
      call add_plain(o_store, t_i64)
    end do
  end subroutine view_reshaped

  recursive subroutine view_array(n)                 ! transpose: the matrix itself, with the dimensions exchanged
    integer, intent(in) :: n
    integer(int64) :: view, place, kept
    integer :: field
    call reserve_local(box_bytes(node(n)%rank, .true.), 8, view)
    if (intrinsic(node(n)%symbol)%rule == i_reshape) then
      call view_reshaped(n, view)
    else
      call reserve_local(8_int64, 8, kept)
      call copy_box_of(viewed_by(n), view)
      do field = 0, 2
        call copy_local(kept, view + dimension_place(1, 8*field), t_i64)
        call copy_local(view + dimension_place(1, 8*field), view + dimension_place(2, 8*field), t_i64)
        call copy_local(view + dimension_place(2, 8*field), kept, t_i64)
      end do
    end if
    call open_address(place)
    call add(o_local, t_none, 0, view)
    call add_plain(o_store, t_u64)
    call set_prepared(n, p_box, place)
  end subroutine view_array

  recursive subroutine write_transposed(n, box)      ! as a new array
    integer, intent(in) :: n
    integer(int64), intent(in) :: box
    type(nest_record) :: nest
    integer(int64) :: cursor
    integer :: before
    before = prepared_count
    call view_array(n)
    call open_extents(n, 2, nest)
    call store_field(box, d_length, bytes_of(node(n)%type))
    call take_box(box, 2, nest%extent)
    call open_address(cursor)
    call load_local(box + d_address, t_u64)
    call add_plain(o_store, t_u64)
    call open_loops(nest)
    call store_value(cursor, node(n)%type, constant_length(node(n)%type), n, .true.)
    call step_cursor(cursor, box)
    call close_nest(nest)
    call forget(before)
  end subroutine write_transposed

  function gives_new_array(n) result(answer)         ! a value that only this statement knows
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (n == 0) return
    answer = .not. is_designator(n) .and. .not. gives_pointer_array(n) .and. node(n)%kind /= e_choice
  end function gives_new_array

  ! a = b + transpose(x) reads x where it stands if the two have no element in common. a = 0: what is made of b is a new value
  recursive subroutine prepare_views(a, b)
    integer, intent(in) :: a, b
    integer :: x
    if (is_prepared(b) .or. node(b)%rank == 0) return
    x = viewed_by(b)
    if (x > 0) then
      if (can_be_viewed(a, x)) call view_array(b)
      return
    end if
    select case (node(b)%kind)
    case (e_unary, e_binary, e_parentheses)
      x = node(b)%child
    case (e_intrinsic)
      if (intrinsic(node(b)%symbol)%class /= c_elemental) return
      x = node(node(b)%child)%next
    case default
      return
    end select
    do while (x > 0)
      if (node(x)%kind == e_named) then
        call prepare_views(a, node(x)%child)
      else
        call prepare_views(a, x)
      end if
      x = node(x)%next
    end do
  end subroutine prepare_views

  function can_be_viewed(a, x) result(answer)
    integer, intent(in) :: a, x
    logical :: answer
    integer :: v, w
    answer = .false.
    if (.not. is_designator(x) .or. is_prepared(x)) return
    if (has_vector(x) .or. is_scattered(x) .or. is_behind_vector(x)) return
    answer = a == 0
    if (answer) return
    v = variable_of(a)
    w = variable_of(x)
    if (v == 0 .or. w == 0 .or. v == w) return
    if (can_point(v) .and. can_point(w)) return
    answer = storage(v)%group == 0 .or. storage(v)%group /= storage(w)%group
  end function can_be_viewed

  function is_one_order(n) result(answer)            ! bessel_jn(n, x), not (n1, n2, x)
    integer, intent(in) :: n
    logical :: answer
    integer :: a
    answer = .false.
    if (intrinsic(node(n)%symbol)%rule /= i_bessel) return
    a = node(node(n)%child)%next
    a = node(a)%next
    answer = node(a)%next == 0
  end function is_one_order

  recursive subroutine write_orders(n, slot, box)    ! bessel_jn(n1, n2, x)
    integer, intent(in) :: n
    integer, intent(in) :: slot(:)
    integer(int64), intent(in) :: box
    integer(int64) :: order, extent, index, cursor
    integer :: s, x, type, called, form, meaning
    type = ir_type(node(n)%type)
    x = slot(3)
    call save_value(x)
    call find_library(n, slot(1), s)
    call open_value(order, t_i64)
    call write_as(slot(1), t_i64)
    call add_plain(o_store, t_i64)
    call open_value(extent, t_i64)
    call write_as(slot(2), t_i64)
    call load_local(order, t_i64)
    call add_plain(o_subtract, t_i64)
    call add_number(o_add, t_i64, 1_int64)
    call add_plain(o_store, t_i64)
    call load_local(extent, t_i64)
    call add_number(o_less, t_i64, 0_int64)
    call open_block(o_if)
    call set_local(extent, t_i64, 0_int64)
    call close_block()
    call store_field(box, d_length, bytes_of(node(n)%type))
    call take_box(box, 1, extent)
    if (type == t_f64) then
      call find_procedure(intrinsic_name(n), '_ns', s)
      call find_fast_form(int(symbol(s)%place), called, form, meaning)
      call load_local(box + d_address, t_u64)
      call write_as(x, t_f64)
      call load_local(order, t_i64)
      call load_local(extent, t_i64)
      call add(o_call, t_none, called, 4_int64)
      return
    end if
    call open_address(cursor)
    call load_local(box + d_address, t_u64)
    call add_plain(o_store, t_u64)
    call reserve_local(8_int64, 8, index)
    call open_loop(index, extent)
    call load_local(cursor, t_u64)
    call write_library_order(s, x, order, type)
    call add_plain(o_store, type)
    call change_local(order, t_i64, o_add, 1_int64)
    call step_cursor(cursor, box)
    call close_loop(index)
  end subroutine write_orders

  recursive subroutine write_library_order(s, x, order, type)    ! one value of a function of the library with an order and a number
    integer, intent(in) :: s, x, type
    integer(int64), intent(in) :: order
    integer(int64) :: number
    integer :: e, d, own, called, form, meaning
    call find_fast_form(int(symbol(s)%place), called, form, meaning)
    e = scope(symbol(s)%inner)%first
    d = entry(entry(e)%next)%symbol
    own = ir_type(symbol(d)%type)
    if (passing_of(d, .true.) == f_value) then
      call write_as(x, own)
      call load_local(order, t_i64)
    else
      call reserve_local(16_int64, 8, number)
      call add(o_local, t_none, 0, number)
      call write_as(x, own)
      call add_plain(o_store, own)
      call add(o_local, t_none, 0, number)
      call load_local(order, t_i64)
    end if
    if (result_form(s) == f_value) then
      call add(o_call, own, called, 2_int64)
    else
      call reserve_local(16_int64, 8, number)
      call pass_result(s, f_address, number)
      call add(o_call, t_none, called, 3_int64)
      call add(o_local, t_none, 0, number)
    end if
    call convert(own, type)
  end subroutine write_library_order

  recursive subroutine write_result_call(s, e, arguments, slot, count, box)
    integer, intent(in) :: s, e, arguments
    integer, intent(in) :: slot(:)
    integer, intent(inout) :: count
    integer(int64), intent(in) :: box
    integer :: back_node(20), back_type(20)
    integer(int64) :: back_place(20)
    integer :: backs
    backs = 0
    call write_library_arguments(e, 1, arguments, slot, size(slot), count, back_node, back_type, back_place, backs)
    call add(o_local, t_none, 0, box)
    call give_memory(s, box)
    call add(o_call, t_none, int(symbol(s)%place), int(count, int64))
  end subroutine write_result_call

  recursive subroutine write_matmul(n, a, b, box)
    integer, intent(in) :: n, a, b
    integer(int64), intent(in) :: box
    integer(int64) :: index, extent, result, acc, cursor, x, y, product, outer
    integer :: type
    logical :: is_complex, is_logical
    if (node(a)%kind == e_intrinsic .and. viewed_by(a) > 0) then   ! the columns of transpose(x) would have gaps
      if (intrinsic(node(a)%symbol)%rule == i_reshape) call prepare_views(0, a)
    end if
    call prepare_views(0, b)
    call prepare(a)
    call prepare(b)
    is_complex = types(node(n)%type)%base == b_complex
    is_logical = types(node(n)%type)%base == b_logical
    type = ir_type(node(n)%type)
    call reserve_local(24_int64, 8, index)           ! row, position in the sum, column
    call reserve_local(24_int64, 8, extent)
    call reserve_local(32_int64, 8, result)          ! shape of the result
    call open_field(extent, 8)
    call write_extent(b, 1)
    call add_plain(o_store, t_i64)
    call set_local(extent, t_i64, 1_int64)
    call set_local(extent + 16, t_i64, 1_int64)
    if (node(a)%rank == 2) then
      call open_field(extent, 0)
      call write_extent(a, 1)
      call add_plain(o_store, t_i64)
      call copy_local(result, extent, t_i64)
    end if
    if (node(b)%rank == 2) then
      call open_field(extent, 16)
      call write_extent(b, 2)
      call add_plain(o_store, t_i64)
      call copy_local(result + 8*(node(n)%rank - 1), extent + 16, t_i64)
    end if
    call store_field(box, d_length, bytes_of(node(n)%type))
    call take_box(box, node(n)%rank, result)
    call open_address(cursor)
    call load_local(box + d_address, t_u64)
    call note_object(object_of_elements(n), 0_int64)
    call add_plain(o_store, t_u64)
    call reserve_local(32_int64, 8, acc)
    call reserve_local(32_int64, 8, x)
    call reserve_local(64_int64, 8, y)               ! four numbers of b, see add_columns
    call reserve_local(32_int64, 8, product)
    outer = index_place
    if (node(a)%rank == 2 .and. .not. is_logical .and. type_bytes(type) <= 8) then
      call write_columns(a, b, type, int(bytes_of(node(n)%type))/type_bytes(type), index, extent, cursor, x, y)
      index_place = outer
      return
    end if
    call set_local(index + 16, t_i64, 0_int64)
    if (node(a)%rank == 1 .and. type_is_real(type) .and. .not. is_complex .and. type_bytes(type) <= 8 .and. .not. has_free_sums) &
      call write_sums(a, b, type, index, extent, cursor, box, x, y)
    call open_block(o_block)
    call open_block(o_loop)
    call load_local(index + 16, t_i64)
    call load_local(extent + 16, t_i64)
    call add_plain(o_greater_equal, t_i64)
    call branch(depth - 1, .true.)
    call open_loop(index, extent)
    call set_local(acc, type, 0_int64)
    call set_local(acc + type_bytes(type), type, 0_int64)
    call open_loop(index + 8, extent + 8)
    index_place = index
    if (node(a)%rank == 1) index_place = index + 8
    if (is_complex) call write_complex(a, type, x)
    if (.not. is_complex) call store_as(a, type, x)
    index_place = index + 8
    if (is_complex) then
      call write_complex(b, type, y)
      call add_complex_product(acc, x, y, product, only_part(a), only_part(b), type)
    else
      call store_as(b, type, y)
      call add_product(acc, x, y, type, is_logical)
    end if
    call close_loop(index + 8)
    call load_local(cursor, t_u64)
    call add(o_local, t_none, 0, acc)
    call add(o_constant, t_u64, 0, bytes_of(node(n)%type))
    call add_plain(o_copy_memory, t_none)
    call step_cursor(cursor, box)
    call close_loop(index)
    call close_loop(index + 16)
    index_place = outer
  end subroutine write_matmul

  ! A vector times four columns at once. The next product of a sum waits for its last addition, and meanwhile the others go on
  recursive subroutine write_sums(a, b, type, index, extent, cursor, box, x, y)
    integer, intent(in) :: a, b, type
    integer(int64), intent(in) :: index, extent, cursor, box, x, y
    integer, parameter :: at_once = 4
    integer(int64) :: sums
    integer :: k
    call reserve_local(8_int64*at_once, 8, sums)
    call open_block(o_block)
    call open_block(o_loop)
    call load_local(index + 16, t_i64)
    call load_local(extent + 16, t_i64)
    call add_number(o_subtract, t_i64, int(at_once - 1, int64))
    call add_plain(o_greater_equal, t_i64)
    call branch(depth - 1, .true.)
    do k = 0, at_once - 1
      call set_local(sums + 8*k, type, 0_int64)
    end do
    call open_loop(index + 8, extent + 8)
    index_place = index + 8
    call store_as(a, type, x)
    do k = 0, at_once - 1
      if (k > 0) call change_local(index + 16, t_i64, o_add, 1_int64)
      call store_as(b, type, y)
      call add_product(sums + 8*k, x, y, type, .false.)
    end do
    call change_local(index + 16, t_i64, o_subtract, int(at_once - 1, int64))
    call close_loop(index + 8)
    do k = 0, at_once - 1
      call load_local(cursor, t_u64)
      call load_local(sums + 8*k, type)
      call add_plain(o_store, type)
      call step_cursor(cursor, box)
    end do
    call change_local(index + 16, t_i64, o_add, int(at_once, int64))
    call branch(depth, .false.)
    call close_block()
    call close_block()
  end subroutine write_sums

  ! Each column of the result is a sum of columns of a, times the numbers in the column of b: all loops go along the memory.
  ! Four columns of a at once let the sums be loaded and stored once for four products. Their order stays
  recursive subroutine write_columns(a, b, type, parts, index, extent, column, x, y)
    integer, intent(in) :: a, b, type, parts         ! parts: 2 for complex numbers
    integer(int64), intent(in) :: index, extent, column, x, y
    integer(int64) :: step
    integer :: i
    step = type_bytes(type)
    call open_loop(index + 16, extent + 16)
    call open_loop(index, extent)
    do i = 0, parts - 1
      call write_place_in(column, index, parts*step)
      call add_offset(i*step)
      call add(o_constant, type, 0, 0_int64)
      call add_plain(o_store, type)
    end do
    call close_loop(index)
    call set_local(index + 8, t_i64, 0_int64)
    call add_columns(a, b, type, parts, index, extent, column, x, y, 4)
    call add_columns(a, b, type, parts, index, extent, column, x, y, 1)
    call add(o_local, t_none, 0, column)
    call write_place_in(column, extent, parts*step)
    call add_plain(o_store, t_u64)
    call close_loop(index + 16)
  end subroutine write_columns

  ! The products with the next columns of a, as long as so many at once are left. Both parts of a complex sum are stored behind
  ! their loads: a wide load of one part would otherwise wait for the single stores of the other
  recursive subroutine add_columns(a, b, type, parts, index, extent, column, x, y, at_once)
    integer, intent(in) :: a, b, type, parts, at_once
    integer(int64), intent(in) :: index, extent, column, x, y
    integer(int64) :: product, sums, step, negative
    integer :: i, k
    logical :: is_short
    step = type_bytes(type)
    is_short = parts == 2 .and. step <= 8
    if (is_short) is_short = only_part(a) + only_part(b) == 0
    call reserve_local(8_int64*at_once, 8, negative)
    call reserve_local(32_int64, 8, product)
    call reserve_local(2*step, 8, sums)
    call open_block(o_block)
    call open_block(o_loop)
    call load_local(index + 8, t_i64)
    call load_local(extent + 8, t_i64)
    call add_number(o_subtract, t_i64, int(at_once - 1, int64))
    call add_plain(o_greater_equal, t_i64)
    call branch(depth - 1, .true.)
    index_place = index + 8
    do k = 0, at_once - 1
      if (k > 0) call change_local(index + 8, t_i64, o_add, 1_int64)
      if (parts == 1) call store_as(b, type, y + 16*k)
      if (parts == 2) call write_complex(b, type, y + 16*k)
      if (is_short) then
        call add(o_local, t_none, 0, negative + 8*k)
        call load_local(y + 16*k + step, type)
        call add_plain(o_negate, type)
        call add_plain(o_store, type)
      end if
    end do
    if (at_once > 1) call change_local(index + 8, t_i64, o_subtract, int(at_once - 1, int64))
    call open_loop(index, extent)
    index_place = index
    do i = 0, parts - 1
      call add(o_local, t_none, 0, sums + i*step)
      call write_place_in(column, index, parts*step)
      call add_offset(i*step)
      call add_plain(o_load, type)
      call add_plain(o_store, type)
    end do
    do k = 0, at_once - 1
      if (k > 0) call change_local(index + 8, t_i64, o_add, 1_int64)
      if (parts == 1) then
        call store_as(a, type, x)
      else
        call write_complex(a, type, x)
        if (is_short) then
          call add_parts(sums, y + 16*k, negative + 8*k, x, type)
          cycle
        end if
        call write_mixed_product(product, y + 16*k, x, only_part(b), only_part(a), type)
      end if
      do i = 0, parts - 1
        call add(o_local, t_none, 0, sums + i*step)
        call load_local(sums + i*step, type)
        if (parts == 1) then
          call load_local(x, type)
          call load_local(y + 16*k, type)
          call add_plain(o_multiply, type)
        else
          call load_local(product + i*step, type)
        end if
        call add_plain(o_add, type)
        call add_plain(o_store, type)
      end do
    end do
    if (at_once > 1) call change_local(index + 8, t_i64, o_subtract, int(at_once - 1, int64))
    do i = 0, parts - 1
      call write_place_in(column, index, parts*step)
      call add_offset(i*step)
      call load_local(sums + i*step, type)
      call add_plain(o_store, type)
    end do
    call close_loop(index)
    call change_local(index + 8, t_i64, o_add, int(at_once, int64))
    call branch(depth, .false.)
    call close_block()
    call close_block()
  end subroutine add_columns

  subroutine write_place_in(column, count, bytes)    ! its address + count elements
    integer(int64), intent(in) :: column, count, bytes
    call load_local(column, t_u64)
    call load_local(count, t_i64)
    call add(o_constant, t_i64, 0, bytes)
    call add_plain(o_multiply, t_i64)
    call add_plain(o_add, t_u64)
  end subroutine write_place_in

  recursive subroutine store_as(n, type, place)
    integer, intent(in) :: n, type
    integer(int64), intent(in) :: place
    call add(o_local, t_none, 0, place)
    call write_as(n, type)
    call add_plain(o_store, type)
  end subroutine store_as

  ! A complex product without a sum of its own: each of its four parts goes to the sum at once. y stays in the loop, and
  ! negative is minus its imaginary part
  subroutine add_parts(sums, y, negative, x, type)
    integer(int64), intent(in) :: sums, y, negative, x
    integer, intent(in) :: type
    integer(int64) :: step
    step = type_bytes(type)
    call add_term(sums, y, x, type)
    call add_term(sums + step, y, x + step, type)
    call add_term(sums, negative, x + step, type)
    call add_term(sums + step, y + step, x, type)
  end subroutine add_parts

  subroutine add_term(to, x, y, type)
    integer(int64), intent(in) :: to, x, y
    integer, intent(in) :: type
    call add(o_local, t_none, 0, to)
    call load_local(to, type)
    call load_local(x, type)
    call load_local(y, type)
    call add_plain(o_multiply, type)
    call add_plain(o_add, type)
    call add_plain(o_store, type)
  end subroutine add_term

  subroutine divide_by_step(amount, step)            ! most steps that are not known turn out to be 1, and a division takes long
    integer(int64), intent(in) :: amount, step
    call load_local(step, t_i64)
    call add_number(o_not_equal, t_i64, 1_int64)
    call open_block(o_if)
    call add(o_local, t_none, 0, amount)
    call load_local(amount, t_i64)
    call load_local(step, t_i64)
    call add_plain(o_divide, t_i64)
    call add_plain(o_store, t_i64)
    call close_block()
  end subroutine divide_by_step

  subroutine add_complex_product(acc, x, y, product, part_of_x, part_of_y, type)
    integer(int64), intent(in) :: acc, x, y, product
    integer, intent(in) :: part_of_x, part_of_y, type
    call write_mixed_product(product, x, y, part_of_x, part_of_y, type)
    call add_to_local(acc, product, type)
    call add_to_local(acc + type_bytes(type), product + type_bytes(type), type)
  end subroutine add_complex_product

  subroutine write_mixed_product(product, x, y, part_of_x, part_of_y, type)
    integer(int64), intent(in) :: product, x, y
    integer, intent(in) :: part_of_x, part_of_y, type
    if (part_of_x + part_of_y > 0) then
      call write_mixed(op_multiply, product, x, y, part_of_x, part_of_y, type)
    else
      call write_product(product, x, y, type)
    end if
  end subroutine write_mixed_product

  subroutine add_product(acc, x, y, type, is_logical)            ! acc = acc + x*y
    integer(int64), intent(in) :: acc, x, y
    integer, intent(in) :: type
    logical, intent(in) :: is_logical
    call add(o_local, t_none, 0, acc)
    call load_local(acc, type)
    call load_local(x, type)
    call load_local(y, type)
    if (is_logical) call add_plain(o_and, type)
    if (is_logical) call add_plain(o_or, type)
    if (.not. is_logical) then
      call add_plain(o_multiply, type)
      call keep_rounding(type)
      call add_to_sum(type)
    end if
    call add_plain(o_store, type)
  end subroutine add_product

  subroutine add_to_local(to, from, type)
    integer(int64), intent(in) :: to, from
    integer, intent(in) :: type
    call add(o_local, t_none, 0, to)
    call load_local(to, type)
    call load_local(from, type)
    call add_to_sum(type)
    call add_plain(o_store, type)
  end subroutine add_to_local

  subroutine add_to_sum(type)                        ! the standard leaves the order of the elements open
    integer, intent(in) :: type
    if (type == t_f32 .or. type == t_f64) call add_plain(o_any_order, t_none)
    call add_plain(o_add, type)
  end subroutine add_to_sum

  ! ------ transfer: the bytes of a value as another type

  recursive subroutine store_bytes_of(n, address, count)         ! where they are and their number
    integer, intent(in) :: n
    integer(int64), intent(in) :: address, count
    integer(int64) :: text
    if (node(n)%rank > 0) then
      call add(o_local, t_none, 0, address)
      call write_raw(n, .false.)
      call add_plain(o_store, t_u64)
      call add(o_local, t_none, 0, count)
      call write_size(n, 0)
      call write_element_bytes(n)
      call add_plain(o_multiply, t_i64)
      call add_plain(o_store, t_i64)
    else if (types(node(n)%type)%base == b_character) then
      call reserve_local(32_int64, 8, text)
      call store_text(n, text)
      call copy_local(address, text, t_u64)
      call add(o_local, t_none, 0, count)
      call load_local(text + 8, t_i32)
      call convert(t_i32, t_i64)
      call add_plain(o_store, t_i64)
    else
      call add(o_local, t_none, 0, address)
      call write_reference(n)
      call add_plain(o_store, t_u64)
      call add(o_local, t_none, 0, count)
      call write_element_bytes(n)
      call add_plain(o_store, t_i64)
    end if
  end subroutine store_bytes_of

  recursive subroutine write_transfer(n, slot, place)            ! one value. Of a text: address and length
    integer, intent(in) :: n
    integer, intent(in) :: slot(:)
    integer(int64), intent(in) :: place
    integer(int64) :: address, count, to, bytes
    integer :: from
    from = node(slot(1))%type
    if (node(slot(1))%rank == 0 .and. is_value_type(from) .and. is_value_type(node(n)%type)) then
      if (bytes_of(from) == bytes_of(node(n)%type)) then         ! the same bits, which need no memory
        call add(o_local, t_none, 0, place)
        call write_as(slot(1), ir_type(from))
        call add_plain(o_store, ir_type(from))
        return
      end if
    end if
    call reserve_local(8_int64, 8, address)
    call reserve_local(8_int64, 8, count)
    call reserve_local(8_int64, 8, to)
    call reserve_local(8_int64, 8, bytes)
    call store_bytes_of(slot(1), address, count)
    if (types(node(n)%type)%base == b_character) then
      call add(o_local, t_none, 0, place + 8)
      call write_length(slot(2))
      call convert(t_i32, t_i64)
      call add_plain(o_store, t_i64)
      call copy_local(bytes, place + 8, t_i64)
      call add(o_local, t_none, 0, place)
      call load_local(bytes, t_i64)
      call take()
      call add_plain(o_store, t_u64)
      call copy_local(to, place, t_u64)
    else
      call set_local(bytes, t_i64, bytes_of(node(n)%type))
      call add(o_local, t_none, 0, to)
      call add(o_local, t_none, 0, place)
      call add_plain(o_store, t_u64)
    end if
    call copy_cut(to, bytes, address, count)
  end subroutine write_transfer

  subroutine copy_cut(to, bytes, address, count)     ! places of two addresses and sizes. What is missing is 0
    integer(int64), intent(in) :: to, bytes, address, count
    call load_local(to, t_u64)
    call load_local(bytes, t_u64)
    call add_plain(o_clear_memory, t_none)
    call load_local(count, t_i64)
    call load_local(bytes, t_i64)
    call add_plain(o_greater, t_i64)
    call open_block(o_if)
    call copy_local(count, bytes, t_i64)
    call close_block()
    call load_local(to, t_u64)
    call load_local(address, t_u64)
    call load_local(count, t_u64)
    call add_plain(o_copy_memory, t_none)
  end subroutine copy_cut

  subroutine write_empty_as_one(box)                 ! 1 if an element has no bytes, otherwise 0
    integer(int64), intent(in) :: box
    call load_local(box + d_length, t_i64)
    call add_number(o_equal, t_i64, 0_int64)
    call convert(t_i32, t_i64)
  end subroutine write_empty_as_one

  recursive subroutine write_transferred_array(slot, box)
    integer, intent(in) :: slot(:)
    integer(int64), intent(in) :: box
    integer(int64) :: address, count, extent, bytes
    call reserve_local(8_int64, 8, address)
    call reserve_local(8_int64, 8, count)
    call reserve_local(8_int64, 8, bytes)
    call store_bytes_of(slot(1), address, count)
    call open_field(box, d_length)
    call write_element_bytes(slot(2))
    call add_plain(o_store, t_i64)
    call open_address(extent)
    if (slot(3) > 0) then
      call write_as(slot(3), t_i64)
    else                                             ! as many as are needed for all bytes
      call load_local(count, t_i64)
      call load_local(box + d_length, t_i64)
      call add_plain(o_add, t_i64)
      call write_empty_as_one(box)
      call add_plain(o_add, t_i64)
      call add_number(o_subtract, t_i64, 1_int64)
      call load_local(box + d_length, t_i64)
      call write_empty_as_one(box)
      call add_plain(o_add, t_i64)
      call add_plain(o_divide, t_i64)
    end if
    call add_plain(o_store, t_i64)
    call take_box(box, 1, extent)
    call add(o_local, t_none, 0, bytes)
    call load_local(extent, t_i64)
    call load_local(box + d_length, t_i64)
    call add_plain(o_multiply, t_i64)
    call add_plain(o_store, t_i64)
    call copy_cut(box + d_address, bytes, address, count)
  end subroutine write_transferred_array

  ! ------ sum, maxval, maxloc, any, dot_product and the like

  function reduction_of(n) result(r)                 ! 0: another intrinsic procedure
    integer, intent(in) :: n
    integer :: r
    r = 0
    select case (intrinsic(node(n)%symbol)%rule)
    case (i_sum, i_product, i_maxval, i_minval, i_count, i_any, i_all, i_maxloc, i_minloc, i_findloc, i_dot_product, &
          i_reduce)
      r = intrinsic(node(n)%symbol)%rule
    case default
      if (intrinsic(node(n)%symbol)%class /= c_reduction) return
      if (is_named(n, 'iall')) r = u_and
      if (is_named(n, 'iany')) r = u_or
      if (is_named(n, 'iparity') .or. is_named(n, 'parity')) r = u_xor
      if (is_named(n, 'norm2')) r = u_norm
    end select
  end function reduction_of

  recursive subroutine write_reduction_or_nothing(n, slot, place, is_done)
    integer, intent(in) :: n
    integer, intent(in) :: slot(:)
    integer(int64), intent(in) :: place
    logical, intent(out) :: is_done
    is_done = reduction_of(n) /= 0
    if (is_done) call write_reduction(n, slot, reduction_of(n), -1_int64, place)
  end subroutine write_reduction_or_nothing

  ! box: for the result if it is an array, -1: it is a value on the stack, a complex number at place
  recursive subroutine write_reduction(n, slot, r, box, place)
    integer, intent(in) :: n, r
    integer, intent(in) :: slot(:)
    integer(int64), intent(in) :: box, place
    type(sum_record) :: s
    integer(int64) :: value
    integer :: array, dim, before, k
    logical :: is_known
    array = slot(1)
    dim = 0
    s%mask = 0
    s%back = 0
    s%other = 0
    if (r == i_dot_product) then
      s%other = slot(2)
    else if (r == i_findloc) then
      s%other = slot(2)
      dim = slot(3)
      s%mask = slot(4)
      s%back = slot(5)
    else if (r == i_reduce) then
      dim = slot(3)
      s%mask = slot(4)
      s%other = slot(5)
    else
      dim = slot(2)
      s%mask = slot(3)
      s%back = slot(4)
    end if
    value = 0
    is_known = .true.
    if (dim > 0 .and. node(array)%rank > 1) call find_value(dim, value, is_known)
    before = prepared_count
    if (.not. is_known) call save_value(dim)
    call prepare_views(0, array)
    if (s%other > 0 .and. r /= i_reduce) call prepare_views(0, s%other)
    call prepare(array)
    if (s%other > 0 .and. r /= i_reduce) call prepare(s%other)
    if (s%other > 0 .and. r == i_reduce) call save_value(s%other)
    if (s%mask > 0) call prepare(s%mask)
    if (s%back > 0) call save_value(s%back)
    if (checks_bounds .and. is_checked_for(node(n)%token, rule_bounds)) then
      do k = 1, node(array)%rank
        if (s%mask > 0) call check_extent(s%mask, k, array, k, 'MASK argument', n)
        if (r == i_dot_product) call check_extent(s%other, k, array, k, 'argument B', n)
      end do
    end if
    s%array = array
    s%r = r
    s%rank = node(array)%rank
    s%type = ir_type(node(n)%type)
    s%is_complex = types(node(n)%type)%base == b_complex
    s%is_location = r == i_maxloc .or. r == i_minloc .or. r == i_findloc
    s%is_text = types(node(array)%type)%base == b_character .and. r /= i_findloc
    if (r == u_norm .and. s%type == t_f32) s%type = t_f64        ! no square is too large there
    if (r == i_reduce) then
      if (.not. s%is_text) s%is_complex = .not. is_value_type(node(n)%type)
      call open_operation(s, n, slot(2))
    end if
    if (s%is_location) then
      s%type = t_i64
      if (is_value_type(node(array)%type)) s%type = ir_type(node(array)%type)
    end if
    s%is_quick = is_quick_reduction(s)
    if (is_known) then
      call write_loops_of_reduction(n, s, int(value), box, place)
    else                                             ! one version for each dimension
      call write_as(dim, t_i32)
      call add_number(o_less, t_i32, 1_int64)
      call write_as(dim, t_i32)
      call add_number(o_greater, t_i32, int(s%rank, int64))
      call add_plain(o_or, t_i32)
      call fail_if('the dimension is wrong')
      do k = 1, s%rank
        call write_as(dim, t_i32)
        call add_number(o_equal, t_i32, int(k, int64))
        call open_block(o_if)
        call write_loops_of_reduction(n, s, k, box, place)
        call close_block()
      end do
    end if
    call forget(before)
  end subroutine write_reduction

  recursive subroutine write_loops_of_reduction(n, given, fixed, box, place)       ! fixed: the dimension, 0: all of them
    integer, intent(in) :: n, fixed
    type(sum_record), intent(in) :: given
    integer(int64), intent(in) :: box, place
    type(nest_record) :: nest
    type(sum_record) :: s
    integer(int64) :: shape, cursor
    integer :: array, r, k, j, type
    s = given
    array = s%array
    r = s%r
    type = ir_type(node(n)%type)
    call open_extents(array, s%rank, nest)
    nest%outer_index = index_place
    index_place = nest%index
    if (s%is_complex) call reserve_local(max(bytes_of(node(n)%type), 32_int64), 8, s%acc)
    if (.not. s%is_complex) call reserve_local(32_int64, 8, s%acc)
    call reserve_local(32_int64, 8, s%x)
    call reserve_local(32_int64, 8, s%y)
    call reserve_local(32_int64, 8, s%z)
    call reserve_local(8_int64*s%rank, 8, s%position)
    cursor = -1
    if (box >= 0) then
      call reserve_local(8_int64*s%rank, 8, shape)
      j = 0
      do k = 1, s%rank
        if (k == fixed .or. fixed == 0) cycle
        call copy_local(shape + 8*j, nest%extent + 8*(k - 1), t_i64)
        j = j + 1
      end do
      if (fixed == 0) call set_local(shape, t_i64, int(s%rank, int64))       ! maxloc(a)
      call open_field(box, d_length)
      if (s%is_text .and. .not. s%is_location) call write_element_bytes(array)
      if (.not. s%is_text .or. s%is_location) call add(o_constant, t_i64, 0, bytes_of(node(n)%type))
      call add_plain(o_store, t_i64)
      call take_box(box, node(n)%rank, shape)
      call open_address(cursor)
      call load_local(box + d_address, t_u64)
      call add_plain(o_store, t_u64)
    end if
    if (fixed > 0) then
      do k = s%rank, 1, -1
        if (k /= fixed) call open_loop(nest%index + 8*(k - 1), nest%extent + 8*(k - 1))
      end do
    end if
    call write_elements(s, nest, fixed)
    if (can_be_wrong(s)) then
      call write_doubt(s)
      call open_block(o_if)
      s%is_quick = .false.
      call write_elements(s, nest, fixed)
      call close_block()
    end if
    if (r == u_norm .and. type /= s%type) then
      call add(o_local, t_none, 0, s%acc)
      call load_local(s%acc, s%type)
      call convert(s%type, type)
      call add_plain(o_store, type)
    end if
    if (box >= 0 .and. fixed == 0) then
      do k = 1, s%rank
        call load_local(cursor, t_u64)
        call load_local(s%position + 8*(k - 1), t_i64)
        call convert(t_i64, type)
        call add_plain(o_store, type)
        call step_cursor(cursor, box)
      end do
    else if (box >= 0) then
      call load_local(cursor, t_u64)
      if (s%is_text .and. .not. s%is_location) then
        call load_local(s%acc, t_u64)
        call load_local(box + d_length, t_u64)
        call add_plain(o_copy_memory, t_none)
      else if (s%is_complex) then
        call add(o_local, t_none, 0, s%acc)
        call add(o_constant, t_u64, 0, bytes_of(node(n)%type))
        call add_plain(o_copy_memory, t_none)
      else
        call load_result(s, type)
        call add_plain(o_store, type)
      end if
      call step_cursor(cursor, box)
      do k = 1, s%rank
        if (k /= fixed) call close_loop(nest%index + 8*(k - 1))
      end do
    else if (s%is_text .and. .not. s%is_location) then
      call copy_local(place, s%acc, t_u64)
      call copy_local(place + 8, s%acc + 8, t_i64)
    else if (s%is_complex) then
      call add(o_local, t_none, 0, place)
      call add(o_local, t_none, 0, s%acc)
      call add(o_constant, t_u64, 0, bytes_of(node(n)%type))
      call add_plain(o_copy_memory, t_none)
    else
      call load_result(s, type)
    end if
    index_place = nest%outer_index
  end subroutine write_loops_of_reduction

  recursive subroutine write_elements(given, nest, fixed)        ! acc of all elements
    type(sum_record), intent(in) :: given
    type(nest_record), intent(in) :: nest
    integer, intent(in) :: fixed
    type(sum_record) :: s
    integer :: k
    s = given
    call start_reduction(s)
    call open_block(o_block)
    s%depth = depth
    do k = s%rank, 1, -1
      if (k == fixed .or. fixed == 0) call open_loop(nest%index + 8*(k - 1), nest%extent + 8*(k - 1))
    end do
    if (s%mask > 0) call write_condition(s%mask)
    if (s%mask > 0) call open_block(o_if)
    call add_element(s, fixed)
    if (s%mask > 0) call close_block()
    do k = 1, s%rank
      if (k == fixed .or. fixed == 0) call close_loop(nest%index + 8*(k - 1))
    end do
    call close_block()
    if (s%r == u_norm) call finish_norm(s)
    if (s%r == i_reduce) call set_missing_result(s)
    if (s%is_text .and. .not. s%is_location .and. s%r /= i_reduce) call fill_missing_text(s)
    if (s%is_quick) return
    if ((s%r == i_maxval .or. s%r == i_minval) .and. is_real_type(s%type)) call finish_extreme(s)
  end subroutine write_elements

  ! One comparison or one square for each element, and a second pass only where that is not enough. None if a function could
  ! do something twice
  function is_quick_reduction(s) result(answer)
    type(sum_record), intent(in) :: s
    logical :: answer
    answer = .false.
    if (s%type /= t_f32 .and. s%type /= t_f64) return
    if (s%r /= i_maxval .and. s%r /= i_minval .and. s%r /= u_norm) return
    answer = .not. has_call(s%array)
    if (answer .and. s%mask > 0) answer = .not. has_call(s%mask)
  end function is_quick_reduction

  function can_be_wrong(s) result(answer)            ! no square of kind 4 is too large or too small in kind 8
    type(sum_record), intent(in) :: s
    logical :: answer
    answer = s%is_quick
    if (s%r == u_norm .and. types(node(s%array)%type)%kind == 4) answer = .false.
  end function can_be_wrong

  function bits_of_infinity(type, is_negative) result(bits)          ! those of kind 8 for all longer ones
    integer, intent(in) :: type
    logical, intent(in) :: is_negative
    integer(int64) :: bits
    bits = 9218868437227405312_int64
    if (is_negative) bits = ior(bits, ishft(1_int64, 63))
    if (type == t_f32) bits = 2139095040
    if (type == t_f32 .and. is_negative) bits = 4286578688_int64
  end function bits_of_infinity

  subroutine write_doubt(s)                          ! a condition
    type(sum_record), intent(in) :: s
    call load_local(s%acc, s%type)
    if (s%r == u_norm) then                          ! a square was too large or too small, or an element is NaN
      call add(o_constant, s%type, 0, least_norm)
      call add_plain(o_greater, s%type)
      call load_local(s%acc, s%type)
      call add(o_constant, s%type, 0, most_norm)
      call add_plain(o_less, s%type)
      call add_plain(o_and, t_i32)
      call add_number(o_xor, t_i32, 1_int64)
    else                                             ! no element, only NaN or only the infinity
      call add(o_constant, s%type, 0, bits_of_infinity(s%type, s%r == i_maxval))
      call add_plain(o_equal, s%type)
    end if
  end subroutine write_doubt

  subroutine finish_norm(s)
    type(sum_record), intent(in) :: s
    call add(o_local, t_none, 0, s%acc)
    if (s%is_quick) then
      call load_local(s%acc, s%type)
      call add_plain(o_square_root, s%type)
    else
      call load_local(s%acc, s%type)
      call load_local(s%z, s%type)
      call add_plain(o_square_root, s%type)
      call add_plain(o_multiply, s%type)
    end if
    call add_plain(o_store, s%type)
  end subroutine finish_norm

  ! The operation of reduce as a call with two arguments: acc and an element, whose addresses are known in the loop
  subroutine open_operation(s, n, operation)
    type(sum_record), intent(inout) :: s
    integer, intent(in) :: n, operation
    integer :: head, first
    call new_node(e_call, (node(n)%token), s%call)
    call new_node((node(operation)%kind), (node(operation)%token), head)
    call new_node(e_parentheses, (node(s%array)%token), first)
    call new_node(e_parentheses, (node(s%array)%token), s%element)
    node(head)%child = node(operation)%child
    node(head)%last = node(operation)%last
    node(head)%symbol = node(operation)%symbol
    node(head)%type = node(operation)%type
    node(head)%next = first
    node(first)%type = node(s%array)%type
    node(first)%child = s%array
    node(first)%last = s%array
    node(first)%next = s%element
    node(s%element)%type = node(s%array)%type
    node(s%element)%child = s%array
    node(s%element)%last = s%array
    node(s%call)%symbol = node(operation)%symbol
    node(s%call)%type = node(n)%type
    node(s%call)%child = head
    node(s%call)%last = s%element
  end subroutine open_operation

  recursive subroutine set_result(s, n)              ! acc = n
    type(sum_record), intent(in) :: s
    integer, intent(in) :: n
    integer(int64) :: from
    integer :: before
    before = prepared_count
    if (s%is_text) then
      call store_text(n, s%x)
      call load_local(s%acc, t_u64)
      call load_local(s%x, t_u64)
      call load_local(s%acc + 8, t_u64)
    else
      call open_address(from)
      call write_reference(n)
      call add_plain(o_store, t_u64)
      call add(o_local, t_none, 0, s%acc)
      call load_local(from, t_u64)
      call add(o_constant, t_u64, 0, bytes_of(node(n)%type))
    end if
    call add_plain(o_copy_memory, t_none)
    call forget(before)
  end subroutine set_result

  recursive subroutine add_with_operation(s)         ! z: there was an element before
    type(sum_record), intent(in) :: s
    integer :: before, first
    integer(int64) :: element
    before = prepared_count
    call load_local(s%z, t_i32)
    call open_block(o_if)
    first = node(node(s%call)%child)%next
    if (s%is_text) then
      call store_text(s%array, s%y)
      call set_prepared(s%element, p_text, s%y)
      call set_prepared(first, p_text, s%acc)
    else
      call open_address(element)
      call write_reference(s%array)
      call add_plain(o_store, t_u64)
      call set_prepared(s%element, p_address, element)
      call open_address(element)
      call add(o_local, t_none, 0, s%acc)
      call add_plain(o_store, t_u64)
      call set_prepared(first, p_address, element)
    end if
    call set_result(s, s%call)
    call forget(before)
    call add_plain(o_else, t_none)
    call set_result(s, s%array)
    call set_local(s%z, t_i32, 1_int64)
    call close_block()
  end subroutine add_with_operation

  recursive subroutine set_missing_result(s)         ! of reduce without an element
    type(sum_record), intent(in) :: s
    call load_local(s%z, t_i32)
    call add_number(o_equal, t_i32, 0_int64)
    if (s%other > 0) then
      call open_block(o_if)
      call set_result(s, s%other)
      call close_block()
    else
      call fail_if('reduce has neither an element nor identity')
    end if
  end subroutine set_missing_result

  recursive subroutine fill_missing_text(s)          ! there was no element
    type(sum_record), intent(in) :: s
    call load_local(s%acc, t_u64)
    call add_number(o_equal, t_u64, 0_int64)
    call open_block(o_if)
    call add(o_local, t_none, 0, s%acc + 8)
    call write_element_bytes(s%array)
    call add_plain(o_store, t_i64)
    call add(o_local, t_none, 0, s%acc)
    call load_local(s%acc + 8, t_i64)
    call take()
    call add_plain(o_store, t_u64)
    call load_local(s%acc, t_u64)
    if (s%r == i_maxval) then
      call load_local(s%acc + 8, t_u64)
      call add_plain(o_clear_memory, t_none)
    else
      call load_local(s%acc + 8, t_i32)
      call add(o_call, t_none, n_fill_highest, 2_int64)
    end if
    call close_block()
  end subroutine fill_missing_text

  recursive subroutine compare_with_best(s, operation)           ! x with acc, i32
    type(sum_record), intent(in) :: s
    integer, intent(in) :: operation
    if (.not. s%is_text) then
      call load_local(s%x, s%type)
      call load_local(s%acc, s%type)
      call add_plain(operation, s%type)
      return
    end if
    call load_local(s%acc, t_u64)
    call load_local(s%acc + 8, t_i32)
    call load_local(s%x, t_u64)
    call load_local(s%x + 8, t_i32)
    call call_comparison(s%array)
    call add_number(operation, t_i32, 0_int64)
  end subroutine compare_with_best

  subroutine load_result(s, type)
    type(sum_record), intent(in) :: s
    integer, intent(in) :: type
    if (s%is_location) then
      call load_local(s%position, t_i64)
      call convert(t_i64, type)
    else
      call load_local(s%acc, type)
    end if
  end subroutine load_result

  function is_real_type(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    answer = type >= t_f32 .and. type <= t_x16
  end function is_real_type

  recursive subroutine finish_extreme(s)             ! of an array of reals, if nothing was beyond the infinity at the start
    type(sum_record), intent(in) :: s
    call load_local(s%acc, s%type)
    call add(o_constant, s%type, 0, bits_of_infinity(s%type, s%r == i_maxval))
    call add_plain(o_equal, s%type)
    call open_block(o_if)
    call load_local(s%z, t_i32)
    call add_number(o_equal, t_i32, 0_int64)
    call open_block(o_if)
    call set_first_value(s)
    call close_block()
    call load_local(s%z, t_i32)
    call add_number(o_equal, t_i32, 1_int64)
    call open_block(o_if)
    call copy_local(s%acc, s%x, s%type)              ! the last one, NaN
    call close_block()
    call close_block()
  end subroutine finish_extreme

  function bits_of_one(type) result(bits)            ! those of kind 8 for all longer ones
    integer, intent(in) :: type
    integer(int64) :: bits
    bits = 1
    if (type == t_f32) bits = 1065353216
    if (type >= t_f64 .and. type <= t_x16) bits = 4607182418800017408_int64
  end function bits_of_one

  recursive subroutine start_reduction(s)
    type(sum_record), intent(in) :: s
    if (s%r == i_reduce) then
      call set_local(s%z, t_i32, 0_int64)
      if (.not. s%is_text) return
      call add(o_local, t_none, 0, s%acc + 8)
      call write_element_bytes(s%array)
      call add_plain(o_store, t_i64)
      call add(o_local, t_none, 0, s%acc)
      call load_local(s%acc + 8, t_i64)
      call take()
      call add_plain(o_store, t_u64)
      return
    end if
    if (s%is_text) then
      call set_local(s%acc, t_i64, 0_int64)
      call set_local(s%acc + 8, t_i64, 0_int64)
      if (.not. s%is_location) return
    end if
    if ((s%r == i_maxval .or. s%r == i_minval) .and. is_real_type(s%type)) then
      call set_local(s%z, t_i32, 0_int64)
      call set_local(s%acc, s%type, bits_of_infinity(s%type, s%r == i_maxval))      ! a comparison with NaN would set a flag
      return
    end if
    call set_first_value(s)
  end subroutine start_reduction

  subroutine set_first_value(s)
    type(sum_record), intent(in) :: s
    integer(int64) :: value
    integer :: k
    value = 0
    select case (s%r)
    case (i_product)
      value = bits_of_one(s%type)
    case (u_norm)
      if (.not. s%is_quick) call set_local(s%z, s%type, bits_of_one(s%type))
    case (i_all)
      value = 1
    case (u_and)
      value = -1
    case (i_minval)
      value = largest(s%type)
    case (i_maxval)
      value = -largest(s%type) - 1
      if (s%type > t_i64 .and. s%type <= t_u64) value = 0
      if (s%type == t_f32) value = largest(s%type) + 2147483648_int64
      if (s%type == t_f64 .or. s%type == t_f16) value = ior(largest(s%type), ishft(1_int64, 63))
    case (i_maxloc, i_minloc, i_findloc)
      do k = 0, s%rank - 1
        call set_local(s%position + 8*k, t_i64, 0_int64)
      end do
      return
    end select
    call set_local(s%acc, s%type, value)
    if (type_bytes(s%type) == 16 .and. s%r == i_minval) call set_wide_extreme(s%acc, s%type, 1)
    if (type_bytes(s%type) == 16 .and. s%r == i_maxval) call set_wide_extreme(s%acc, s%type, 2)
    if (s%is_complex) call set_local(s%acc + type_bytes(s%type), s%type, 0_int64)
  end subroutine set_first_value

  ! acc is the largest element so far, z the sum of the squares relative to it, so that no square is too large or too small
  recursive subroutine add_square(s)
    type(sum_record), intent(in) :: s
    call store_as(s%array, s%type, s%x)
    call load_local(s%x, s%type)
    call add_number(o_less, s%type, 0_int64)
    call open_block(o_if)
    call add(o_local, t_none, 0, s%x)
    call load_local(s%x, s%type)
    call add_plain(o_negate, s%type)
    call add_plain(o_store, s%type)
    call close_block()
    call load_local(s%x, s%type)
    call add_number(o_not_equal, s%type, 0_int64)
    call open_block(o_if)
    call load_local(s%acc, s%type)
    call load_local(s%x, s%type)
    call add_plain(o_less, s%type)
    call open_block(o_if)
    call add(o_local, t_none, 0, s%z)
    call load_local(s%z, s%type)
    call add_ratio(s, s%acc, s%x)
    call add_plain(o_multiply, s%type)
    call add(o_constant, s%type, 0, bits_of_one(s%type))
    call add_plain(o_add, s%type)
    call add_plain(o_store, s%type)
    call copy_local(s%acc, s%x, s%type)
    call add_plain(o_else, t_none)
    call add(o_local, t_none, 0, s%z)
    call load_local(s%z, s%type)
    call add_ratio(s, s%x, s%acc)
    call add_plain(o_add, s%type)
    call add_plain(o_store, s%type)
    call close_block()
    call close_block()
  end subroutine add_square

  subroutine add_ratio(s, a, b)                      ! (a/b)**2
    type(sum_record), intent(in) :: s
    integer(int64), intent(in) :: a, b
    call add(o_local, t_none, 0, s%y)
    call load_local(a, s%type)
    call load_local(b, s%type)
    call add_plain(o_divide, s%type)
    call add_plain(o_store, s%type)
    call load_local(s%y, s%type)
    call load_local(s%y, s%type)
    call add_plain(o_multiply, s%type)
  end subroutine add_ratio

  subroutine write_no_number(place, type)            ! a condition
    integer(int64), intent(in) :: place
    integer, intent(in) :: type
    call load_local(place, type)
    call load_local(place, type)
    call add_plain(o_not_equal, type)
  end subroutine write_no_number

  recursive subroutine add_element(s, fixed)
    type(sum_record), intent(in) :: s
    integer, intent(in) :: fixed
    integer(int64) :: step
    integer :: operation
    step = type_bytes(s%type)
    select case (s%r)
    case (i_reduce)
      call add_with_operation(s)
    case (i_count)
      call write_condition(s%array)
      call open_block(o_if)
      call change_local(s%acc, s%type, o_add, 1_int64)
      call close_block()
    case (i_any, i_all)                              ! one element can decide
      call write_condition(s%array)
      if (s%r == i_all) call add_number(o_xor, t_i32, 1_int64)
      call open_block(o_if)
      if (s%r == i_any) call set_local(s%acc, s%type, 1_int64)
      if (s%r == i_all) call set_local(s%acc, s%type, 0_int64)
      call branch(s%depth, .false.)
      call close_block()
    case (i_maxval, i_minval)
      if (s%is_text) then
        call store_text(s%array, s%x)
        call load_local(s%acc, t_u64)
        call add_number(o_equal, t_u64, 0_int64)
        if (s%r == i_maxval) call compare_with_best(s, o_greater)
        if (s%r == i_minval) call compare_with_best(s, o_less)
        call add_plain(o_or, t_i32)
        call open_block(o_if)
        call copy_local(s%acc, s%x, t_u64)
        call copy_local(s%acc + 8, s%x + 8, t_i32)
        call close_block()
        return
      end if
      call store_as(s%array, s%type, s%x)
      if (s%is_quick) then                           ! NaN never gets into acc
        call add(o_local, t_none, 0, s%acc)
        call load_local(s%x, s%type)
        call load_local(s%acc, s%type)
        call add_plain(o_any_order, t_none)
        if (s%r == i_maxval) call add_plain(o_larger, s%type)
        if (s%r == i_minval) call add_plain(o_smaller, s%type)
        call add_plain(o_store, s%type)
        return
      end if
      call load_local(s%x, s%type)
      call load_local(s%acc, s%type)
      if (s%r == i_maxval) call add_plain(o_greater, s%type)
      if (s%r == i_minval) call add_plain(o_less, s%type)
      call open_block(o_if)
      call copy_local(s%acc, s%x, s%type)
      if (is_real_type(s%type)) then                 ! z: 0 without an element, 1 if all were NaN, 2 if not
        call add_plain(o_else, t_none)
        call load_local(s%z, t_i32)
        call add_number(o_less, t_i32, 2_int64)
        call open_block(o_if)
        call set_local(s%z, t_i32, 2_int64)
        call write_no_number(s%x, s%type)
        call open_block(o_if)
        call set_local(s%z, t_i32, 1_int64)
        call close_block()
        call close_block()
      end if
      call close_block()
    case (i_dot_product)
      if (s%is_complex) then
        call write_complex(s%array, s%type, s%x)
        if (types(node(s%array)%type)%base == b_complex) then    ! its conjugate
          call add(o_local, t_none, 0, s%x + step)
          call load_local(s%x + step, s%type)
          call add_plain(o_negate, s%type)
          call add_plain(o_store, s%type)
        end if
        call write_complex(s%other, s%type, s%y)
        call add_complex_product(s%acc, s%x, s%y, s%z, only_part(s%array), only_part(s%other), s%type)
        return
      end if
      call store_as(s%array, s%type, s%x)
      call store_as(s%other, s%type, s%y)
      call add_product(s%acc, s%x, s%y, s%type, types(node(s%array)%type)%base == b_logical)
    case (u_norm)
      if (s%is_quick) then
        call store_as(s%array, s%type, s%x)
        call add_product(s%acc, s%x, s%x, s%type, .false.)
      else
        call add_square(s)
      end if
    case (i_maxloc, i_minloc, i_findloc)
      call compare_element(s, fixed)
    case default
      if (s%is_complex) then
        call write_complex(s%array, s%type, s%x)
        if (s%r == i_sum) then
          call add_to_local(s%acc, s%x, s%type)
          call add_to_local(s%acc + step, s%x + step, s%type)
        else
          call write_products(s%z, s%acc, s%x, s%acc + step, s%x + step, o_subtract, s%type)
          call write_products(s%z + step, s%acc, s%x + step, s%acc + step, s%x, o_add, s%type)
          call copy_local(s%acc, s%z, s%type)
          call copy_local(s%acc + step, s%z + step, s%type)
        end if
        return
      end if
      operation = o_add
      if (s%r == i_product) operation = o_multiply
      if (s%r == u_and) operation = o_and
      if (s%r == u_or) operation = o_or
      if (s%r == u_xor) operation = o_xor
      call add(o_local, t_none, 0, s%acc)
      call load_local(s%acc, s%type)
      call write_as(s%array, s%type)
      if (operation == o_add .and. is_product(s%array)) call keep_rounding(s%type)
      if (operation == o_add) call add_to_sum(s%type)
      if (operation /= o_add) call add_plain(operation, s%type)
      call add_plain(o_store, s%type)
    end select
  end subroutine add_element

  recursive subroutine compare_element(s, fixed)     ! for the place of an element
    type(sum_record), intent(in) :: s
    integer, intent(in) :: fixed
    integer :: k, operation
    logical :: is_findloc
    is_findloc = s%r == i_findloc
    if (is_findloc) then
      if (types(node(s%array)%type)%base == b_character) then
        call write_comparison_of_texts(s%array, s%other, o_equal)
      else if (types(node(s%array)%type)%base == b_complex .or. types(node(s%other)%type)%base == b_complex) then
        call write_comparison_of_complex(s%array, s%other, op_equal)
      else
        k = wider(node(s%array)%type, node(s%other)%type)
        call write_two(s%array, s%other, k, o_equal)
      end if
      if (s%back == 0) then                          ! the first one that is equal
        call open_block(o_if)
        call store_position(s, fixed)
        call branch(s%depth, .false.)
        call close_block()
        return
      end if
      call load_local(s%position, t_i64)
      call add_number(o_equal, t_i64, 0_int64)
      call write_condition(s%back)
      call add_plain(o_or, t_i32)
      call add_plain(o_and, t_i32)
      call open_block(o_if)
      call store_position(s, fixed)
      call close_block()
      return
    end if
    if (.not. s%is_text .and. .not. is_value_type(node(s%array)%type)) call reject(node(s%array)%token, 'not supported here')
    if (s%is_text) call store_text(s%array, s%x)
    if (.not. s%is_text) call store_as(s%array, s%type, s%x)
    operation = o_greater
    if (s%r == i_minloc) operation = o_less
    call compare_with_best(s, operation)
    call load_local(s%position, t_i64)
    call add_number(o_equal, t_i64, 0_int64)
    call add_plain(o_or, t_i32)
    if (is_real_type(s%type) .and. .not. s%is_text) then         ! any number instead of none
      call write_no_number(s%acc, s%type)
      call load_local(s%x, s%type)
      call load_local(s%x, s%type)
      call add_plain(o_equal, s%type)
      call add_plain(o_and, t_i32)
      call add_plain(o_or, t_i32)
    end if
    if (s%back > 0) then
      call compare_with_best(s, o_equal)
      call write_condition(s%back)
      call add_plain(o_and, t_i32)
      call add_plain(o_or, t_i32)
    end if
    call open_block(o_if)
    if (s%is_text) then
      call copy_local(s%acc, s%x, t_u64)
      call copy_local(s%acc + 8, s%x + 8, t_i32)
    else
      call copy_local(s%acc, s%x, s%type)
    end if
    call store_position(s, fixed)
    call close_block()
  end subroutine compare_element

  subroutine store_position(s, fixed)
    type(sum_record), intent(in) :: s
    integer, intent(in) :: fixed
    integer :: k
    do k = 1, s%rank
      if (fixed > 0 .and. k /= fixed) cycle
      if (fixed > 0) call add(o_local, t_none, 0, s%position)
      if (fixed == 0) call add(o_local, t_none, 0, s%position + 8*(k - 1))
      call load_local(index_place + 8*(k - 1), t_i64)
      call add_number(o_add, t_i64, 1_int64)
      call add_plain(o_store, t_i64)
    end do
  end subroutine store_position

  ! ------ Assignments

  subroutine open_box_field(box, field)              ! its address. box: place of the address of the box
    integer(int64), intent(in) :: box
    integer, intent(in) :: field
    call load_local(box, t_u64)
    call note_descriptor()
    call add_offset(int(field, int64))
  end subroutine open_box_field

  subroutine note_placed(s)
    integer, intent(in) :: s
    if (placed_count == size(placed) .or. is_placed(s)) return
    placed_count = placed_count + 1
    placed(placed_count) = s
  end subroutine note_placed

  function is_placed(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    integer :: i
    answer = .false.
    do i = 1, placed_count
      if (placed(i) == s) answer = .true.
    end do
  end function is_placed

  recursive subroutine write_assignment(a, b)
    integer, intent(in) :: a, b
    integer(int64) :: to, length, old
    integer :: s, before
    logical :: keeps_shape
    if (node(b)%kind == e_choice .and. types(node(b)%type)%is_class) then
      call assign_chosen(a, node(b)%child)
      return
    end if
    if (types(node(a)%type)%base == b_derived) then
      call save_subscripts(a)
      call save_subscripts(b)
    end if
    s = node(a)%symbol
    if ((node(a)%kind == e_name .or. node(a)%kind == e_member) .and. s > 0) then
      keeps_shape = node(b)%rank == 0
      if (keeps_shapes .and. .not. keeps_shape) keeps_shape = is_checked_for(node(a)%token, rule_shapes)
      if (symbol(s)%is_allocatable .and. .not. is_sized_by_object(s) .and. &
          .not. (node(a)%rank > 0 .and. keeps_shape .and. .not. types(symbol(s)%type)%is_class)) then
        call open_address(to)
        call write_box_address(a)
        call add_plain(o_store, t_u64)
        if (is_placed(s)) then
          call open_address(old)
          call load_local(to, t_u64)
          call load_box_field(d_address, t_u64)
          call add_plain(o_store, t_u64)
        end if
        call widen_box(s, to)
        call store_allocatable(to, s, a, b)
        call narrow_box(s, to)
        if (is_placed(s)) then
          call load_local(old, t_i64)
          call load_local(to, t_u64)
          call add(o_call, t_none, n_keep_place, 2_int64)
        end if
        return
      end if
      if (symbol(s)%is_allocatable .and. .not. is_sized_by_object(s) .and. node(a)%rank > 0 .and. node(b)%rank == 0 .and. &
          types(node(a)%type)%base == b_character .and. types(symbol(s)%type)%length == l_deferred .and. .not. keeps_shapes) then
        before = prepared_count
        call take_length_of(a, b)
        call assign_array(a, b)
        call forget(before)
        return
      end if
    end if
    if (node(a)%rank > 0) then
      call assign_array(a, b)
      return
    end if
    if (is_value_type(node(a)%type)) then
      call write_address(a)
      growing_sum = growing_sum_of(a, b)
      growing_name = a
      call write_as(b, ir_type(node(a)%type))
      growing_sum = 0
      call add_plain(o_store, ir_type(node(a)%type))
      return
    end if
    if (types(node(a)%type)%base == b_character) call fix_text(a)
    call open_address(to)
    if (types(node(a)%type)%base == b_character) call write_text_address(a)
    if (types(node(a)%type)%base /= b_character) call write_address(a)
    call add_plain(o_store, t_u64)
    call open_length(a, length)
    call store_value(to, node(a)%type, length, b, .false.)
  end subroutine write_assignment

  recursive subroutine take_length_of(a, b)          ! a = b for all elements of an allocated array of texts, whose bounds stay
    integer, intent(in) :: a, b
    integer(int64) :: to, place, lower, extent
    integer :: k
    if (.not. is_prepared(b)) then
      call reserve_local(32_int64, 8, place)
      call store_own_text(b, place)
      call set_prepared(b, p_text, place)
    end if
    call open_address(to)
    call write_box_address(a)
    call add_plain(o_store, t_u64)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call reserve_local(8_int64*node(a)%rank, 8, lower)
    call reserve_local(8_int64*node(a)%rank, 8, extent)
    do k = 1, node(a)%rank
      call add(o_local, t_none, 0, lower + 8*(k - 1))
      call load_local(to, t_u64)
      call load_box_field(dimension_place(k, d_lower), t_i64)
      call add_plain(o_store, t_i64)
      call add(o_local, t_none, 0, extent + 8*(k - 1))
      call load_local(to, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_plain(o_store, t_i64)
    end do
    call add(o_local, t_none, 0, lower)
    call add(o_local, t_none, 0, extent)
    call add(o_constant, t_i32, 0, int(node(a)%rank, int64))
    call write_character_count(b)
    call scale_length((node(a)%type), t_i32)
    call convert(t_i32, t_i64)
    call load_local(to, t_u64)
    call add(o_call, t_none, n_refit, 5_int64)
    call close_block()
  end subroutine take_length_of

  recursive subroutine assign_chosen(a, condition)   ! a = (c ? x : y) of a class: each value has its own type
    integer, intent(in) :: a, condition
    integer :: value
    value = node(condition)%next
    call write_condition(condition)
    call open_block(o_if)
    call write_assignment(a, value)
    call add_plain(o_else, t_none)
    value = node(value)%next
    if (node(value)%next > 0) call assign_chosen(a, value)
    if (node(value)%next == 0) call write_assignment(a, value)
    call close_block()
  end subroutine assign_chosen

  recursive subroutine open_length(n, length)        ! of a text, for store_value
    integer, intent(in) :: n
    integer(int64), intent(out) :: length
    integer(int64) :: place
    length = constant_length(node(n)%type)
    if (types(node(n)%type)%base /= b_character .or. types(node(n)%type)%length >= 0) return
    call open_address(place)
    call write_length(n)
    call add_plain(o_store, t_i32)
    length = local_length(place)
  end subroutine open_length

  recursive subroutine assign_array(a, b)
    integer, intent(in) :: a, b
    call assign_masked(a, b, -1_int64)
  end subroutine assign_array

  subroutine take_known_extents(a, b, nest)          ! of b, where those of a are only known at run time
    integer, intent(in) :: a, b
    type(nest_record), intent(in) :: nest
    integer :: k
    integer(int64) :: count
    if (may_be_missing(b) .or. may_be_empty(b, 0)) return
    do k = 1, nest%rank
      call count_dimension(a, k, count)
      if (count >= 0) cycle
      call count_dimension(b, k, count)
      if (count >= 0) call set_local(nest%extent + 8*(k - 1), t_i64, count)
    end do
  end subroutine take_known_extents

  subroutine set_mask(mask)                          ! for the values prepared next, -1: none
    integer(int64), intent(in) :: mask
    is_masked = mask >= 0
    mask_place = mask
  end subroutine set_mask

  recursive subroutine assign_masked(a, b, mask)     ! mask: place of the address of the box of its values, -1: all elements
    integer, intent(in) :: a, b
    integer(int64), intent(in) :: mask
    type(nest_record) :: nest
    integer(int64) :: to, length
    integer :: before, index
    if (mask < 0 .and. has_final(node(a)%type) .and. .not. has_vector(a)) then
      if (.not. has_assigned_part(node(a)%type) .and. .not. types(node(a)%type)%is_class) then
        call assign_ended_array(a, b)
        return
      end if
    end if
    if (checks_pointers .and. node(b)%rank == 0) then
      if (is_checked_for(node(a)%token, rule_pointers) .and. may_be_empty(a, 0)) call check_target_array(a)
    end if
    before = prepared_count
    moved_node = 0
    if (node(b)%rank > 0 .and. has_own_memory(b)) then
      if (mask < 0 .or. node(b)%kind /= e_constructor) moved_node = b
    end if
    if (has_allocatable(node(b)%type)) call save_changed_object(a, b)          ! v = v(1)
    call set_mask(mask)
    call prepare_source(a, b)
    call set_mask(-1_int64)
    if (node(a)%kind == e_part) then                 ! i(i) = b: the indices are those from before
      index = node(node(a)%child)%next
      do while (index > 0)
        if (node(index)%rank > 0) call prepare_source(a, index)
        index = node(index)%next
      end do
    end if
    call prepare(a)
    call open_length(a, length)
    call open_extents(a, node(a)%rank, nest)
    if (checks_bounds) call check_shapes(b, a, nest)
    if (.not. checks_bounds .and. node(b)%rank > 0) call take_known_extents(a, b, nest)
    if (mask < 0 .and. can_be_block(a, b)) then
      call copy_blocks(a, b, nest)
      moved_node = 0
      call forget(before)
      return
    end if
    if (mask < 0 .and. is_flat(a)) then
      if (is_flat(b)) call join_dimensions(nest)
    end if
    call open_loops(nest)
    if (mask >= 0) then
      call write_box_element(mask, node(a)%rank)
      call add_plain(o_load, t_i32)
      call open_block(o_if)
    end if
    call open_address(to)
    call write_address(a)
    call add_plain(o_store, t_u64)
    call store_value(to, node(a)%type, length, b, .false.)
    moved_node = 0
    if (mask >= 0) call close_block()
    call close_nest(nest)
    call forget(before)
  end subroutine assign_masked

  function can_be_block(a, b) result(answer)         ! values of the same form in two prepared boxes
    integer, intent(in) :: a, b
    logical :: answer
    answer = .false.
    if (node(a)%rank < 1 .or. node(a)%rank /= node(b)%rank .or. .not. is_value_type(node(a)%type)) return
    if (types(node(a)%type)%base /= types(node(b)%type)%base) return
    if (bytes_of(node(a)%type) /= bytes_of(node(b)%type)) return
    if (.not. is_prepared(a) .or. .not. is_prepared(b)) return
    answer = prepared_kind(a) == p_box .and. prepared_kind(b) == p_box
  end function can_be_block

  ! All elements are copied at once if neither side has gaps, otherwise those of the first dimension
  recursive subroutine copy_blocks(a, b, nest)
    integer, intent(in) :: a, b
    type(nest_record), intent(in) :: nest
    integer(int64) :: gaps, bytes
    if (nest%rank == 1) then
      call copy_columns(a, b, nest)
      return
    end if
    call reserve_local(8_int64, 8, gaps)
    call reserve_local(8_int64, 8, bytes)
    call find_gaps(a, b, nest, gaps, bytes)
    call load_local(gaps, t_i64)
    call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_equal, t_i64)
    call open_block(o_if)
    call load_local(prepared_place(a), t_u64)
    call load_box_field(d_address, t_u64)
    call load_local(prepared_place(b), t_u64)
    call load_box_field(d_address, t_u64)
    call load_local(bytes, t_i64)
    call convert(t_i64, t_u64)
    call add_plain(o_copy_memory, t_none)
    call close_block()
    call load_local(gaps, t_i64)
    call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_not_equal, t_i64)
    call open_block(o_if)
    call copy_columns(a, b, nest)
    call close_block()
    index_place = nest%outer_index
  end subroutine copy_blocks

  ! gaps: 0 if each distance is the size of all before it, and no dimension is empty. bytes: of all elements
  subroutine find_gaps(a, b, nest, gaps, bytes)
    integer, intent(in) :: a, b
    type(nest_record), intent(in) :: nest
    integer(int64), intent(in) :: gaps, bytes        ! places
    integer :: k
    call set_local(gaps, t_i64, 0_int64)
    call set_local(bytes, t_i64, bytes_of(node(a)%type))
    do k = 1, nest%rank
      call add(o_local, t_none, 0, gaps)
      call load_local(gaps, t_i64)
      call add_difference(prepared_place(a), k, bytes)
      call add_difference(prepared_place(b), k, bytes)
      call load_local(nest%extent + 8*(k - 1), t_i64)          ! the sign of the number of elements - 1
      call add(o_constant, t_i64, 0, 1_int64)
      call add_plain(o_subtract, t_i64)
      call add(o_constant, t_i64, 0, 63_int64)
      call add_plain(o_shift_right, t_i64)
      call add_plain(o_or, t_i64)
      call add_plain(o_store, t_i64)
      call add(o_local, t_none, 0, bytes)
      call load_local(bytes, t_i64)
      call load_local(nest%extent + 8*(k - 1), t_i64)
      call add_plain(o_multiply, t_i64)
      call add_plain(o_store, t_i64)
    end do
  end subroutine find_gaps

  subroutine add_difference(box, k, bytes)
    integer(int64), intent(in) :: box, bytes         ! places
    integer, intent(in) :: k
    call load_local(box, t_u64)
    call load_box_field(int(dimension_place(k, d_stride)), t_i64)
    call load_local(bytes, t_i64)
    call add_plain(o_xor, t_i64)
    call add_plain(o_or, t_i64)
  end subroutine add_difference

  ! The elements of the first dimension are copied at once if there are at least 8 without gaps on both sides. Fewer are faster
  ! one by one
  recursive subroutine copy_columns(a, b, nest)
    integer, intent(in) :: a, b
    type(nest_record), intent(in) :: nest
    integer(int64) :: is_block, bytes
    integer :: k
    bytes = bytes_of(node(a)%type)
    call reserve_local(8_int64, 8, is_block)
    call set_local(is_block, t_i64, 0_int64)
    call open_if_dense(prepared_place(a), bytes)
    call open_if_dense(prepared_place(b), bytes)
    call load_local(nest%extent, t_i64)
    call add(o_constant, t_i64, 0, 8_int64)
    call add_plain(o_greater_equal, t_i64)
    call open_block(o_if)
    call set_local(is_block, t_i64, 1_int64)
    call close_block()
    call close_block()
    call close_block()
    do k = nest%rank, 2, -1
      call open_loop(nest%index + 8*(k - 1), nest%extent + 8*(k - 1))
    end do
    index_place = nest%index
    call set_local(nest%index, t_i64, 0_int64)
    call load_local(is_block, t_i64)
    call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_not_equal, t_i64)
    call open_block(o_if)
    call write_box_element(prepared_place(a), nest%rank)
    call write_box_element(prepared_place(b), nest%rank)
    call load_local(nest%extent, t_i64)
    call add(o_constant, t_i64, 0, bytes)
    call add_plain(o_multiply, t_i64)
    call convert(t_i64, t_u64)
    call add_plain(o_copy_memory, t_none)
    call close_block()
    call load_local(is_block, t_i64)
    call add(o_constant, t_i64, 0, 0_int64)
    call add_plain(o_equal, t_i64)
    call open_block(o_if)
    call open_loop(nest%index, nest%extent)
    call write_address(a)
    call write_as(b, ir_type(node(a)%type))
    call add_plain(o_store, ir_type(node(a)%type))
    call close_loop(nest%index)
    call close_block()
    do k = 2, nest%rank
      call close_loop(nest%index + 8*(k - 1))
    end do
    index_place = nest%outer_index
  end subroutine copy_columns

  subroutine open_if_dense(box, bytes)               ! box: place of its address
    integer(int64), intent(in) :: box, bytes
    call load_local(box, t_u64)
    call load_box_field(int(dimension_place(1, d_stride)), t_i64)
    call add(o_constant, t_i64, 0, bytes)
    call add_plain(o_equal, t_i64)
    call open_block(o_if)
  end subroutine open_if_dense

  recursive subroutine assign_ended_array(a, b)      ! all elements of a end together, so all of b is calculated before
    integer, intent(in) :: a, b
    type(nest_record) :: nest
    integer(int64) :: old, box, place
    integer :: before, type, name
    logical :: is_shared                             ! the components of b keep what they have
    before = prepared_count
    type = node(a)%type
    is_shared = node(b)%rank == 0
    call open_address(old)
    call write_box(a, .false.)
    call add_plain(o_store, t_u64)
    call reserve_local(8_int64, 8, place)
    if (node(b)%rank == 0) then
      call reserve_local(bytes_of(type), 8, box)
      call store_own_copy(b, type, box)
      call add(o_local, t_none, 0, place)
      call add(o_local, t_none, 0, box)
      call add_plain(o_store, t_u64)
      call set_prepared(b, p_address, place)
    else
      call reserve_local(box_bytes(node(b)%rank, .true.), 8, box)
      call store_temporary(b, box)
      if (.not. temporary_is_own) is_shared = .true.
      call add(o_local, t_none, 0, place)
      call add(o_local, t_none, 0, box)
      call add_plain(o_store, t_u64)
      call set_prepared(b, p_box, place)
    end if
    call free_array(old, type)
    call prepare(a)
    call open_nest(a, node(a)%rank, nest)
    call write_address(a)
    call write_derived(b)
    if (is_shared .and. has_allocatable(type)) then
      call request_type(r_copy, type, name)
      call add(o_call, t_none, name, 2_int64)
    else
      call add(o_constant, t_u64, 0, bytes_of(type))
      call add_plain(o_copy_memory, t_none)
    end if
    call close_nest(nest)
    if (node(b)%rank == 0 .and. has_allocatable(type)) then
      call request_type(r_free_parts, type, name)
      call add(o_local, t_none, 0, box)
      call add(o_call, t_none, name, 1_int64)
    end if
    call forget(before)
  end subroutine assign_ended_array

  ! What is assigned to a is calculated before if it depends on elements that were changed already
  recursive subroutine prepare_source(a, b)
    integer, intent(in) :: a, b
    integer(int64) :: box, place
    logical :: is_changed
    if (is_prepared(b)) then
      if (moved_node == b) moved_node = 0
      return
    end if
    call prepare_views(a, b)
    if (is_prepared(b)) then
      moved_node = 0
      return
    end if
    call find_reference(b, a, is_changed)
    if (is_changed .and. node(b)%rank == 0) then     ! a text
      call reserve_local(32_int64, 8, box)
      call store_own_text(b, box)
      call set_prepared(b, p_text, box)
      return
    end if
    if (.not. is_changed) then
      call prepare(b)
      if (node(b)%kind /= e_constructor .and. moved_node == b) moved_node = 0
      return
    end if
    call reserve_local(box_bytes(node(b)%rank, .true.), 8, box)
    if (.not. types(node(b)%type)%is_class .and. (moved_node == b .or. .not. has_allocatable(node(b)%type))) &
      needed_mask = mask_place
    call store_temporary(b, box)
    if (temporary_is_own .and. moved_node /= b) call end_parts_later(b, box)
    if (.not. temporary_is_own .and. moved_node == b) moved_node = 0
    if (types(node(b)%type)%is_class) then
      call open_field(box, dimension_place(node(b)%rank + 1, 0))
      call write_table(b)
      call add_plain(o_store, t_u64)
    end if
    call open_address(place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call set_prepared(b, p_box, place)
  end subroutine prepare_source

  recursive subroutine save_changed_object(a, b)     ! one value for all elements of a, perhaps one of them
    integer, intent(in) :: a, b
    integer(int64) :: x, place
    if (node(b)%rank > 0 .or. is_prepared(b)) return
    if (types(node(b)%type)%base /= b_derived) return
    if (.not. is_designator(b) .or. variable_of(a) /= variable_of(b)) return
    if (types(node(b)%type)%is_class) then
      if (node(a)%rank > 0) call save_class_object(b)
      return
    end if
    call reserve_local(bytes_of(node(b)%type), 8, x)
    if (node(a)%rank > 0 .and. has_allocatable(node(b)%type)) then             ! the first element that changes can free them
      call store_own_copy(b, node(b)%type, x)
      call end_result_later(node(b)%type, 0, f_address, x, .true.)
    else
      call add(o_local, t_none, 0, x)
      call write_derived(b)
      call add(o_constant, t_u64, 0, bytes_of(node(b)%type))
      call add_plain(o_copy_memory, t_none)
    end if
    call open_address(place)
    call add(o_local, t_none, 0, x)
    call add_plain(o_store, t_u64)
    call set_prepared(b, p_address, place)
  end subroutine save_changed_object

  recursive subroutine save_class_object(n)          ! as many bytes as its type at run time has
    integer, intent(in) :: n
    integer(int64) :: box, bytes, memory, place
    call reserve_local(box_bytes(0, .true.), 8, box)
    call open_address(bytes)
    call write_element_bytes(n)
    call convert(t_i64, t_u64)
    call add_plain(o_store, t_u64)
    call open_address(memory)
    call load_local(bytes, t_u64)
    call take()
    call add_plain(o_store, t_u64)
    call load_local(memory, t_u64)
    call write_address(n)
    call load_local(bytes, t_u64)
    call add_plain(o_copy_memory, t_none)
    call open_field(box, d_address)
    call load_local(memory, t_u64)
    call add_plain(o_store, t_u64)
    call open_field(box, d_length)
    call load_local(bytes, t_u64)
    call add_plain(o_store, t_u64)
    call open_field(box, dimension_place(1, 0))
    call write_table(n)
    call add_plain(o_store, t_u64)
    call open_address(place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call set_prepared(n, p_box, place)
  end subroutine save_class_object

  recursive function variable_of(n) result(s)        ! to which a part belongs, 0: none
    integer, intent(in) :: n
    integer :: s
    s = 0
    select case (node(n)%kind)
    case (e_name)
      s = node(n)%symbol
      if (s > 0) then
        if (object(s)%selector > 0) s = variable_of(object(s)%selector)
      end if
      if (s > 0) then
        if (object(s)%shares > 0) s = object(s)%shares
      end if
    case (e_member, e_element, e_part, e_substring, e_images)
      s = variable_of(node(n)%child)
    end select
  end function variable_of

  ! An element of n can be one that an assignment to a has changed, and not the one that is assigned
  recursive subroutine find_reference(n, a, answer)
    integer, intent(in) :: n, a
    logical, intent(out) :: answer
    integer :: x, v, child
    logical :: is_same
    answer = .false.
    if (node(n)%rank == 0) then
      if (node(n)%type == 0) return
      if (types(node(n)%type)%base /= b_character .and. types(node(n)%type)%base /= b_derived) return
      if (is_designator(n)) answer = variable_of(n) == variable_of(a)
      return
    end if
    if (is_designator(n)) then
      call find_in_subscripts(n, a, answer)
      if (answer) return
      call compare_parts(n, a, is_same)
      if (.not. is_same) call compare_sections(n, a, is_same)
      if (is_same) return
      v = variable_of(a)
      x = variable_of(n)
      if (v == 0 .or. x == 0) then
        answer = .true.
      else if (v == x) then
        answer = .not. are_different_members(n, a)
      else
        answer = can_point(v) .and. can_point(x)
        if (storage(v)%group > 0 .and. storage(v)%group == storage(x)%group) answer = .true.
      end if
      if (answer .or. node(n)%kind /= e_member) return
      child = node(node(n)%child)%next
    else
      if (node(n)%kind == e_constructor) return      ! has memory of its own
      if (node(n)%kind == e_call) then
        if (.not. symbol(interface_or(node(n)%symbol))%is_elemental) return
      else if (node(n)%kind == e_intrinsic) then
        if (intrinsic(node(n)%symbol)%class /= c_elemental) return
      end if
      child = node(n)%child
      if (node(n)%kind == e_call .or. node(n)%kind == e_intrinsic) child = node(child)%next
    end if
    do while (child > 0 .and. .not. answer)
      if (node(child)%kind == e_named) call find_reference(node(child)%child, a, answer)
      if (node(child)%kind /= e_named .and. node(child)%kind /= e_section) call find_reference(child, a, answer)
      child = node(child)%next
    end do
    if (node(n)%kind == e_call .and. .not. answer) answer = can_be_read_by(variable_of(a), interface_or(node(n)%symbol))
  end subroutine find_reference

  recursive subroutine find_in_subscripts(n, a, answer)          ! the same for arrays as subscripts, as in a = b(a(3:1:-1))
    integer, intent(in) :: n, a
    logical, intent(out) :: answer
    integer :: x
    answer = .false.
    select case (node(n)%kind)
    case (e_member, e_element, e_part, e_substring, e_images)
      call find_in_subscripts(node(n)%child, a, answer)
      if (answer .or. node(n)%kind /= e_part) return
      x = node(node(n)%child)%next
      do while (x > 0 .and. .not. answer)
        if (node(x)%kind /= e_section .and. node(x)%rank > 0) call find_reference(x, a, answer)
        x = node(x)%next
      end do
    end select
  end subroutine find_in_subscripts

  function can_be_read_by(v, p) result(answer)       ! a procedure uses a variable of its module or of the procedure around it
    integer, intent(in) :: v, p
    logical :: answer
    integer :: owner
    answer = .true.
    if (v == 0 .or. symbol(p)%argument > 0 .or. symbol(p)%kind == s_variable .or. is_internal(p)) return
    if (symbol(v)%is_pointer .or. symbol(v)%is_target .or. storage(v)%group > 0) return
    owner = scope(symbol(v)%scope)%owner
    if (owner == 0) return
    answer = symbol(owner)%kind == s_module
  end function can_be_read_by

  function can_point(s) result(answer)               ! two such names can mean the same memory
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%is_pointer .or. symbol(s)%is_target .or. symbol(s)%address > 0
    if (symbol(s)%type > 0 .and. .not. answer) answer = has_pointer_part(symbol(s)%type)
  end function can_point

  ! Two designators of the same variable cannot overlap if they diverge at distinct non-pointer components
  function are_different_members(n, a) result(answer)
    integer, intent(in) :: n, a
    logical :: answer
    integer :: np(32), ap(32), nn, na, i, m
    logical :: ok_n, ok_a
    answer = .false.
    nn = 0
    na = 0
    ok_n = .true.
    ok_a = .true.
    call collect_members(n, np, nn, ok_n)
    if (.not. ok_n) return
    call collect_members(a, ap, na, ok_a)
    if (.not. ok_a) return
    m = min(nn, na)
    do i = 1, m
      if (np(i) /= ap(i)) then
        answer = .true.
        return
      end if
    end do
  end function are_different_members

  recursive subroutine collect_members(k, list, count, ok)
    integer, intent(in) :: k
    integer, intent(inout) :: list(:), count
    logical, intent(inout) :: ok
    integer :: s
    if (.not. ok .or. k <= 0) return
    select case (node(k)%kind)
    case (e_name)
      s = node(k)%symbol
      if (s <= 0) then
        ok = .false.
      else if (object(s)%selector > 0) then
        call collect_members(object(s)%selector, list, count, ok)
      end if
    case (e_member)
      call collect_members(node(k)%child, list, count, ok)
      if (.not. ok) return
      s = node(k)%symbol
      if (s > 0) then
        if (symbol(s)%parent > 0) return             ! a parent component contains what also has a name without it
      end if
      if (s <= 0 .or. count >= 32) then
        ok = .false.
        return
      end if
      if (symbol(s)%is_pointer) then
        ok = .false.
        return
      end if
      count = count + 1
      list(count) = s
    case (e_element, e_part, e_substring, e_images)
      call collect_members(node(k)%child, list, count, ok)
    case default
      ok = .false.
    end select
  end subroutine collect_members

  ! Sections of one array with the same sections as subscripts, such as a(k:, i) and a(k:, j): either each element stands at the
  ! same place in both, or they have none in common
  subroutine compare_sections(n, a, answer)
    integer, intent(in) :: n, a
    logical, intent(out) :: answer
    integer :: x, y
    answer = .false.
    if (node(n)%kind /= e_part .or. node(a)%kind /= e_part) return
    x = node(n)%child
    y = node(a)%child
    call compare_parts(x, y, answer)                 ! the array
    do while (answer)
      x = node(x)%next
      y = node(y)%next
      if (x == 0 .or. y == 0) exit
      if (is_single(x) .and. is_single(y)) cycle
      call compare_parts(x, y, answer)
    end do
    if (answer) answer = x == 0 .and. y == 0
  end subroutine compare_sections

  function is_single(n) result(answer)               ! a subscript for one element
    integer, intent(in) :: n
    logical :: answer
    answer = node(n)%kind /= e_section .and. node(n)%rank == 0
  end function is_single

  recursive subroutine compare_parts(n, a, answer)
    integer, intent(in) :: n, a
    logical, intent(out) :: answer
    integer :: x, y
    integer(int64) :: first, second
    logical :: is_known, both
    answer = .false.
    if (node(n)%kind /= node(a)%kind .or. node(n)%symbol /= node(a)%symbol) return
    if (node(n)%kind == e_name .or. node(n)%kind == e_empty) then
      answer = .true.
      return
    end if
    if (node(n)%kind == e_literal) then
      call find_value(n, first, is_known)
      call find_value(a, second, both)
      answer = is_known .and. both .and. first == second
      return
    end if
    if (node(n)%kind == e_call .or. node(n)%kind == e_intrinsic) return
    x = node(n)%child
    y = node(a)%child
    if (node(n)%kind == e_member) then
      call compare_parts(x, y, answer)
      return
    end if
    do while (x > 0 .and. y > 0)
      call compare_parts(x, y, answer)
      if (.not. answer) return
      x = node(x)%next
      y = node(y)%next
    end do
    answer = x == 0 .and. y == 0
  end subroutine compare_parts

  ! ------ Memory of allocatable variables. to: place of the address of the box. a: the variable, 0: a component of a new object

  recursive subroutine store_allocatable(to, s, a, b)            ! an assignment gives it the shape and the length of the value
    integer(int64), intent(in) :: to
    integer, intent(in) :: s, a, b
    type(nest_record) :: nest
    integer(int64) :: cursor, length, bytes, bounds, source
    integer :: type, before, k, name
    logical :: is_new, is_fixed
    type = symbol(s)%type
    if (types(type)%is_class .or. types(type)%base == b_any) then
      call store_class(to, s, b)
      return
    end if
    before = prepared_count
    is_fixed = types(type)%base == b_character .and. types(type)%length < 0 .and. &
               (symbol(s)%length > 0 .or. types(type)%length == l_assumed)
    if (symbol(s)%rank == 0) then
      if (is_fixed) then
        call store_fixed_text(to, type, b)
        return
      else if (types(type)%base == b_character .and. types(type)%length < 0) then
        call write_text_of_kind(b, types(type)%kind)
        call load_local(to, t_u64)
        call add(o_call, t_none, n_keep_text, 3_int64)
        return
      end if
      if (types(type)%base == b_character) call save_value(b)
      is_new = needs_free(type) .and. .not. has_assigned_part(type)
      if (is_new) then                               ! only an old value ends
        call reserve_local(bytes_of(type), 8, bytes)
        call store_own_copy(b, type, bytes)
      end if
      call load_local(to, t_u64)
      call load_box_field(d_address, t_u64)
      call add_number(o_equal, t_u64, 0_int64)
      call open_block(o_if)
      call load_local(to, t_u64)
      call add(o_constant, t_i64, 0, bytes_of(type))
      call add(o_call, t_i64, n_allocate, 1_int64)
      call convert(t_i64, t_u64)
      call add_plain(o_store, t_u64)
      if (is_new) then
        call add_plain(o_else, t_none)
        call request_type(r_free, type, name)
        call load_local(to, t_u64)
        call load_box_field(d_address, t_u64)
        call add(o_call, t_none, name, 1_int64)
        call close_block()
        call load_local(to, t_u64)
        call load_box_field(d_address, t_u64)
        call add(o_local, t_none, 0, bytes)
        call add(o_constant, t_u64, 0, bytes_of(type))
        call add_plain(o_copy_memory, t_none)
        call forget(before)
        return
      end if
      call store_new_components(to, type)
      if (has_assigned_part(type)) then
        call reserve_local(bytes_of(type), 8, bytes)
        call store_own_copy(b, type, bytes)
        call request_type(r_assign_new, type, name)
        call load_local(to, t_u64)
        call load_box_field(d_address, t_u64)
        call add(o_local, t_none, 0, bytes)
        call add(o_call, t_none, name, 2_int64)
        if (has_allocatable(type)) then
          call request_type(r_free_parts, type, name)
          call add(o_local, t_none, 0, bytes)
          call add(o_call, t_none, name, 1_int64)
        end if
        call add_plain(o_else, t_none)
        call open_address(cursor)
        call load_local(to, t_u64)
        call load_box_field(d_address, t_u64)
        call add_plain(o_store, t_u64)
        call store_value(cursor, type, constant_length(type), b, .false.)
        call close_block()
        call forget(before)
        return
      end if
      call close_block()
      call open_address(cursor)
      call load_local(to, t_u64)
      call load_box_field(d_address, t_u64)
      call add_plain(o_store, t_u64)
      call store_value(cursor, type, constant_length(type), b, .false.)
      call forget(before)
      return
    end if
    moved_node = 0
    if (has_own_memory(b)) moved_node = b
    call reserve_local(8_int64*node(b)%rank, 8, bounds)
    call prepare_views(a, b)
    call open_bounds(b, source)
    do k = 1, node(b)%rank
      call add(o_local, t_none, 0, bounds + 8*(k - 1))
      call write_bound(b, source, k, i_lbound)
      call add_plain(o_store, t_i64)
    end do
    call prepare_allocated_source(s, a, b)
    call open_extents(b, node(b)%rank, nest)
    call open_address(bytes)
    if (types(type)%length >= 0 .or. types(type)%base /= b_character) then
      call add(o_constant, t_i64, 0, bytes_of(type))
    else if (is_fixed) then
      call load_local(to, t_u64)
      call load_box_field(d_length, t_i64)
    else
      call write_character_count(b)
      call scale_length(type, t_i32)
      call convert(t_i32, t_i64)
    end if
    call add_plain(o_store, t_i64)
    is_new = needs_free(type)
    if (is_new) call free_array(to, type)
    call add(o_local, t_none, 0, bounds)
    call add(o_local, t_none, 0, nest%extent)
    call add(o_constant, t_i32, 0, int(nest%rank, int64))
    call load_local(bytes, t_i64)
    call load_local(to, t_u64)
    call add(o_call, t_none, n_refit, 5_int64)
    length = constant_length(type)
    if (types(type)%base == b_character .and. types(type)%length < 0) length = local_length(bytes)
    call open_address(cursor)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    if (is_flat(b)) call join_dimensions(nest)
    call open_loops(nest)
    if (has_assigned_part(type)) then
      call write_new_object(type, cursor, 0)
      is_new = .false.
    end if
    call store_value(cursor, type, length, b, is_new)
    moved_node = 0
    call add(o_local, t_none, 0, cursor)
    call load_local(cursor, t_u64)
    call load_local(bytes, t_u64)
    call add_plain(o_add, t_u64)
    call add_plain(o_store, t_u64)
    call close_nest(nest)
    call forget(before)
  end subroutine store_allocatable

  recursive subroutine store_fixed_text(to, type, b)             ! an allocatable text whose declaration has a length
    integer(int64), intent(in) :: to
    integer, intent(in) :: type, b
    integer(int64) :: cursor, bytes
    integer :: before
    before = prepared_count
    call save_value(b)
    call open_address(bytes)
    call load_local(to, t_u64)
    call load_box_field(d_length, t_i64)
    call add_plain(o_store, t_i64)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_equal, t_u64, 0_int64)
    call open_block(o_if)
    call load_local(to, t_u64)
    call load_local(bytes, t_i64)
    call add(o_call, t_i64, n_allocate, 1_int64)
    call convert(t_i64, t_u64)
    call add_plain(o_store, t_u64)
    call close_block()
    call open_address(cursor)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call store_value(cursor, type, local_length(bytes), b, .false.)
    call forget(before)
  end subroutine store_fixed_text

  recursive subroutine prepare_allocated_source(s, a, b)         ! a = a + 1 can work in place, a = a(2:) cannot
    integer, intent(in) :: s, a, b
    integer(int64) :: box, place
    logical :: has_new_length
    if (node(b)%rank == 0) then
      call prepare(b)
      return
    end if
    has_new_length = types(node(b)%type)%base == b_character .and. types(node(b)%type)%length < 0 .and. .not. is_designator(b)
    if (.not. uses_part_of(b, a) .and. .not. needs_free(symbol(s)%type) .and. .not. has_new_length) then
      call prepare(b)
      return
    end if
    call reserve_local(box_bytes(node(b)%rank, .true.), 8, box)
    call store_temporary(b, box)
    if (.not. temporary_is_own) moved_node = 0
    call open_address(place)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call set_prepared(b, p_box, place)
  end subroutine prepare_allocated_source

  ! The value n needs what the new memory or the new elements of the allocatable variable a have replaced. Two such variables are
  ! the same one or have nothing in common, also as targets and components
  recursive function uses_part_of(n, a) result(answer)
    integer, intent(in) :: n, a
    logical :: answer
    integer :: child
    answer = .false.
    if (a == 0) return
    if (node(n)%kind == e_constructor) return
    if (node(n)%rank == 0) then                      ! a text is read where it stands, another value is saved
      if (types(node(n)%type)%base /= b_character) return
      if (is_designator(n)) answer = variable_of(n) == variable_of(a)
      return
    end if
    if (is_designator(n)) then
      if (.not. is_whole_allocatable(n)) call find_reference(n, a, answer)   ! also for its subscripts
      return
    end if
    if (node(n)%kind == e_call) then
      if (.not. symbol(interface_or(node(n)%symbol))%is_elemental) return
    else if (node(n)%kind == e_intrinsic) then
      if (intrinsic(node(n)%symbol)%class /= c_elemental) return
    end if
    child = node(n)%child
    if (node(n)%kind == e_call .or. node(n)%kind == e_intrinsic) child = node(child)%next
    do while (child > 0 .and. .not. answer)
      if (node(child)%kind == e_named) answer = uses_part_of(node(child)%child, a)
      if (node(child)%kind /= e_named .and. node(child)%kind /= e_section) answer = uses_part_of(child, a)
      child = node(child)%next
    end do
  end function uses_part_of

  function is_whole_allocatable(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    integer :: s
    answer = .false.
    if (node(n)%kind /= e_name .and. node(n)%kind /= e_member) return
    s = node(n)%symbol
    if (s > 0) answer = symbol(s)%is_allocatable .and. symbol(s)%rank > 0
  end function is_whole_allocatable

  subroutine store_new_components(to, type)          ! initial values of one new object behind a box
    integer(int64), intent(in) :: to
    integer, intent(in) :: type
    integer(int64) :: address
    if (.not. has_start(type)) return
    call open_address(address)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_plain(o_store, t_u64)
    call write_new_object(type, address, 0)
  end subroutine store_new_components

  ! The first value of an object. address: place of its address. spec: where the values of len parameters stand, a
  ! derived-type-spec or the first one of a list, 0: nowhere, -1: the object that extends this one has them already
  recursive subroutine write_new_object(type, address, spec)
    integer, intent(in) :: type, spec
    integer(int64), intent(in) :: address
    integer :: name
    call request_type(r_template, type, name)
    call load_local(address, t_u64)
    call add(o_address, t_none, name, 0_int64)
    call add(o_constant, t_u64, 0, bytes_of(type))
    call add_plain(o_copy_memory, t_none)
    call start_object(type, address, spec)
  end subroutine write_new_object

  recursive subroutine start_object(type, address, spec)         ! what is no data
    integer, intent(in) :: type, spec
    integer(int64), intent(in) :: address
    integer :: name
    if (.not. needs_start_code(type)) return
    if (symbol(types(type)%symbol)%result > 0 .and. spec >= 0) call store_lengths(type, address, spec)
    call request_type(r_start, type, name)
    call load_local(address, t_u64)
    call add(o_call, t_none, name, 1_int64)
  end subroutine start_object

  recursive subroutine store_lengths(type, address, spec)
    integer, intent(in) :: type, spec
    integer(int64), intent(in) :: address
    integer :: list(100), count, i, s, value
    count = 0
    call list_parameters(symbol(types(type)%symbol)%result, list, count)
    do i = 1, count
      if (.not. symbol(list(i))%is_value) cycle      ! a kind
      call find_length_value(spec, i, symbol(list(i))%name, value)
      if (value == 0) value = symbol(list(i))%start
      if (value == 0) cycle
      s = find_component(types(type)%symbol, symbol(list(i))%name)
      call load_local(address, t_u64)
      call add_offset(symbol(s)%place)
      call write_as(value, ir_type(symbol(s)%type))
      call add_plain(o_store, ir_type(symbol(s)%type))
    end do
  end subroutine store_lengths

  subroutine find_length_value(spec, number, name, value)        ! 0: not given, * or :
    integer, intent(in) :: spec, number, name
    integer, intent(out) :: value
    integer :: n, i, part
    logical :: is_named_value
    value = 0
    if (spec == 0) return
    n = spec
    if (node(n)%kind == r_type_spec .or. node(n)%kind == r_declaration_type_spec) n = node(n)%child
    if (node(n)%kind == r_derived_type_spec) n = node(node(n)%child)%next
    i = 0
    do while (n > 0)
      i = i + 1
      part = n
      if (node(n)%kind == r_type_param_spec) part = node(n)%child
      is_named_value = node(n)%kind == e_named
      if (node(n)%kind == r_type_param_spec) is_named_value = node(part)%kind /= r_type_param_value
      if (is_named_value) then
        if (token(node(part)%token)%value == name) then
          if (node(n)%kind == e_named) value = node(n)%child
          if (node(n)%kind /= e_named) value = node(node(part)%next)%child
        end if
      else if (i == number) then
        value = part
        if (node(n)%kind == r_type_param_spec) value = node(part)%child
      end if
      n = node(n)%next
    end do
  end subroutine find_length_value

  subroutine write_box_count(to, rank)               ! number of elements, i64
    integer(int64), intent(in) :: to
    integer, intent(in) :: rank
    integer :: k
    if (rank < 0) then
      call load_local(to, t_u64)
      call add(o_call, t_i64, n_count, 1_int64)
      return
    end if
    call add(o_constant, t_i64, 0, 1_int64)
    do k = 1, rank
      call load_local(to, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_plain(o_multiply, t_i64)
    end do
  end subroutine write_box_count

  subroutine free_array(to, type)                    ! the elements of an array or the object. to: place of the address of the box
    integer(int64), intent(in) :: to
    integer, intent(in) :: type
    integer :: name
    call request_type(r_free_array, type, name)
    call load_local(to, t_u64)
    call add(o_call, t_none, name, 1_int64)
  end subroutine free_array

  subroutine call_final_of(s, to)                    ! to: place of the address of a box
    integer, intent(in) :: s
    integer(int64), intent(in) :: to
    integer :: form
    integer(int64) :: address
    form = passing_of(entry(scope(symbol(s)%inner)%first)%symbol, .true.)
    if (form == f_raw) then                          ! its elements stand behind each other
      call open_address(address)
      call load_local(to, t_u64)
      call add(o_call, t_i64, n_gather, 1_int64)
      call add_plain(o_store, t_i64)
      call load_local(address, t_u64)
      call add(o_call, t_none, int(symbol(s)%place), 1_int64)
      call load_local(address, t_u64)
      call load_local(to, t_u64)
      call add(o_call, t_none, n_scatter, 2_int64)
      return
    end if
    call load_local(to, t_u64)
    if (form == f_address) call load_box_field(d_address, t_u64)
    if (form /= f_box .and. form /= f_address) &
      call reject(symbol(s)%token, 'final with this argument not supported here')
    call add(o_call, t_none, int(symbol(s)%place), 1_int64)
  end subroutine call_final_of

  subroutine make_constant_box(s, address, to)       ! for an array with constant bounds. to: place of the address of the box
    integer, intent(in) :: s
    integer(int64), intent(in) :: address
    integer(int64), intent(out) :: to
    integer(int64) :: box, lower, extent, bytes
    integer :: k
    call reserve_local(box_bytes(symbol(s)%rank, .false.), 8, box)
    call copy_local(box + d_address, address, t_u64)
    bytes = bytes_of(symbol(s)%type)
    call store_field(box, d_length, bytes)
    call store_kind_of_box(box, symbol(s)%rank, (symbol(s)%type))
    do k = 1, symbol(s)%rank
      call find_bounds_of(s, k, lower, extent)
      call store_field(box, dimension_place(k, d_lower), lower)
      call store_field(box, dimension_place(k, d_extent), extent)
      call store_field(box, dimension_place(k, d_stride), bytes)
      bytes = bytes*extent
    end do
    call open_address(to)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
  end subroutine make_constant_box

  subroutine write_table_place(to, rank)             ! where a box has the address of the table of the type
    integer(int64), intent(in) :: to
    integer, intent(in) :: rank                      ! -1: only the box knows it
    call load_local(to, t_u64)
    if (rank < 0) then
      call load_local(to, t_u64)
      call add_box_end()
    else
      call add_offset(int(dimension_place(rank + 1, 0), int64))
    end if
  end subroutine write_table_place

  subroutine end_class_objects(to, rank)             ! final procedures, and the memory of components
    integer(int64), intent(in) :: to
    integer, intent(in) :: rank
    integer(int64) :: free
    call open_address(free)
    call write_table_place(to, rank)
    call add_plain(o_load, t_u64)
    call load_box_field(table_free_array, t_u64)
    call add_plain(o_store, t_u64)
    call load_local(free, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call load_local(to, t_u64)
    call load_local(free, t_u64)
    call add(o_call_address, t_none, 0, 1_int64)
    call close_block()
  end subroutine end_class_objects

  subroutine write_same_class(to, box, rank)         ! whether the old objects have the type, the length and the shape of the new ones
    integer(int64), intent(in) :: to, box
    integer, intent(in) :: rank
    integer :: k
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call write_table_place(to, rank)
    call add_plain(o_load, t_u64)
    call load_local(box + dimension_place(rank + 1, 0), t_u64)
    call add_plain(o_equal, t_u64)
    call add_plain(o_and, t_i32)
    call load_local(to, t_u64)
    call load_box_field(d_length, t_i64)
    call load_local(box + d_length, t_i64)
    call add_plain(o_equal, t_i64)
    call add_plain(o_and, t_i32)
    do k = 1, rank
      call load_local(to, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call load_local(box + dimension_place(k, d_extent), t_i64)
      call add_plain(o_equal, t_i64)
      call add_plain(o_and, t_i32)
    end do
  end subroutine write_same_class

  subroutine free_box(to, type, rank)                ! an allocatable object with all it has. Nothing if it is not allocated
    integer(int64), intent(in) :: to
    integer, intent(in) :: type, rank
    integer :: name
    if (needs_free(type) .and. .not. types(type)%is_class) call free_array(to, type)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    if (types(type)%is_class .or. types(type)%base == b_any) call end_class_objects(to, rank)
    call write_box_count(to, rank)
    call load_local(to, t_u64)
    call load_box_field(d_length, t_i64)
    call add_plain(o_multiply, t_i64)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call add(o_call, t_none, n_free, 2_int64)
    call load_local(to, t_u64)
    call add(o_constant, t_u64, 0, 0_int64)
    call add_plain(o_store, t_u64)
    if (types(type)%is_class .and. types(type)%base == b_derived) then     ! without a value it has the declared type
      call write_table_place(to, rank)
      call request_type(r_table, type, name)
      call add(o_address, t_none, name, 0_int64)
      call add_plain(o_store, t_u64)
      call load_local(to, t_u64)
      call add_offset(int(d_length, int64))
      call add(o_constant, t_i64, 0, bytes_of(type))
      call add_plain(o_store, t_i64)
    else if (types(type)%is_class) then              ! class(*) has none
      call write_table_place(to, rank)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_store, t_u64)
    end if
    call close_block()
  end subroutine free_box

  recursive subroutine store_class(to, s, b)         ! the value brings its type
    integer(int64), intent(in) :: to
    integer, intent(in) :: s, b
    integer(int64) :: source, memory, table, new, box, lower, extent, bounds
    integer :: rank, k
    logical :: is_one
    type(nest_record) :: nest
    rank = symbol(s)%rank
    is_one = node(b)%rank == 0 .and. rank > 0        ! one value for all elements
    call reserve_local(8_int64*max(rank, 1), 8, lower)
    call reserve_local(8_int64*max(rank, 1), 8, extent)
    if (rank > 0 .and. .not. is_one) call open_bounds(b, bounds)
    do k = 1, rank
      call add(o_local, t_none, 0, lower + 8*(k - 1))
      if (is_one) then
        call load_local(to, t_u64)
        call load_box_field(dimension_place(k, d_lower), t_i64)
      else
        call write_bound(b, bounds, k, i_lbound)
      end if
      call add_plain(o_store, t_i64)
    end do
    call open_address(source)
    call write_box(b, .true.)
    call add_plain(o_store, t_u64)
    do k = 1, rank
      call add(o_local, t_none, 0, extent + 8*(k - 1))
      if (is_one) call load_local(to, t_u64)
      if (.not. is_one) call load_local(source, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_plain(o_store, t_i64)
    end do
    call reserve_local(box_bytes(rank, .true.), 8, box)
    call open_address(new)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, extent)
    call add(o_local, t_none, 0, lower)
    call add(o_constant, t_i32, 0, int(rank, int64))
    call load_local(source, t_u64)
    call load_box_field(d_length, t_i64)
    call add(o_local, t_none, 0, box)
    call add(o_call, t_none, n_make, 5_int64)
    call open_address(table)
    call load_local(source, t_u64)
    call load_box_field(dimension_place(node(b)%rank + 1, 0), t_u64)
    call add_plain(o_store, t_u64)
    call copy_local(box + dimension_place(rank + 1, 0), table, t_u64)
    call open_address(memory)
    call load_local(box + d_address, t_u64)
    call add_plain(o_store, t_u64)
    if (is_one) then
      nest%rank = rank
      nest%outer_index = index_place
      nest%extent = extent
      call reserve_local(8_int64*rank, 8, nest%index)
      call open_address(bounds)
      call load_local(source, t_u64)
      call load_box_field(d_address, t_u64)
      call add_plain(o_store, t_u64)
      call open_loops(nest)
      call copy_class_object(memory, bounds, source, table)
      call close_nest(nest)
    else
      call copy_class(memory, source, table, rank)
    end if
    call write_same_class(to, box, rank)             ! then pointers to the old objects remain valid
    call open_block(o_if)
    call end_class_objects(to, rank)
    call load_local(to, t_u64)
    call load_box_field(d_address, t_u64)
    call load_local(box + d_address, t_u64)
    call write_box_count(to, rank)
    call load_local(box + d_length, t_i64)
    call add_plain(o_multiply, t_i64)
    call convert(t_i64, t_u64)
    call add_plain(o_copy_memory, t_none)
    call write_box_count(to, rank)
    call load_local(box + d_length, t_i64)
    call add_plain(o_multiply, t_i64)
    call load_local(box + d_address, t_u64)
    call add(o_call, t_none, n_free, 2_int64)
    call add_plain(o_else, t_none)
    call free_box(to, symbol(s)%type, rank)
    call load_local(to, t_u64)
    call add(o_local, t_none, 0, box)
    call add(o_constant, t_u64, 0, box_bytes(rank, .true.))
    call add_plain(o_copy_memory, t_none)
    call close_block()
  end subroutine store_class

  ! All objects behind a box, whatever their type. The places have: address of the first new one, address of the box of the old
  ! ones, address of their table
  subroutine copy_class(memory, source, table, rank)
    integer(int64), intent(in) :: memory, source, table
    integer, intent(in) :: rank
    type(nest_record) :: nest
    integer(int64) :: from, cursor
    integer :: k
    nest%rank = rank
    nest%outer_index = index_place
    call reserve_local(8_int64*max(rank, 1), 8, nest%extent)
    call reserve_local(8_int64*max(rank, 1), 8, nest%index)
    do k = 1, rank
      call add(o_local, t_none, 0, nest%extent + 8*(k - 1))
      call load_local(source, t_u64)
      call load_box_field(dimension_place(k, d_extent), t_i64)
      call add_plain(o_store, t_i64)
    end do
    call open_address(cursor)
    call load_local(memory, t_u64)
    call add_plain(o_store, t_u64)
    call open_loops(nest)
    call open_address(from)
    call write_box_element(source, rank)
    call add_plain(o_store, t_u64)
    call copy_class_object(cursor, from, source, table)
    call close_nest(nest)
  end subroutine copy_class

  recursive subroutine write_class_copy(a)           ! the address of a box with a copy of the object, for a dummy argument with value
    integer, intent(in) :: a
    integer(int64) :: box, source, memory, table
    call reserve_local(box_bytes(0, .true.), 8, box)
    call store_scalar_box(a, box, .true.)
    call open_address(source)
    call add(o_local, t_none, 0, box)
    call add_plain(o_store, t_u64)
    call open_address(table)
    call load_local(box + dimension_place(1, 0), t_u64)
    call add_plain(o_store, t_u64)
    call open_address(memory)
    call load_local(box + d_length, t_u64)
    call take()
    call add_plain(o_store, t_u64)
    call load_local(box + d_address, t_u64)
    call open_block(o_if)                            ! the result of a function can be missing
    call copy_class(memory, source, table, 0)
    call copy_local(box + d_address, memory, t_u64)
    call close_block()
    call add(o_local, t_none, 0, box)
  end subroutine write_class_copy

  subroutine copy_class_object(cursor, from, source, table)      ! moves the cursor behind the new object
    integer(int64), intent(in) :: cursor, from, source, table
    call load_local(table, t_u64)
    call load_box_field(table_copy, t_u64)
    call add_number(o_not_equal, t_u64, 0_int64)
    call open_block(o_if)
    call load_local(cursor, t_u64)
    call load_local(from, t_u64)
    call load_local(table, t_u64)
    call load_box_field(table_copy, t_u64)
    call add(o_call_address, t_none, 0, 2_int64)
    call add_plain(o_else, t_none)
    call load_local(cursor, t_u64)
    call load_local(from, t_u64)
    call load_local(source, t_u64)
    call load_box_field(d_length, t_u64)
    call add_plain(o_copy_memory, t_none)
    call close_block()
    call add(o_local, t_none, 0, cursor)
    call load_local(cursor, t_u64)
    call load_local(source, t_u64)
    call load_box_field(d_length, t_u64)
    call add_plain(o_add, t_u64)
    call add_plain(o_store, t_u64)
  end subroutine copy_class_object

  ! p => value: the box of the value as that of the pointer
  ! The address of a box for something that sees the bounds of n. The box of an assumed-shape array has those of the caller
  recursive subroutine write_own_box(n, is_class)
    integer, intent(in) :: n
    logical, intent(in) :: is_class
    integer(int64) :: given, copy
    integer :: k, s
    if (node(n)%rank < 0) then
      s = node(n)%symbol
      if (symbol(s)%is_allocatable .or. symbol(s)%is_pointer) then
        call write_box(n, is_class)
        return
      end if
      call open_address(given)                       ! the first indices are 1
      call write_box(n, .true.)
      call add_plain(o_store, t_u64)
      call reserve_local(box_bytes(15, .true.), 8, copy)
      call add(o_local, t_none, 0, copy)
      call load_local(given, t_u64)
      call add(o_constant, t_u64, 0, 8_int64)        ! the box of the caller ends with the address of the type
      call load_local(given, t_u64)
      call add_box_end()
      call add_plain(o_copy_memory, t_none)
      do k = 1, 15                                   ! what follows the last dimension stays
        call add(o_local, t_none, 0, copy)
        call load_box_field(d_rank, t_i8)
        call add_number(o_greater_equal, t_i32, int(k, int64))
        call open_block(o_if)
        call set_local(copy + dimension_place(k, d_lower), t_i64, 1_int64)
        call close_block()
      end do
      call add(o_local, t_none, 0, copy)
      return
    end if
    if (.not. has_own_bounds(n) .or. node(n)%rank < 1) then
      call write_box(n, is_class)
      return
    end if
    s = node(n)%symbol
    call open_address(given)
    call write_box(n, is_class)
    call add_plain(o_store, t_u64)
    call reserve_local(box_bytes(node(n)%rank, is_class), 8, copy)
    call add(o_local, t_none, 0, copy)
    call load_local(given, t_u64)
    call add(o_constant, t_u64, 0, box_bytes(node(n)%rank, is_class))
    call add_plain(o_copy_memory, t_none)
    do k = 1, node(n)%rank
      call add(o_local, t_none, 0, copy + dimension_place(k, d_lower))
      if (object(s)%lower < 0) then                  ! lower_is_one, too
        call add(o_constant, t_i64, 0, 1_int64)
      else
        call write_frame_place(object(s)%unit, object(s)%lower + 8*(k - 1))
        call add_plain(o_load, t_i64)
      end if
      call add_plain(o_store, t_i64)
    end do
    call add(o_local, t_none, 0, copy)
  end subroutine write_own_box

  recursive subroutine store_pointer(to, value, rank, is_class)
    integer(int64), intent(in) :: to
    integer, intent(in) :: value, rank
    logical, intent(in) :: is_class
    integer(int64) :: box
    if (is_null(value)) then
      call load_local(to, t_u64)
      call add(o_constant, t_u64, 0, 0_int64)
      call add_plain(o_store, t_u64)
      return
    end if
    call open_address(box)
    call write_own_box(value, is_class)
    call add_plain(o_store, t_u64)
    call load_local(to, t_u64)
    call load_local(box, t_u64)
    call add(o_constant, t_u64, 0, box_bytes(rank, is_class))
    call add_plain(o_copy_memory, t_none)
  end subroutine store_pointer

end module fortran_values
